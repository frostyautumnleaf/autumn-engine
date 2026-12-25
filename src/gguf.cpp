#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <regex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ae {

const TypeTraits& traits(uint32_t type) {
    static const TypeTraits unknown{"?", 1, 0};
    static const std::map<uint32_t, TypeTraits> table = {
        {T_F32, {"F32", 1, 4}},       {T_F16, {"F16", 1, 2}},      {T_BF16, {"BF16", 1, 2}},
        {T_Q4_0, {"Q4_0", 32, 18}},   {T_Q4_1, {"Q4_1", 32, 20}},  {T_Q5_0, {"Q5_0", 32, 22}},
        {T_Q5_1, {"Q5_1", 32, 24}},   {T_Q8_0, {"Q8_0", 32, 34}},  {T_Q8_1, {"Q8_1", 32, 36}},
        {T_Q2_K, {"Q2_K", 256, 84}},  {T_Q3_K, {"Q3_K", 256, 110}}, {T_Q4_K, {"Q4_K", 256, 144}},
        {T_Q5_K, {"Q5_K", 256, 176}}, {T_Q6_K, {"Q6_K", 256, 210}}, {T_Q8_K, {"Q8_K", 256, 292}},
        {T_IQ2_XXS, {"IQ2_XXS", 256, 66}}, {T_IQ2_XS, {"IQ2_XS", 256, 74}}, {T_IQ2_S, {"IQ2_S", 256, 82}},
        {T_MXFP4, {"MXFP4", 32, 17}},
        {T_I8, {"I8", 1, 1}},         {T_I16, {"I16", 1, 2}},      {T_I32, {"I32", 1, 4}},
        {T_I64, {"I64", 1, 8}},       {T_F64, {"F64", 1, 8}},
    };
    auto it = table.find(type);
    return it == table.end() ? unknown : it->second;
}

namespace {

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    template <class T> T get() {
        if (p + sizeof(T) > end) throw std::runtime_error("gguf: truncated header");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        uint64_t n = get<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        std::string s((const char*) p, n);
        p += n;
        return s;
    }
    Value value(uint32_t type) {
        Value v;
        v.type = type;
        switch (type) {
            case 0: v.i = get<uint8_t>(); break;
            case 1: v.i = get<int8_t>(); break;
            case 2: v.i = get<uint16_t>(); break;
            case 3: v.i = get<int16_t>(); break;
            case 4: v.i = get<uint32_t>(); break;
            case 5: v.i = get<int32_t>(); break;
            case 6: v.f = get<float>(); break;
            case 7: v.i = get<uint8_t>(); break;
            case 8: v.s = str(); break;
            case 9: {
                uint32_t item = get<uint32_t>();
                uint64_t n = get<uint64_t>();
                v.arr.reserve(item == 8 ? n : std::min<uint64_t>(n, 1u << 20));
                for (uint64_t k = 0; k < n; ++k) v.arr.push_back(value(item));
                break;
            }
            case 10: v.i = (int64_t) get<uint64_t>(); break;
            case 11: v.i = get<int64_t>(); break;
            case 12: v.f = get<double>(); break;
            default: throw std::runtime_error("gguf: unknown value type " + std::to_string(type));
        }
        if (type == 6 || type == 12) v.i = (int64_t) v.f;
        else if (type != 8 && type != 9) v.f = (double) v.i;
        return v;
    }
};

std::vector<std::string> shard_paths(const std::string& first) {
    std::smatch m;
    static const std::regex split(R"((.*)-(\d{5})-of-(\d{5})\.gguf$)");
    if (!std::regex_match(first, m, split)) return {first};
    int count = std::stoi(m[3].str());
    std::vector<std::string> out;
    for (int k = 1; k <= count; ++k) {
        char tail[32];
        std::snprintf(tail, sizeof(tail), "-%05d-of-%05d.gguf", k, count);
        out.push_back(m[1].str() + tail);
    }
    return out;
}

}  // namespace

Model::Model(const std::string& first_shard) {
    paths = shard_paths(first_shard);
    for (size_t k = 0; k < paths.size(); ++k) read_shard(paths[k], (int) k);
    for (size_t k = 0; k < tensors.size(); ++k) by_name_[tensors[k].name] = k;
    arch = s("general.architecture");
}

Model::~Model() {
    for (auto& m : maps_) {
        if (m.base) munmap(m.base, m.size);
        if (m.fd >= 0) close(m.fd);
    }
}

void Model::release(const Tensor& t, bool drop) const { release_bytes(t, 0, t.nbytes, drop); }

void Model::release_bytes(const Tensor& t, size_t off, size_t len, bool drop) const {
    if (t.shard < 0 || t.shard >= (int) maps_.size()) return;
    const Map& m = maps_[t.shard];
    const size_t page = 4096;
    const uint8_t* base = (const uint8_t*) m.base;
    // only whole pages inside the range: a neighbour's bytes on a shared page stay
    size_t a = (size_t) (t.data - base) + off, b = a + len;
    a = (a + page - 1) / page * page;
    b = b / page * page;
    if (b <= a) return;
    // unmapped from this process; with `drop` also out of the page cache (the next start reads them from the disk)
    madvise((void*) (base + a), b - a, MADV_DONTNEED);
    if (drop) posix_fadvise(m.fd, (off_t) a, (off_t) (b - a), POSIX_FADV_DONTNEED);
}

bool Model::keep_resident(const Tensor& t, bool pin) const {
    if (t.shard < 0 || t.shard >= (int) maps_.size()) return false;
    const Map& m = maps_[t.shard];
    const size_t page = 4096;
    const uint8_t* base = (const uint8_t*) m.base;
    const size_t a = (size_t) (t.data - base) / page * page;
    const size_t b = std::min(m.size, ((size_t) (t.data - base) + t.nbytes + page - 1) / page * page);
    madvise((void*) (base + a), b - a, MADV_WILLNEED);
    // touch every page from 16 threads, each a contiguous stretch (the readahead keeps each stretch sequential)
    const int T = 16;
    std::vector<std::thread> th;
    for (int k = 0; k < T; ++k)
        th.emplace_back([=]() {
            const size_t s0 = a + (b - a) / page * k / T * page, s1 = a + (b - a) / page * (k + 1) / T * page;
            volatile uint8_t sink = 0;
            for (size_t o = s0; o < s1; o += page) sink = sink + base[o];
            (void) sink;
        });
    for (auto& x : th) x.join();
    return !pin || mlock((const void*) (base + a), b - a) == 0;
}

void Model::read_shard(const std::string& path, int shard) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st{};
    fstat(fd, &st);
    void* base = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) throw std::runtime_error("cannot map " + path);
    maps_.push_back({base, (size_t) st.st_size, fd});
    Reader r{(const uint8_t*) base, (const uint8_t*) base + st.st_size};
    if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error(path + ": not a GGUF file");
    uint32_t version = r.get<uint32_t>();
    if (version < 2) throw std::runtime_error(path + ": GGUF version too old");
    uint64_t n_tensors = r.get<uint64_t>();
    uint64_t n_kv = r.get<uint64_t>();
    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key = r.str();
        uint32_t type = r.get<uint32_t>();
        Value v = r.value(type);
        if (shard == 0 || !kv.count(key)) kv[key] = std::move(v);
    }
    size_t first = tensors.size();
    for (uint64_t k = 0; k < n_tensors; ++k) {
        Tensor t;
        t.name = r.str();
        uint32_t dims = r.get<uint32_t>();
        for (uint32_t d = 0; d < dims; ++d) t.ne.push_back((int64_t) r.get<uint64_t>());
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        t.shard = shard;
        tensors.push_back(std::move(t));
    }
    uint64_t align = 32;
    auto a = kv.find("general.alignment");
    if (a != kv.end() && a->second.i > 0) align = (uint64_t) a->second.i;
    uint64_t header = (uint64_t) (r.p - (const uint8_t*) base);
    uint64_t data = (header + align - 1) / align * align;
    for (size_t k = first; k < tensors.size(); ++k) {
        Tensor& t = tensors[k];
        t.data = (const uint8_t*) base + data + t.offset;
        const auto& tt = traits(t.type);
        int64_t n = 1;
        for (auto d : t.ne) n *= d;
        t.nbytes = tt.bytes ? (size_t) (n / tt.block) * tt.bytes : 0;
        if (t.data + t.nbytes > (const uint8_t*) base + st.st_size)
            throw std::runtime_error(path + ": tensor " + t.name + " runs past the end of the file");
    }
}

const Tensor* Model::find(const std::string& name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors[it->second];
}

const Tensor& Model::get(const std::string& name) const {
    const Tensor* t = find(name);
    if (!t) throw std::runtime_error("the model has no tensor " + name);
    return *t;
}

int64_t Model::i(const std::string& key, int64_t fallback) const {
    auto it = kv.find(key);
    return it == kv.end() ? fallback : it->second.i;
}

double Model::f(const std::string& key, double fallback) const {
    auto it = kv.find(key);
    return it == kv.end() ? fallback : it->second.f;
}

std::string Model::s(const std::string& key, const std::string& fallback) const {
    auto it = kv.find(key);
    return it == kv.end() ? fallback : it->second.s;
}

std::vector<int64_t> Model::ivec(const std::string& key) const {
    std::vector<int64_t> out;
    auto it = kv.find(key);
    if (it != kv.end()) for (const auto& v : it->second.arr) out.push_back(v.i);
    return out;
}

}  // namespace ae
