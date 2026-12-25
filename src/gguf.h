// autumn-engine: GGUF v3 reader (mmap, every shard of a split model, no ggml).
#pragma once
#include <cstdint>
#include <cstddef>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace ae {

enum GgmlType : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ2_S = 22, T_MXFP4 = 39,
    T_I8 = 24, T_I16 = 25, T_I32 = 26, T_I64 = 27, T_F64 = 28, T_BF16 = 30,
};

struct TypeTraits { const char* name; int block; int bytes; };
const TypeTraits& traits(uint32_t type);   // name "?" for a type this engine does not read

struct Value {
    uint32_t type = 0;            // gguf value type (0..12)
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<Value> arr;
};

struct Tensor {
    std::string name;
    std::vector<int64_t> ne;      // ne[0] is the contiguous dimension (a row's length)
    uint32_t type = 0;
    uint64_t offset = 0;          // from the shard's data section
    int shard = 0;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    int64_t rows() const { int64_t r = 1; for (size_t k = 1; k < ne.size(); ++k) r *= ne[k]; return r; }
    size_t row_bytes() const { const auto& t = traits(type); return (size_t) (ne[0] / t.block) * t.bytes; }
};

class Model {
public:
    explicit Model(const std::string& first_shard);   // finds -0000N-of-0000M siblings itself
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Tensor* find(const std::string& name) const;
    const Tensor& get(const std::string& name) const;
    bool has(const std::string& key) const { return kv.count(key) != 0; }
    int64_t i(const std::string& key, int64_t fallback = -1) const;
    double f(const std::string& key, double fallback = 0.0) const;
    std::string s(const std::string& key, const std::string& fallback = "") const;
    std::vector<int64_t> ivec(const std::string& key) const;
    // where the tensor's bytes are on the disk
    std::pair<std::string, size_t> place(const Tensor& t) const { return {paths[t.shard], (size_t) (t.data - (const uint8_t*) maps_[t.shard].base)}; }
    bool owns(const Tensor& t) const { return !tensors.empty() && &t >= &tensors.front() && &t <= &tensors.back(); }
    // done with this tensor's bytes (they are on a card or copied): unmap its pages from this process, and with `drop`
    // take them out of the page cache too (a model near the size of the RAM: its cache would push other programs into
    // swap); release_bytes does the same for a part of the tensor
    void release(const Tensor& t, bool drop = false) const;
    void release_bytes(const Tensor& t, size_t off, size_t len, bool drop) const;
    // read this tensor's pages in (several threads, so the disk sees a deep queue) and, when `pin`, lock them in RAM;
    // false if the lock was refused
    bool keep_resident(const Tensor& t, bool pin) const;

    std::string arch;
    std::map<std::string, Value> kv;
    std::vector<Tensor> tensors;
    std::vector<std::string> paths;
private:
    std::unordered_map<std::string, size_t> by_name_;
    struct Map { void* base = nullptr; size_t size = 0; int fd = -1; };
    std::vector<Map> maps_;
    void read_shard(const std::string& path, int shard);
};

}  // namespace ae
