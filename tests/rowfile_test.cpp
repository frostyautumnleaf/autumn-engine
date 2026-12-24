// src/rowfile.h: rows read directly from the disk are the file's bytes, from several threads, with and without its cache;
// and how many a second the disk gives.
//   g++ -std=c++17 -O2 -pthread -Isrc -o rowfile_test tests/rowfile_test.cpp
//   ./rowfile_test FILE [base] [row bytes] [rows]      (a large file on the disk in question; nothing is written)
#include "rowfile.h"
#include <chrono>
#include <random>
#include <thread>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string path = argv[1];
    struct stat st;
    if (stat(path.c_str(), &st)) return 2;
    const size_t base = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1234, rb = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 136;
    const int64_t rows = argc > 4 ? std::atoll(argv[4]) : (int64_t) ((st.st_size - base) / rb);
    int bad = 0;
    const int fd = open(path.c_str(), O_RDONLY);
    for (const size_t cache : {(size_t) 0, (size_t) 1 << 20}) {
        ae::RowFile f(path, base, rb, cache, 64);
        if (!f.ok()) { std::printf("not read directly: %s\n", f.why().c_str()); return 1; }
        std::vector<std::thread> th;
        std::atomic<int> wrong{0};
        for (int t = 0; t < 4; ++t) th.emplace_back([&, t]() {
            std::mt19937_64 g(t + 1);
            for (int k = 0; k < 25; ++k) {
                std::vector<int64_t> r(1 + g() % 300);
                for (auto& x : r) x = g() % 3 ? (int64_t) (g() % rows) : (int64_t) (g() % 50);   // some again and again
                if (k == 0) r[0] = rows - 1;
                std::vector<uint8_t> out(r.size() * rb), ref(rb);
                if (k % 3 == 0) f.ahead(r.data(), r.size() / 2);
                if (k % 6 == 0) f.ahead(r.data() + r.size() / 4, r.size() / 2);
                if (!f.read(r.data(), r.size(), out.data())) { ++wrong; continue; }
                for (size_t i = 0; i < r.size(); ++i)
                    if (pread(fd, ref.data(), rb, (off_t) (base + r[i] * rb)) != (ssize_t) rb || std::memcmp(ref.data(), out.data() + i * rb, rb)) ++wrong;
            }
        });
        for (auto& x : th) x.join();
        std::printf("%s 4 threads, cache %zu KiB: %lld rows asked for, %lld read, %d wrong\n", wrong ? "FAIL" : "ok  ", f.cache_bytes() >> 10, (long long) f.asked, (long long) f.reads, (int) wrong);
        bad += wrong;
    }
    std::mt19937_64 g(now() * 1000);
    for (const int depth : {1, 8, 16, 32, 64, 128}) {
        ae::RowFile f(path, base, rb, 0, depth);
        const int n = depth == 1 ? 3000 : 40000;
        std::vector<int64_t> r(n);
        for (auto& x : r) x = (int64_t) (g() % rows);
        std::vector<uint8_t> out(r.size() * rb);
        const double t = now();
        f.read(r.data(), r.size(), out.data());
        const double d = now() - t;
        std::printf("%3d at once: %6.0f rows/s\n", depth, n / d);
    }
    for (const int per : {16, 32, 64}) {
        ae::RowFile f(path, base, rb, 0, 128);
        double sum = 0, worst = 0;
        for (int k = 0; k < 400; ++k) {
            std::vector<int64_t> r(per);
            for (auto& x : r) x = (int64_t) (g() % rows);
            std::vector<uint8_t> out(r.size() * rb);
            const double t = now();
            f.read(r.data(), r.size(), out.data());
            const double d = now() - t;
            sum += d; worst = std::max(worst, d);
        }
        std::printf("%d rows: %.3f ms (worst of 400: %.2f)\n", per, sum / 400 * 1000, worst * 1000);
    }
    return bad ? 1 : 0;
}
