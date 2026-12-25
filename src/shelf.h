// autumn-engine: the experts the cards do not hold (--load-mode).  They are read from the model's files past the page
// cache, many pieces at once, and kept in RAM as far as a budget goes; the rest stay on the SSD until they are picked.
//
// PieceReader: a few threads with direct reads.  Shelf: the places in RAM and who is in them; the least used one of late
// gives its place to an expert that was picked and is not there.
#pragma once
#include "pace.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ae {

class PieceReader {
public:
    // len bytes of a file from off on: the first n0 to a, the rest to b
    struct Piece { int file; size_t off, len; uint8_t* a; size_t n0; uint8_t* b; };
    // a set of pieces that is waited for
    struct Batch { std::atomic<int> left{0}; std::vector<Batch*> also; };   // also: others that are waited for with it

    PieceReader(const std::vector<std::string>& paths, bool direct, int threads = 8) {
        for (const auto& p : paths) {
            int fd = direct ? open(p.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC) : -1;
            bool d = false;
            if (fd >= 0) {   // some file systems take the flag and then refuse the reads
                void* t = nullptr;
                if (posix_memalign(&t, ALIGN, ALIGN) == 0) { d = pread(fd, t, ALIGN, 0) > 0; std::free(t); }
                if (!d) { close(fd); fd = -1; }
            }
            if (fd < 0) fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
            fds_.push_back(fd);
            direct_.push_back(d);
            all_direct_ = all_direct_ && d;
        }
        for (int i = 0; i < threads; ++i) th_.emplace_back([this]() { work(); });
    }
    ~PieceReader() {
        pace.on = false;
        { std::lock_guard<std::mutex> g(m_); stop_ = true; }
        cv_.notify_all();
        for (auto& t : th_) t.join();
        for (int fd : fds_) if (fd >= 0) close(fd);
    }
    PieceReader(const PieceReader&) = delete;
    PieceReader& operator=(const PieceReader&) = delete;
    bool direct() const { return all_direct_; }

    void add(const Piece& p, Batch& b, bool soon = false) {
        std::vector<Job> v;
        for (size_t o = 0; o < p.len;) {   // cut where the file's own chunks end
            const size_t at = p.off + o, n = std::min(p.len - o, CHUNK - at % CHUNK);
            v.push_back({p.file, at, n, o, p.a, p.n0, p.b, &b});
            o += n;
        }
        b.left += (int) v.size();
        {
            std::lock_guard<std::mutex> g(m_);
            if (soon) q_.insert(q_.begin(), v.begin(), v.end());
            else q_.insert(q_.end(), v.begin(), v.end());
        }
        if (v.size() > 1) cv_.notify_all(); else cv_.notify_one();
    }
    void wait(Batch& b) {
        std::unique_lock<std::mutex> g(m_);
        done_.wait(g, [&] { for (const Batch* o : b.also) if (o->left.load() != 0) return false; return b.left.load() == 0; });
        b.also.clear();
    }
    static bool there(const Batch& b) { return b.left.load() == 0; }
    // a set that was asked for without haste is needed now: before everything else
    void hurry(const Batch& b) {
        std::lock_guard<std::mutex> g(m_);
        std::stable_partition(q_.begin(), q_.end(), [&](const Job& j) { return j.bt == &b; });
    }
    bool failed() const { return failed_; }
    std::atomic<long long> bytes{0};
    Pace pace;

private:
    static constexpr size_t CHUNK = 512 << 10, ALIGN = 4096;
    struct Job { int file; size_t at, n, o; uint8_t* a; size_t n0; uint8_t* b; Batch* bt; };
    std::vector<int> fds_;
    std::vector<char> direct_;
    bool all_direct_ = true;
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    std::deque<Job> q_;
    bool stop_ = false;
    std::atomic<bool> failed_{false};

    bool read(const Job& j, uint8_t* buf) {
        const bool d = direct_[j.file];
        const size_t a0 = d ? j.at / ALIGN * ALIGN : j.at, skip = j.at - a0, want = skip + j.n;
        const size_t len = d ? (want + ALIGN - 1) / ALIGN * ALIGN : want;
        size_t got = 0;
        while (got < want) {   // the file may end inside the last block
            const ssize_t r = pread(fds_[j.file], buf + got, len - got, (off_t) (a0 + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            got += (size_t) r;
            if (d && got < want && got % ALIGN) return false;
        }
        const uint8_t* s = buf + skip;
        const size_t n0 = j.o < j.n0 ? std::min(j.n, j.n0 - j.o) : 0;
        if (n0) std::memcpy(j.a + j.o, s, n0);
        if (j.n > n0) std::memcpy(j.b + (j.o + n0 - j.n0), s + n0, j.n - n0);
        return true;
    }
    void work() {
        void* mem = nullptr;
        if (posix_memalign(&mem, ALIGN, CHUNK + 2 * ALIGN) != 0) { failed_ = true; return; }
        for (;;) {
            Job j;
            bool idle;
            {
                std::unique_lock<std::mutex> g(m_);
                idle = q_.empty();
                cv_.wait(g, [&] { return stop_ || !q_.empty(); });
                if (stop_) break;
                j = q_.front();
                q_.pop_front();
            }
            pace.gate();
            if (!read(j, (uint8_t*) mem)) failed_ = true;
            pace.done(j.n, idle);
            bytes += (long long) j.n;
            if (j.bt->left.fetch_sub(1) == 1) { { std::lock_guard<std::mutex> g(m_); } done_.notify_all(); }
        }
        std::free(mem);
    }
};

// address space on a socket's memory (preferred, not forced), in large pages where the system has them
inline uint8_t* socket_memory(size_t n, int node) {
    void* b = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (b == MAP_FAILED) return nullptr;
    unsigned long mask = 1ul << node;
    syscall(SYS_mbind, b, n, 1 /* MPOL_PREFERRED */, &mask, 64ul, 0u);
    madvise(b, n, MADV_HUGEPAGE);
    return (uint8_t*) b;
}

// Places for experts.  An expert of layer l takes size[l] bytes in each of `parts` buffers; layers of one size share their
// places (a "class").  Used by one thread at a time.
class Shelf {
public:
    int parts = 1;
    uint8_t* buf[2] = {nullptr, nullptr};
    std::vector<int64_t> off;                 // [l * NE + e]: where it is in each buffer, -1: on the SSD
    std::vector<float> heat;                  // [l * NE + e]: how often it was picked of late (as of `when`)
    std::vector<uint32_t> when;
    long long hits = 0, misses = 0;
    double half_life = 1024;                  // tokens

    void init(int layers, int experts, const std::vector<size_t>& size) {
        NE = experts;
        off.assign((size_t) layers * NE, -1);
        heat.assign(off.size(), 0.f);
        when.assign(off.size(), 0);
        cls_.clear();
        of_.assign(layers, 0);
        for (int l = 0; l < layers; ++l) {
            size_t c = 0;
            while (c < cls_.size() && cls_[c].size != size[l]) ++c;
            if (c == cls_.size()) cls_.push_back({size[l], 0, 0, {}, {}, {}, {}, {}});
            ++cls_[c].layers;
            of_[l] = (int) c;
        }
        // every class has address space for all its layers' experts
        space_ = 0;
        for (auto& c : cls_) { c.base = space_; space_ += (((size_t) c.layers * NE * c.size) + HUGE - 1) / HUGE * HUGE; }
    }
    // the experts to hold, the most used first, until `bytes` (all buffers together) are used; every class has at least one
    // layer's worth of places.  Returns how many of the list got a place.
    size_t fill(const std::vector<int>& list, size_t bytes) {
        std::vector<int> n(cls_.size(), 0), most(cls_.size(), 0);
        size_t used = 0, k = 0;
        for (int i : list) ++most[of_[i / NE]];
        for (size_t c = 0; c < cls_.size(); ++c) used += (size_t) (n[c] = std::min(most[c], NE)) * cls_[c].size * parts;
        std::vector<int> got(cls_.size(), 0);
        for (int i : list) {
            const int c = of_[i / NE];
            if (got[c] == n[c]) {
                if (used + cls_[c].size * parts > bytes) continue;
                used += cls_[c].size * parts;
                ++n[c];
            }
            ++got[c];
        }
        for (size_t c = 0; c < cls_.size(); ++c) {
            cls_[c].who.assign(n[c], -1);
            cls_[c].stamp.assign(n[c], 0);
            cls_[c].gone.clear();
            cls_[c].idle.clear();
            cls_[c].held.clear();
        }
        std::vector<int> next(cls_.size(), 0);
        for (int i : list) {
            Class& c = cls_[of_[i / NE]];
            int& s = next[of_[i / NE]];
            if (s == (int) c.who.size()) continue;
            c.who[s] = i;
            off[i] = (int64_t) (c.base + (size_t) s * c.size);
            ++s; ++k;
        }
        return k;
    }
    // the experts given places are still to be read (while the engine answers already), in the list's order: they keep their
    // places, but are not there (off: -1) until came()
    void expect(const std::vector<int>& list) {
        soon_.assign(off.size(), -1);
        for (int i : list) if (off[i] >= 0) {
            soon_[i] = off[i];
            cls_[of_[i / NE]].who[slot(cls_[of_[i / NE]], i)] = SOON;
            off[i] = -1;
            to_come.push_back(i);
            left += size_of(i / NE) * parts;
        }
    }
    std::deque<int> to_come;                  // not asked for yet
    size_t left = 0;                          // the bytes of all that are not there
    bool awaited(int i) const { return !soon_.empty() && soon_[i] >= 0; }
    int64_t place_of(int i) const { return soon_[i]; }
    // it is there now, or is read right away by who asks (the filler leaves it out then)
    void came(int i) {
        Class& c = cls_[of_[i / NE]];
        off[i] = soon_[i];
        soon_[i] = -1;
        left -= c.size * parts;
        const int s = slot(c, i);
        c.who[s] = i;
        c.stamp[s] = call_;
    }
    // memory not taken after all: the last ones of the list do not come
    size_t call_off(size_t bytes) {
        size_t n = 0;
        for (size_t k = to_come.size(); k-- > 0 && n < bytes;) {
            const int i = to_come[k];
            if (!awaited(i)) { to_come.erase(to_come.begin() + (std::ptrdiff_t) k); continue; }
            Class& c = cls_[of_[i / NE]];
            if ((int) (c.who.size() - c.gone.size()) <= std::min<int>(NE, (int) c.who.size())) continue;   // a layer's worth stays
            const int s = (int) (((size_t) soon_[i] - c.base) / c.size);
            to_come.erase(to_come.begin() + (std::ptrdiff_t) k);
            soon_[i] = -1;
            left -= c.size * parts;
            c.who[s] = GONE;
            c.gone.push_back(s);
            n += c.size * parts;
        }
        return n;
    }
    // n more places in every class, which hold nothing yet
    void spare(int n) {
        for (Class& c : cls_)
            for (int k = 0; k < n && !c.who.empty() && c.who.size() < (size_t) c.layers * NE; ++k) { c.idle.push_back((int) c.who.size()); c.who.push_back(FREE); c.stamp.push_back(0); }
    }
    // an expert's rows are read by another thread: its place stays as it is until let_go (or trade)
    void hold(int i) { Class& c = cls_[of_[i / NE]]; c.held.insert(slot(c, i)); }
    void let_go(int i) { Class& c = cls_[of_[i / NE]]; c.held.erase(slot(c, i)); }
    // a place for an expert of layer l that another thread fills (-1: none is free), and back
    int64_t lend(int l) {
        Class& c = cls_[of_[l]];
        if (c.idle.empty()) return -1;
        const int s = c.idle.back();
        c.idle.pop_back();
        c.who[s] = LENT;
        return (int64_t) (c.base + (size_t) s * c.size);
    }
    void take_lent(int l, int64_t at) { Class& c = cls_[of_[l]]; const int s = (int) (((size_t) at - c.base) / c.size); c.who[s] = FREE; c.idle.push_back(s); }
    // expert a (held) leaves for a card, b comes from it: to the lent place at, or to none (-1)
    void trade(int a, int b, int64_t at) {
        Class& c = cls_[of_[a / NE]];
        const int s = slot(c, a);
        c.held.erase(s);
        c.who[s] = FREE;
        c.idle.push_back(s);
        off[a] = -1;
        heat[b] = std::max(warmth(b), 1.f);
        when[b] = now_;
        if (at >= 0) { off[b] = at; c.who[slot(c, b)] = b; c.stamp[slot(c, b)] = 0; }
        if (log) { const uint32_t r[4] = {now_, 0, (uint32_t) a, (uint32_t) b}; std::fwrite(r, 4, 4, log); }
    }
    size_t space() const { return space_; }               // a buffer's address space
    // the parts of a buffer in use: (from, bytes)
    std::vector<std::pair<size_t, size_t>> ranges() const {
        std::vector<std::pair<size_t, size_t>> v;
        for (auto& c : cls_) if (!c.who.empty()) v.push_back({c.base, c.who.size() * c.size});
        return v;
    }
    // a new place for expert i, which has none
    void add(int i) {
        Class& c = cls_[of_[i / NE]];
        if (c.who.size() >= (size_t) c.layers * NE) { take(i); return; }
        c.who.push_back(i);
        c.stamp.push_back(0);
        const size_t s = c.who.size() - 1;
        off[i] = (int64_t) (c.base + s * c.size);
        if (lock) pages(c, (int) s, true);
    }
    size_t size_of(int l) const { return cls_[of_[l]].size; }
    size_t places() const { size_t n = 0; for (auto& c : cls_) n += c.who.size() - c.gone.size(); return n; }
    size_t held() const { size_t n = 0; for (auto& c : cls_) n += (c.who.size() - c.gone.size()) * c.size * parts; return n; }

    // a token more was computed; the experts of the next call keep their places until the one after it
    void tick(int tokens) { now_ += (uint32_t) tokens; }
    void begin() { ++call_; }
    void touch(int i, float n) {
        if (log) { const uint32_t r[4] = {now_, call_, (uint32_t) i, (uint32_t) n}; std::fwrite(r, 4, 4, log); }
        heat[i] = warmth(i) + n;
        when[i] = now_;
        if (off[i] >= 0) { Class& c = cls_[of_[i / NE]]; c.stamp[slot(c, i)] = call_; ++hits; }
    }
    float warmth(int i) const { return heat[i] == 0.f ? 0.f : heat[i] * std::exp2f(-(float) (now_ - when[i]) / (float) half_life); }

    // a place for expert i (which has none): a free one, else the least used one's among some looked at, not of this call.
    // -1: none (every place holds an expert of this call)
    int64_t take(int i) {
        ++misses;
        const int ci = of_[i / NE];
        Class& c = cls_[ci];
        // while the places are being filled: the place of the least used one that is still to come
        for (size_t k = to_come.size(), seen = 0; k-- > 0 && seen < 256; ++seen) {
            const int j = to_come[k];
            const bool mine = of_[j / NE] == ci;
            if (awaited(j) && !mine) continue;
            const int64_t at = awaited(j) ? soon_[j] : -1;
            to_come.erase(to_come.begin() + (std::ptrdiff_t) k);
            if (at < 0) continue;
            soon_[j] = -1;
            left -= c.size * parts;
            const int s = (int) (((size_t) at - c.base) / c.size);
            c.who[s] = i;
            c.stamp[s] = call_;
            return off[i] = at;
        }
        const int n = (int) c.who.size();
        int best = -1;
        if (!c.idle.empty()) { best = c.idle.back(); c.idle.pop_back(); }
        int least = -1;
        float bw = 0.f;
        for (int t = 0, seen = 0; best < 0 && t < 8 * LOOK && seen < LOOK; ++t) {
            const int s = (int) (rnd() % (uint32_t) n);
            if (c.who[s] < 0 || c.stamp[s] == call_ || c.held.count(s)) continue;
            const float w = warmth(c.who[s]);
            if (least < 0 || w < bw) { least = s; bw = w; }
            ++seen;
        }
        if (best < 0) best = least;
        for (int s = 0; s < n && best < 0; ++s) if (c.who[s] >= 0 && c.stamp[s] != call_ && !c.held.count(s)) best = s;
        if (best < 0) return -1;
        if (c.who[best] >= 0) off[c.who[best]] = -1;
        c.who[best] = i;
        c.stamp[best] = call_;
        return off[i] = (int64_t) (c.base + (size_t) best * c.size);
    }
    // expert a leaves for a card and b comes from it: b takes a's place if a has one (both of one layer)
    void swap(int a, int b) {
        if (log) { const uint32_t r[4] = {now_, 0, (uint32_t) a, (uint32_t) b}; std::fwrite(r, 4, 4, log); }
        heat[b] = std::max(warmth(b), 1.f);
        when[b] = now_;
        if (awaited(a)) { soon_[b] = soon_[a]; soon_[a] = -1; to_come.push_front(b); return; }   // (not on its way yet) then b comes instead
        off[b] = off[a];
        off[a] = -1;
        if (off[b] >= 0) { Class& c = cls_[of_[b / NE]]; c.who[slot(c, b)] = b; }
    }
    // memory given back to the system, the least used experts' first, until `bytes` are freed; returns how many were
    size_t give_back(size_t bytes) {
        std::vector<std::pair<float, std::pair<int, int>>> v;
        for (size_t k = 0; k < cls_.size(); ++k) {
            Class& c = cls_[k];
            for (int s = 0; s < (int) c.who.size(); ++s)
                if ((c.who[s] >= 0 || c.who[s] == FREE) && c.stamp[s] != call_ && !c.held.count(s)) v.push_back({c.who[s] >= 0 ? warmth(c.who[s]) : -1.f, {(int) k, s}});
        }
        std::sort(v.begin(), v.end());
        size_t freed = 0;
        for (auto& [w, ks] : v) {
            if (freed >= bytes) break;
            Class& c = cls_[ks.first];
            if ((int) (c.who.size() - c.gone.size()) <= std::min<int>(NE, (int) c.who.size())) continue;   // a layer's worth stays
            if (c.who[ks.second] >= 0) off[c.who[ks.second]] = -1;
            else c.idle.erase(std::find(c.idle.begin(), c.idle.end(), ks.second));
            c.who[ks.second] = GONE;
            c.gone.push_back(ks.second);
            pages(c, ks.second, false);
            freed += c.size * parts;
        }
        return freed;
    }
    // places taken back while there is memory again
    size_t take_back(size_t bytes) {
        size_t n = 0;
        for (bool any = true; any && n < bytes;) {
            any = false;
            for (auto& c : cls_) {
                if (c.gone.empty() || n + c.size * parts > bytes) continue;
                const int s = c.gone.back();
                c.gone.pop_back();
                c.who[s] = FREE;
                c.idle.push_back(s);
                pages(c, s, true);
                n += c.size * parts;
                any = true;
            }
        }
        return n;
    }
    bool lock = false;                        // the places are locked in RAM
    std::FILE* log = nullptr;                 // (development) what is picked: token, call, expert, times (tests/shelf_sim.cpp)

private:
    static constexpr int FREE = -1, GONE = -2, SOON = -3, LENT = -4, LOOK = 48;
    std::vector<int64_t> soon_;               // [l * NE + e]: the place of one that is still to be read, else -1
    static constexpr size_t HUGE = (size_t) 2 << 20;
    struct Class { size_t size; size_t base; int layers; std::vector<int> who; std::vector<uint32_t> stamp; std::vector<int> gone, idle; std::set<int> held; };   // gone, idle: the places of these kinds
    int NE = 0;
    std::vector<Class> cls_;
    std::vector<int> of_;
    size_t space_ = 0;
    uint32_t now_ = 0, call_ = 1, seed_ = 2463534242u;
    int slot(const Class& c, int i) const { return (int) (((size_t) off[i] - c.base) / c.size); }
    uint32_t rnd() { seed_ ^= seed_ << 13; seed_ ^= seed_ >> 17; seed_ ^= seed_ << 5; return seed_; }
    void pages(const Class& c, int s, bool back) {
        for (int p = 0; p < parts; ++p) {
            const size_t a = ((size_t) (buf[p] + c.base + (size_t) s * c.size) + 4095) / 4096 * 4096, b = (size_t) (buf[p] + c.base + (size_t) (s + 1) * c.size) / 4096 * 4096;
            if (b <= a) continue;
            if (back) { if (lock) mlock((void*) a, b - a); }
            else { if (lock) munlock((void*) a, b - a); madvise((void*) a, b - a, MADV_DONTNEED); }
        }
    }
};

}  // namespace ae
