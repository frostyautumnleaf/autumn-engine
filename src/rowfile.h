// autumn-engine: the rows of a table that stays on the SSD (--offload-ngram-table).  Rows are read past the page cache
// (O_DIRECT), so the table takes no RAM, and many at once: a token needs a handful of rows from places that have nothing
// to do with each other, and an SSD answers 32 such questions in about the time of one.  The kernel's own asynchronous
// I/O (io_submit, linux/aio_abi.h) does that from one thread, without another library.
//
// Rows that were read lately are kept in a small cache (the pairs and triples of words that a text repeats).
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <time.h>
#include <vector>

namespace ae {

class RowFile {
public:
    // rows of row_bytes at base, base + stride, ... of the file.  cache_bytes: 0 for no cache.
    RowFile(const std::string& path, size_t base, size_t row_bytes, size_t cache_bytes, int depth = 128)
        : base_(base), rb_(row_bytes), depth_(std::max(1, depth)) {
        fd_ = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd_ < 0) { why_ = std::strerror(errno); return; }
        struct stat st;
        if (fstat(fd_, &st) == 0) size_ = (size_t) st.st_size;
        // the smallest piece the disk gives out directly: 512 bytes on most, 4096 on some
        for (const size_t s : {(size_t) 512, (size_t) 4096}) {
            Buf b(s, s);
            if (pread(fd_, b.p, s, 0) == (ssize_t) s) { sector_ = s; break; }
        }
        if (!sector_) { why_ = "the file system does not read directly"; close(fd_); fd_ = -1; return; }
        slot_ = (rb_ + sector_ - 1 + sector_ - 1) / sector_ * sector_;
        std::unique_ptr<Ring> r = ring();
        if (!r) { why_ = std::string("io_setup: ") + std::strerror(errno); close(fd_); fd_ = -1; return; }
        put_back(std::move(r));
        if (cache_bytes >= 64 * (rb_ + 8)) {
            sets_ = cache_bytes / (WAYS * (rb_ + sizeof(int64_t)));
            keys_.assign(sets_ * WAYS, -1);
            data_.resize(sets_ * WAYS * rb_);
            next_.assign(sets_, 0);
        }
    }
    ~RowFile() {
        if (fly_) reap(*fly_, true);
        fly_.reset();
        rings_.clear();
        if (fd_ >= 0) close(fd_);
    }
    RowFile(const RowFile&) = delete;
    RowFile& operator=(const RowFile&) = delete;

    bool ok() const { return fd_ >= 0; }
    const std::string& why() const { return why_; }
    size_t sector() const { return sector_; }
    size_t cache_bytes() const { return data_.size() + keys_.size() * sizeof(int64_t); }

    // start reading rows that will be asked for soon, and come back at once: they go into the cache (without one, or with
    // as many under way as fit, nothing happens)
    void ahead(const int64_t* rows, size_t n) {
        if (!sets_) return;
        std::lock_guard<std::mutex> f(fly_m_);
        if (!fly_ && !(fly_ = ring())) return;
        Ring& r = *fly_;
        reap(r, false);
        int k = 0;
        {
            std::lock_guard<std::mutex> g(cache_m_);
            for (size_t i = 0; i < n && k < (int) r.idle.size(); ++i) {
                if (lookup(rows[i])) continue;
                bool there = false;
                for (int s = 0; s < depth_ && !there; ++s) there = r.busy[s] && r.row[s] == rows[i];
                if (there) continue;
                const int s = r.idle[r.idle.size() - 1 - k];
                prepare(r, s, rows[i]);
                r.busy[s] = 1;
                r.list[k++] = &r.cb[s];
            }
        }
        const long g = k ? syscall(SYS_io_submit, r.ctx, (long) k, r.list.data()) : 0;
        const size_t went = g > 0 ? (size_t) g : 0;
        for (size_t i = went; i < (size_t) k; ++i) r.busy[r.idle[r.idle.size() - 1 - i]] = 0;
        r.idle.resize(r.idle.size() - went);
        reads += (long long) went;
        flying_ = depth_ - (int) r.idle.size();
    }

    // rows[i]'s bytes to out + i * row_bytes, for every i; from any thread.  false: the disk failed (out is not whole)
    bool read(const int64_t* rows, size_t n, uint8_t* out) {
        asked += (long long) n;
        if (flying_ > 0) {   // what was read ahead is about to be asked for
            std::lock_guard<std::mutex> f(fly_m_);
            reap(*fly_, true);
            flying_ = 0;
        }
        thread_local std::vector<std::pair<int64_t, uint32_t>> want;   // what the cache does not have, by row
        want.clear();
        if (sets_) {
            std::lock_guard<std::mutex> g(cache_m_);
            for (size_t i = 0; i < n; ++i) {
                const uint8_t* c = lookup(rows[i]);
                if (c) std::memcpy(out + i * rb_, c, rb_);
                else want.push_back({rows[i], (uint32_t) i});
            }
        } else for (size_t i = 0; i < n; ++i) want.push_back({rows[i], (uint32_t) i});
        if (want.empty()) return true;
        std::sort(want.begin(), want.end());
        std::unique_ptr<Ring> r = ring();
        if (!r) return false;
        // one read for each different row, its first place in want
        thread_local std::vector<uint32_t> first;
        first.clear();
        for (size_t i = 0; i < want.size(); ++i) if (i == 0 || want[i].first != want[i - 1].first) first.push_back((uint32_t) i);
        reads += (long long) first.size();
        size_t sent = 0, done = 0;
        bool good = true;
        std::vector<int>& idle = r->idle;
        while (done < first.size()) {
            int k = 0;
            while (good && sent + k < first.size() && k < (int) idle.size()) {
                const int s = idle[idle.size() - 1 - k];
                prepare(*r, s, want[first[sent + k]].first);
                r->of[s] = (uint32_t) (sent + k);
                r->list[k++] = &r->cb[s];
            }
            if (k > 0) {
                const long g = syscall(SYS_io_submit, r->ctx, (long) k, r->list.data());
                if (g > 0) { sent += (size_t) g; idle.resize(idle.size() - (size_t) g); }
                else if (g < 0 && errno != EAGAIN && errno != EINTR) good = false;
            }
            const size_t flying = (size_t) depth_ - idle.size();
            if (flying == 0) { if (!good) break; continue; }
            const long g = syscall(SYS_io_getevents, r->ctx, 1L, (long) flying, r->ev.data(), nullptr);
            for (long e = 0; e < g; ++e) {
                const int s = (int) r->ev[e].data;
                const uint32_t f = r->of[s];
                size_t i = first[f];
                const int64_t row = want[i].first;
                const size_t at = base_ + (size_t) row * rb_, off = at % sector_;
                // the file may end inside the last sector
                if (r->ev[e].res < (int64_t) (off + rb_)) good = false;
                else {
                    const uint8_t* src = r->buf.p + (size_t) s * slot_ + off;
                    for (; i < want.size() && want[i].first == row; ++i) std::memcpy(out + (size_t) want[i].second * rb_, src, rb_);
                }
                idle.push_back(s);
                ++done;
            }
            if (!good && idle.size() == (size_t) depth_) break;
        }
        put_back(std::move(r));
        if (good && sets_) {
            std::lock_guard<std::mutex> g(cache_m_);
            for (const uint32_t i : first) store(want[i].first, out + (size_t) want[i].second * rb_);
        }
        return good;
    }

    std::atomic<long long> asked{0}, reads{0};   // rows asked for, rows read from the disk

private:
    struct Buf {
        uint8_t* p = nullptr;
        Buf(size_t n, size_t align) { if (posix_memalign((void**) &p, std::max<size_t>(align, 4096), n) != 0) p = nullptr; }
        ~Buf() { std::free(p); }
        Buf(const Buf&) = delete;
        Buf& operator=(const Buf&) = delete;
    };
    // one thread's reads under way
    struct Ring {
        aio_context_t ctx = 0;
        Buf buf;
        std::vector<iocb> cb;
        std::vector<iocb*> list;
        std::vector<io_event> ev;
        std::vector<uint32_t> of;     // read(): which of its rows
        std::vector<int64_t> row;     // ahead(): the row, and whether it is under way
        std::vector<char> busy;
        std::vector<int> idle;
        Ring(int depth, size_t slot) : buf((size_t) depth * slot, 4096), cb(depth), list(depth), ev(depth), of(depth), row(depth), busy(depth) { for (int i = 0; i < depth; ++i) idle.push_back(i); }
        ~Ring() { if (ctx) syscall(SYS_io_destroy, ctx); }
    };
    static constexpr int WAYS = 4;
    int fd_ = -1;
    size_t base_, rb_, size_ = 0, sector_ = 0, slot_ = 0;
    int depth_;
    std::string why_;
    std::mutex rings_m_, cache_m_;
    std::vector<std::unique_ptr<Ring>> rings_;
    size_t sets_ = 0;
    std::vector<int64_t> keys_;
    std::vector<uint8_t> data_, next_;

    std::mutex fly_m_;
    std::unique_ptr<Ring> fly_;       // ahead()'s
    std::atomic<int> flying_{0};

    void prepare(Ring& r, int s, int64_t row) const {
        const size_t at = base_ + (size_t) row * rb_, a = at / sector_ * sector_;
        const size_t b = std::min((at + rb_ + sector_ - 1) / sector_ * sector_, a + slot_);
        iocb& c = r.cb[s];
        std::memset(&c, 0, sizeof c);
        c.aio_fildes = (uint32_t) fd_;
        c.aio_lio_opcode = IOCB_CMD_PREAD;
        c.aio_buf = (uint64_t) (r.buf.p + (size_t) s * slot_);
        c.aio_nbytes = b - a;
        c.aio_offset = (int64_t) a;
        c.aio_data = (uint64_t) s;
        r.row[s] = row;
    }
    // what ahead() asked for and has come, into the cache; all: wait for the rest of it
    void reap(Ring& r, bool all) {
        for (;;) {
            const long out = depth_ - (long) r.idle.size();
            if (out == 0) return;
            timespec none{0, 0};
            const long g = syscall(SYS_io_getevents, r.ctx, all ? out : 0L, out, r.ev.data(), all ? nullptr : &none);
            if (g < 0 && errno == EINTR) continue;
            if (g <= 0) return;
            std::lock_guard<std::mutex> c(cache_m_);
            for (long e = 0; e < g; ++e) {
                const int s = (int) r.ev[e].data;
                const size_t off = (base_ + (size_t) r.row[s] * rb_) % sector_;
                if (r.ev[e].res >= (int64_t) (off + rb_)) store(r.row[s], r.buf.p + (size_t) s * slot_ + off);
                r.busy[s] = 0;
                r.idle.push_back(s);
            }
            if (!all) return;
        }
    }

    std::unique_ptr<Ring> ring() {
        {
            std::lock_guard<std::mutex> g(rings_m_);
            if (!rings_.empty()) { auto r = std::move(rings_.back()); rings_.pop_back(); return r; }
        }
        auto r = std::make_unique<Ring>(depth_, slot_);
        if (!r->buf.p || syscall(SYS_io_setup, (unsigned) depth_, &r->ctx) != 0) { r->ctx = 0; return nullptr; }
        return r;
    }
    void put_back(std::unique_ptr<Ring> r) {
        std::lock_guard<std::mutex> g(rings_m_);
        rings_.push_back(std::move(r));
    }
    size_t set_of(int64_t row) const { return (size_t) (((uint64_t) row * 0x9E3779B97F4A7C15ull) >> 20) % sets_; }
    const uint8_t* lookup(int64_t row) const {
        const size_t s = set_of(row) * WAYS;
        for (int w = 0; w < WAYS; ++w) if (keys_[s + w] == row) return data_.data() + (s + w) * rb_;
        return nullptr;
    }
    void store(int64_t row, const uint8_t* bytes) {
        const size_t q = set_of(row), s = q * WAYS;
        for (int w = 0; w < WAYS; ++w) if (keys_[s + w] == row) return;
        const size_t at = s + next_[q];
        next_[q] = (uint8_t) ((next_[q] + 1) % WAYS);   // the oldest of the four goes
        keys_[at] = row;
        std::memcpy(data_.data() + at * rb_, bytes, rb_);
    }
};

}  // namespace ae
