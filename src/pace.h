// autumn-engine: reading a large model from a drive that tires.
//
// Some SSDs fall from 400 MB/s to 20 after some 80 GB read in one go, for every program that uses them, and stay there as
// long as they are kept busy; left alone they are back within a minute or two.  Loading then rests instead of crawling on:
// one small read every few seconds shows when the drive has recovered.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <mutex>
#include <thread>

namespace ae {

class Pace {
public:
    std::atomic<bool> on{false};   // while a model loads

    // before a read: waits while the drive rests
    void gate() {
        if (!on) return;
        std::unique_lock<std::mutex> g(m_);
        while (rest_ && on) {
            if (prober_ == std::this_thread::get_id()) return;
            const double now = ms();
            // (one who began and found nothing more to read gives way after 3 s: the others hold the last pieces)
            if (now >= next_ && (prober_ == std::thread::id() || now - t0_ > 3000)) { prober_ = std::this_thread::get_id(); n_ = 0; t0_ = now; return; }
            cv_.wait_for(g, std::chrono::milliseconds(200));
        }
    }
    // after a read of n bytes; idle: the reader had to wait for something to read before it (then a slow stretch is not the drive's doing)
    void done(size_t n, bool idle) {
        if (!on) return;
        std::lock_guard<std::mutex> g(m_);
        const double now = ms();
        if (rest_) {
            if (prober_ != std::this_thread::get_id()) return;
            n_ += n;
            if (n_ < (4u << 20)) return;
            const double mbs = (double) n_ / 1e3 / (now - t0_ + 1e-3), s = (now - since_) / 1e3;
            prober_ = std::thread::id();
            if (mbs > BACK || s > MOST) {
                std::fprintf(stderr, mbs > BACK ? "the drive is back after %.0f s\n" : "the drive did not recover in %.0f s; reading on\n", s);
                rest_ = false;
                tried_ += mbs <= BACK;
                n_ = 0; t0_ = now; slow_ = 0; idle_ = false;
                cv_.notify_all();
            } else next_ = now + 5000;
            return;
        }
        if (t0_ == 0) t0_ = now;
        n_ += n;
        idle_ |= idle;
        if (now - t0_ < 2500) return;
        const double mbs = (double) n_ / 1e3 / (now - t0_);
        if (mbs > best_) best_ = mbs;
        slow_ = !idle_ && best_ > FAST && mbs < TIRED ? slow_ + 1 : 0;
        n_ = 0; t0_ = now; idle_ = false;
        if (slow_ < 3 || tried_ >= 2) return;
        std::fprintf(stderr, "the drive has fallen to %.0f MB/s (it gave %.0f); reading rests until it has recovered, usually a minute or two\n", mbs, best_);
        rest_ = true;
        since_ = now;
        next_ = now + 20000;
    }

private:
    static constexpr double FAST = 240, TIRED = 80, BACK = 160, MOST = 180;   // MB/s; s
    std::mutex m_;
    std::condition_variable cv_;
    size_t n_ = 0;
    double t0_ = 0, best_ = 0, since_ = 0, next_ = 0;
    int slow_ = 0, tried_ = 0;
    bool idle_ = false, rest_ = false;
    std::thread::id prober_;
    static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
};

}  // namespace ae
