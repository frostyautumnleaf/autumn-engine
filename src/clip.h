// autumn-engine: a video file of a request (`video_url`, `input_video`, `video`) made into the frames the model reads.
// ffmpeg, a program of its own, takes them from the clip; they go on as a `video_frames` part (chat.h).  How many and how
// large follows Qwen's video processor: 2 frames a second, at least 4 and at most 768 of them, all together at most
// 12,288 tokens; a longer clip gets fewer frames a second.  A request changes that with "fps", "max_frames" and
// "max_tokens", in the part itself or in "video" (also "strata_video") beside the messages.
#pragma once
#include "base64.h"
#include "json.h"

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

extern char** environ;

namespace clip {

struct Error : std::runtime_error { using std::runtime_error::runtime_error; };

struct Options { double fps = 2; int max_frames = 768, max_tokens = 12288; };

inline bool is_clip(const js::Value& part) {
    const std::string ty = part["type"].str();
    return ty == "video_url" || ty == "input_video" || ty == "video";
}

inline void read_options(const js::Value& v, Options& o) {
    const auto num = [&](const char* k, double lo, double hi, double& to) {
        const js::Value* x = v.find(k);
        if (!x || x->is_null()) return;
        if (!x->is_num() || !(x->num() >= lo && x->num() <= hi)) throw Error(std::string("video ") + k + ": a number from " + js::dump(js::Value(lo)) + " to " + js::dump(js::Value(hi)));
        to = x->num();
    };
    double f = o.max_frames, t = o.max_tokens;
    num("fps", 0.05, 8, o.fps);
    num("max_frames", 1, 768, f);
    num("max_tokens", 256, 32768, t);
    o.max_frames = (int) f;
    o.max_tokens = (int) t;
}

// a program run to its end: its output (stdout and stderr together), its exit status (-1: not started, killed, too slow)
inline int run(const std::vector<std::string>& args, std::string& out, double seconds) {
    int p[2];
    if (pipe2(p, O_CLOEXEC) != 0) return -1;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, p[1], 1);
    posix_spawn_file_actions_adddup2(&fa, p[1], 2);
    std::vector<char*> av;
    for (const auto& a : args) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    pid_t pid = -1;
    const int rc = posix_spawnp(&pid, av[0], &fa, nullptr, av.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(p[1]);
    if (rc != 0) { close(p[0]); return -1; }
    fcntl(p[0], F_SETFL, O_NONBLOCK);
    const auto t0 = std::chrono::steady_clock::now();
    int st = 0;
    bool over = false, late = false;
    char buf[4096];
    for (;;) {
        ssize_t n;
        while ((n = read(p[0], buf, sizeof buf)) > 0) if (out.size() < 1 << 20) out.append(buf, (size_t) n);
        if (over) break;
        over = waitpid(pid, &st, WNOHANG) == pid;
        if (over) continue;   // what it wrote last
        if (!late && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > seconds) { late = true; kill(pid, SIGKILL); }
        usleep(2000);
    }
    close(p[0]);
    return !late && WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

struct Info { double seconds = 0; int w = 0, h = 0; };   // 0: not known
inline Info probe(const std::string& file) {
    Info r;
    std::string out;
    if (run({"ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "format=duration:stream=width,height,duration:stream_side_data=rotation", "-of", "json", file}, out, 30) != 0) return r;
    js::Value v;
    if (!js::parse(out, v) || v["streams"].a.empty()) return r;
    const js::Value& s = v["streams"].a[0];
    for (const js::Value* d : {&v["format"]["duration"], &s["duration"]})
        if (r.seconds <= 0) { const double x = std::atof(d->str().c_str()); if (std::isfinite(x) && x > 0) r.seconds = x; }
    r.w = (int) s["width"].integer();
    r.h = (int) s["height"].integer();
    for (const auto& sd : s["side_data_list"].a)
        if (sd["rotation"].is_num() && std::llabs(std::llround(sd["rotation"].num())) % 180 == 90) std::swap(r.w, r.h);   // as it is shown
    return r;
}

// the frames' size: each side a multiple of 32, all frames together within the tokens (two frames share a token)
inline void frame_size(int count, int w, int h, int max_tokens, int& tw, int& th) {
    const double F = 32, most = max_tokens * 2.0 * F * F, frames = std::ceil(count / 2.0) * 2;
    double hb = std::max(F, std::nearbyint(h / F) * F), wb = std::max(F, std::nearbyint(w / F) * F);
    if (frames * hb * wb > most) {
        const double beta = std::sqrt((double) count * h * w / most);
        hb = std::max(F, std::floor(h / beta / F) * F);
        wb = std::max(F, std::floor(w / beta / F) * F);
    }
    tw = (int) wb;
    th = (int) hb;
}

// a folder of its own for one clip, gone with it
struct Folder {
    std::string path;
    Folder() {
        std::string t = (std::filesystem::temp_directory_path() / "autumn-clip-XXXXXX").string();
        if (!mkdtemp(t.data())) throw Error("video: no temporary folder could be made");
        path = t;
    }
    ~Folder() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};

// the clip's bytes to a video_frames part
inline js::Value sample(const std::vector<uint8_t>& bytes, const Options& o) {
    Folder dir;
    const std::string file = dir.path + "/clip";
    std::ofstream(file, std::ios::binary).write((const char*) bytes.data(), (std::streamsize) bytes.size());
    const Info in = probe(file);
    int count = o.max_frames;
    double rate = o.fps;
    if (in.seconds > 0) {   // an even number of frames, so that none is alone
        count = std::max(4, std::min(o.max_frames, (int) (in.seconds * o.fps)));
        if (count % 2) count += count < o.max_frames ? 1 : -1;
        count = std::max(1, count);
        rate = count / in.seconds;
    }
    std::string scale = "scale=trunc(iw/32)*32:trunc(ih/32)*32:flags=bicubic";
    if (in.w > 0 && in.h > 0) {
        int tw, th;
        frame_size(count, in.w, in.h, o.max_tokens, tw, th);
        scale = "scale=" + std::to_string(tw) + ":" + std::to_string(th) + ":flags=bicubic";
    }
    char fps[64];
    std::snprintf(fps, sizeof fps, "fps=%.6f,", rate);
    std::string said;
    const int rc = run({"ffmpeg", "-nostdin", "-v", "error", "-y", "-i", file, "-an", "-sn", "-dn", "-vf", fps + scale, "-frames:v", std::to_string(count), "-q:v", "2", dir.path + "/f%04d.jpg"}, said, 180);
    js::Value frames = js::Value::array();
    for (int n = 1; n <= count; ++n) {
        char name[32];
        std::snprintf(name, sizeof name, "/f%04d.jpg", n);
        std::ifstream f(dir.path + name, std::ios::binary);
        if (!f) break;
        const std::vector<uint8_t> b(std::istreambuf_iterator<char>(f), {});
        js::Value x = js::Value::object();
        x.set("t", (n - 1) / rate);
        x.set("jpeg", ae::img::b64encode(b.data(), b.size()));
        frames.push(std::move(x));
    }
    if (frames.a.empty()) {
        if (rc == -1 && said.empty()) throw Error("a video file needs ffmpeg, which was not found (or took longer than three minutes): install it so that `ffmpeg` is on the PATH, or send the frames as a video_frames part");
        while (!said.empty() && std::isspace((unsigned char) said.back())) said.pop_back();
        throw Error("the video could not be read: " + (said.empty() ? std::string("ffmpeg found no picture in it") : said.substr(said.find_last_of('\n') + 1)));
    }
    js::Value part = js::Value::object();
    part.set("type", "video_frames");
    part.set("frames", std::move(frames));
    return part;
}

// a clip part as a video_frames part.  The last clips' frames are kept: a client sends its whole conversation every turn
inline js::Value frames_of(const js::Value& part, Options o, bool allow_files) {
    std::string url;
    for (const std::string& k : {part["type"].str(), std::string("video_url"), std::string("video"), std::string("url"), std::string("data")}) {
        const js::Value& v = part[k];
        if (v.is_obj()) { read_options(v, o); if (url.empty()) url = v["url"].str().empty() ? v["data"].str() : v["url"].str(); }
        else if (url.empty() && k != "type") url = v.str();
        if (!url.empty()) break;
    }
    read_options(part, o);
    std::vector<uint8_t> bytes;
    if (url.compare(0, 5, "data:") == 0) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos || url.find(";base64") > comma || !ae::img::b64decode(url.data() + comma + 1, url.size() - comma - 1, bytes)) throw Error("the video's data: URI is not base64");
    } else if (allow_files && (url.compare(0, 7, "file://") == 0 || (!url.empty() && url[0] == '/'))) {
        const std::string path = url[0] == '/' ? url : url.substr(7);
        std::ifstream f(path, std::ios::binary);
        if (!f) throw Error("the video cannot be opened: " + path);
        bytes.assign(std::istreambuf_iterator<char>(f), {});
    } else throw Error("give the video as a base64 data: URI, or its frames as a video_frames part (http URLs are not fetched)");
    if (bytes.empty()) throw Error("the video is empty");
    uint64_t h = 1469598103934665603ULL ^ bytes.size();
    for (const uint8_t b : bytes) h = (h ^ b) * 1099511628211ULL;
    const std::string key = std::to_string(h) + "/" + std::to_string(bytes.size()) + "/" + std::to_string(o.fps) + "/" + std::to_string(o.max_frames) + "/" + std::to_string(o.max_tokens);
    static std::mutex mu;
    static std::list<std::pair<std::string, js::Value>> kept;
    {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = kept.begin(); it != kept.end(); ++it)
            if (it->first == key) { kept.splice(kept.begin(), kept, it); return kept.front().second; }
    }
    js::Value r = sample(bytes, o);
    std::lock_guard<std::mutex> lk(mu);
    kept.emplace_front(key, r);
    if (kept.size() > 4) kept.pop_back();
    return r;
}

// the messages with every clip in them made into frames; false: there was none, `out` is as it was
inline bool expand(const js::Value& messages, const js::Value& asked, bool allow_files, js::Value& out) {
    bool any = false;
    for (const auto& m : messages.a) for (const auto& p : m["content"].a) any |= p.is_obj() && is_clip(p);
    if (!any) return false;
    Options o;
    if (asked.is_obj()) read_options(asked, o);
    out = messages;
    for (auto& m : out.a)
        for (auto& kv : m.o)
            if (kv.first == "content" && kv.second.is_arr())
                for (auto& p : kv.second.a) if (p.is_obj() && is_clip(p)) p = frames_of(p, o, allow_files);
    return true;
}

}  // namespace clip
