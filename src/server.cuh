// autumn-engine: the OpenAI-compatible HTTP server (`autumn-engine serve`).  One engine with --parallel chats (slots):
// that many requests are answered at the same time, their tokens in the same verify batches; the others wait in arrival
// order.  Streams (SSE) carry each round's tokens as they are decoded, with the speed so far; every response ends with
// full timings.  The prompt cache: every slot keeps its last conversation; a new request continues it where its tokens
// match, or restarts from a snapshot of the recurrent state (taken at each prompt's end and after a long system part),
// its own slot's or, for a beginning that chats share, another one's.
//
// What it runs is a kit K (kit_qwen.cuh, kit_ds.cuh): the engine, its drafter, the picture reader, and how a prompt is
// read, with the same names for the same things.
#pragma once
#include "base.cuh"
#include "chat.h"
#include "clip.h"
#include "image.cuh"
#include "rowfile.h"
#include "sampler.h"
#include "template.h"
#include "vision.cuh"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <fstream>
#include <iterator>

#include <atomic>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace srv {

using js::Value;

static std::atomic<bool> g_stop{false};
static std::atomic<int> g_state{0};   // 0 loading, 1 ready

// ---- HTTP/1.1 ------------------------------------------------------------------------------------------------------

struct Request {
    std::string method, target, path, query, version, body;
    std::vector<std::pair<std::string, std::string>> headers;   // names in lower case
    bool keep_alive = true;
    std::string header(const std::string& name) const {
        for (auto& h : headers) if (h.first == name) return h.second;
        return "";
    }
};

static const char* reason(int s) {
    switch (s) {
        case 100: return "Continue";
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "Status";
    }
}

static const char* kCors = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

struct Conn {
    int fd = -1;
    std::string buf;   // bytes read past the last request
    static constexpr size_t kMaxBody = 512ull << 20;

    bool send_all(const char* p, size_t n) {
        while (n > 0) {
            const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
            if (w < 0) { if (errno == EINTR) continue; return false; }
            p += w;
            n -= (size_t) w;
        }
        return true;
    }
    bool send(const std::string& s) { return send_all(s.data(), s.size()); }
    // the peer has closed its end (a request's wait is cancelled then)
    bool peer_closed() {
        pollfd p{fd, POLLIN | POLLRDHUP, 0};
        if (::poll(&p, 1, 0) <= 0) return false;
        if (p.revents & (POLLHUP | POLLERR | POLLRDHUP)) return true;
        if (p.revents & POLLIN) {
            char c;
            const ssize_t n = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
            return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
        }
        return false;
    }
    bool fill() {
        char tmp[65536];
        for (;;) {
            const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            buf.append(tmp, (size_t) n);
            return true;
        }
    }
    // 1: a request; 0: the connection ended before one; -1: malformed (status and err set)
    int read_request(Request& r, int& status, std::string& err) {
        size_t he;
        while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
            if (buf.size() > 65536) { status = 431; err = "the request's headers are too large"; return -1; }
            if (!fill()) return 0;
        }
        const std::string head = buf.substr(0, he);
        buf.erase(0, he + 4);
        size_t le = head.find("\r\n");
        const std::string line = head.substr(0, le);
        const size_t s1 = line.find(' '), s2 = line.rfind(' ');
        if (s1 == std::string::npos || s2 == s1) { status = 400; err = "a malformed request line"; return -1; }
        r.method = line.substr(0, s1);
        r.target = line.substr(s1 + 1, s2 - s1 - 1);
        r.version = line.substr(s2 + 1);
        const size_t q = r.target.find('?');
        r.path = r.target.substr(0, q);
        r.query = q == std::string::npos ? "" : r.target.substr(q + 1);
        r.headers.clear();
        while (le != std::string::npos) {
            const size_t st = le + 2;
            le = head.find("\r\n", st);
            const std::string h = head.substr(st, le == std::string::npos ? std::string::npos : le - st);
            const size_t c = h.find(':');
            if (c == std::string::npos) continue;
            std::string k = h.substr(0, c);
            for (auto& ch : k) ch = (char) std::tolower((unsigned char) ch);
            r.headers.push_back({k, chat::trim(h.substr(c + 1))});
        }
        std::string con = r.header("connection");
        for (auto& ch : con) ch = (char) std::tolower((unsigned char) ch);
        r.keep_alive = r.version == "HTTP/1.1" ? con.find("close") == std::string::npos : con.find("keep-alive") != std::string::npos;
        std::string te = r.header("transfer-encoding");
        for (auto& ch : te) ch = (char) std::tolower((unsigned char) ch);
        const std::string cl = r.header("content-length");
        std::string expect = r.header("expect");
        for (auto& ch : expect) ch = (char) std::tolower((unsigned char) ch);
        r.body.clear();
        if (te.find("chunked") != std::string::npos) {
            if (expect == "100-continue" && !send("HTTP/1.1 100 Continue\r\n\r\n")) return 0;
            for (;;) {
                size_t e2;
                while ((e2 = buf.find("\r\n")) == std::string::npos) if (!fill()) return 0;
                const size_t n = std::strtoull(buf.substr(0, e2).c_str(), nullptr, 16);
                buf.erase(0, e2 + 2);
                if (r.body.size() + n > kMaxBody) { status = 413; err = "the request body is too large"; return -1; }
                while (buf.size() < n + 2) if (!fill()) return 0;
                r.body.append(buf, 0, n);
                buf.erase(0, n + 2);
                if (n == 0) break;
            }
        } else if (!cl.empty()) {
            const size_t n = std::strtoull(cl.c_str(), nullptr, 10);
            if (n > kMaxBody) { status = 413; err = "the request body is too large"; return -1; }
            if (buf.size() < n && expect == "100-continue" && !send("HTTP/1.1 100 Continue\r\n\r\n")) return 0;
            while (buf.size() < n) if (!fill()) return 0;
            r.body = buf.substr(0, n);
            buf.erase(0, n);
        } else if (r.method == "POST") {
            status = 411;
            err = "a POST needs a Content-Length";
            return -1;
        }
        return 1;
    }
    bool respond(int status, const std::string& ctype, const std::string& body, bool keep) {
        std::string h = "HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\nServer: autumn-engine\r\n";
        if (!ctype.empty()) h += "Content-Type: " + ctype + "\r\n";
        h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
        h += kCors;
        h += keep ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n";
        return send(h + body);
    }
    bool json(int status, const Value& v, bool keep) { return respond(status, "application/json; charset=utf-8", js::dump(v), keep); }
    bool sse_begin(bool keep) {
        std::string h = "HTTP/1.1 200 OK\r\nServer: autumn-engine\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n"
                        "X-Accel-Buffering: no\r\nTransfer-Encoding: chunked\r\n";
        h += kCors;
        h += keep ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n";
        return send(h);
    }
    // one chunk of the chunked body
    bool chunk(const std::string& payload) {
        char hx[32];
        std::snprintf(hx, sizeof hx, "%zx\r\n", payload.size());
        return send(std::string(hx) + payload + "\r\n");
    }
    bool sse(const Value& v) { return chunk("data: " + js::dump(v) + "\n\n"); }
    bool sse_end() { return chunk("data: [DONE]\n\n") && send("0\r\n\r\n"); }
};

static Value error_body(int status, const std::string& msg) {
    Value e = Value::object();
    e.set("message", msg);
    e.set("type", status == 401 ? "authentication_error" : status == 503 ? "unavailable_error" : status >= 500 ? "server_error" : "invalid_request_error");
    e.set("param", Value());
    e.set("code", status);
    Value o = Value::object();
    o.set("error", e);
    return o;
}

// ---- a request on the engine ---------------------------------------------------------------------------------------

struct Stats {
    int cache_n = 0, prompt_n = 0, n_gen = 0;
    double t_recv = 0, t_start = 0, t_prompt = 0, t_first = 0, t_last = 0;
    double restore_ms = 0, prefill_ms = 0, snapshot_ms = 0, catchup_ms = 0;
    std::string path;
    long long rounds = 0, drafted = 0, accepted = 0, ngram_rounds = 0;
    double recent_tps = 0;
    double cpu_prefill_ms = 0, cpu_share = 0;   // the CPU's experts: its time in the prefill, its share of the decode's picks
    long long cpu_items = 0;
    int swaps = 0;                              // experts moved from the CPU to the cards during the answer
    int passes = 1;                             // the Loop adapter's passes this answer ran
    int slot = 0;                               // the chat's slot
    int pictures = 0, picture_tokens = 0;       // pictures read for this prompt (not from the cache), their tokens
    double picture_ms = 0;                      // reading them: decoding, resizing, the tower
};

// how far a request's prompt is read, for the client that asks for it (return_progress)
struct Progress {
    int at = 0;                  // the tokens that are in the sequence (those from the cache too)
    double ms = 0;               // the time its text has taken so far
    int image = 0, images = 0;   // the picture being read (from 1; 0: text) of how many
    double image_part = 0;       // how much of that picture is done, 0 to 1
};

// a picture of a request: its file and where its tokens go in the prompt.  Two frames of a video are one, too
struct Pic {
    std::vector<uint8_t> bytes, next;   // next: the pair's second frame
    int p0 = 0, n = 0, nx = 0, ny = 0;
    uint64_t key = 0;
    std::future<ae::vis::Raw> raw, raw_next;   // the files being read, ahead of their turn
    std::vector<float> emb;   // its tokens' input rows, once read
};

// a picture file's size from its header (PNG IHDR, JPEG SOF); false if neither
inline bool pic_size(const uint8_t* p, size_t n, int& w, int& h) {
    auto be16 = [&](size_t i) { return (int) p[i] << 8 | p[i + 1]; };
    auto be32 = [&](size_t i) { return (int) ((uint32_t) p[i] << 24 | (uint32_t) p[i + 1] << 16 | (uint32_t) p[i + 2] << 8 | p[i + 3]); };
    if (n >= 24 && std::memcmp(p, "\x89PNG\r\n\x1a\n", 8) == 0) { w = be32(16); h = be32(20); return w > 0 && h > 0; }
    if (n < 4 || p[0] != 0xFF || p[1] != 0xD8) return false;
    size_t i = 2;
    while (i + 4 <= n) {
        if (p[i] != 0xFF) return false;
        const int mk = p[i + 1];
        if (mk == 0xFF) { ++i; continue; }
        if (mk == 0x01 || (mk >= 0xD0 && mk <= 0xD9)) { i += 2; continue; }
        const int len = be16(i + 2);
        if (((mk >= 0xC0 && mk <= 0xC3) || (mk >= 0xC5 && mk <= 0xC7) || (mk >= 0xC9 && mk <= 0xCB) || (mk >= 0xCD && mk <= 0xCF)) && i + 9 <= n) {
            h = be16(i + 5);
            w = be16(i + 7);
            return w > 0 && h > 0;
        }
        i += 2 + (size_t) len;
    }
    return false;
}
inline uint64_t pic_hash(const std::vector<uint8_t>& b) {
    uint64_t h = 1469598103934665603ULL ^ b.size();
    size_t i = 0;
    for (; i + 8 <= b.size(); i += 8) { uint64_t w; std::memcpy(&w, b.data() + i, 8); h = (h ^ w) * 1099511628211ULL; h ^= h >> 29; }
    for (; i < b.size(); ++i) h = (h ^ b[i]) * 1099511628211ULL;
    return h | 1;
}

struct Job {
    bool chat = true;
    std::string id, model;
    long long created = 0;
    std::vector<int> prompt;
    std::vector<Pic> pics;    // the prompt's pictures, in order
    size_t static_tokens = 0;
    // where the state is kept for later prompts while this one is read, in order: the end of the static part (when that is
    // at least `least` tokens on), and the places a request asks for
    struct Stop { int pos, least; };
    std::vector<Stop> stops;
    bool cache_prompt = true;
    int max_tokens = -1;
    eng::Sampler smp;
    chat::OutParser parser;   // the engine thread's, until done
    Value tools;
    int logprobs = -1;        // -1: none; else how many alternatives
    int lmode = 0;            // with a Loop adapter: 1 runs its passes, 0 the model alone
    int id_slot = -1;         // the slot the request asks for (-1: any)
    int budget = 0;           // the thinking budget (0: none)
    bool stream = false, include_usage = false, timings_per_token = true, return_tokens = false, return_progress = false;

    std::mutex mu;
    std::condition_variable cv;
    // released and not yet sent (under mu)
    chat::Delta pend;
    std::vector<int> pend_tok;
    Value pend_lp = Value::array();
    Progress prog;
    bool prog_new = false;
    bool started = false, done = false;
    int err_status = 0;
    std::string err_msg, finish;
    Stats s;
    // the whole answer, once done
    std::string reasoning, content;
    std::vector<chat::ToolCall> calls;
    std::vector<int> tokens;
    Value logprob_list = Value::array();
    std::atomic<bool> cancel{false};
};

// the recurrent state of a chat on every card (DeltaNet states and conv rings, the indexer's open block, the PLE ring),
// copied to pinned host memory at given positions; with the KV cache (position-indexed) that is the whole sequence
// state.  All on the engine's current sequence but where a sequence is named.  An engine that finds what it keeps by the
// position can go on up to K::BACK tokens in front of a snapshot's end (K::BACK_LIVE in front of a sequence's own).
template <class K>
struct Snapshots {
    using Engine = typename K::Engine;
    Engine& e;
    int pos() const { return e.pos_of(e.cur); }
    typename K::State state;
    std::vector<size_t> bytes;                  // per card
    struct Snap {
        int pos = -1, good = -1;   // good: its sequence still has the tokens before that position
        uint64_t owners = 0;   // the sequences that begin with the pos tokens it was taken after (0: free)
        bool has_logits = false;
        std::vector<float> logits;
        std::vector<uint8_t*> host;
        long long used = 0;
    };
    std::vector<Snap> snaps;
    long long tick = 0;

    explicit Snapshots(Engine& en) : e(en) {}
    void init(int n) {
        state.init(e);
        for (int c = 0; c < e.C; ++c) bytes.push_back(state.bytes(c));
        snaps.resize(n);
        for (int i = 0; i < std::min(n, 4); ++i) alloc(snaps[i]);   // the rest when they are first used
    }
    void alloc(Snap& s) {
        if (!s.host.empty()) return;
        s.host.assign(e.C, nullptr);
        for (int c = 0; c < e.C; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaHostAlloc(&s.host[c], std::max<size_t>(bytes[c], 1), cudaHostAllocDefault));
        }
    }
    size_t total() const { size_t t = 0; for (auto b : bytes) t += b; return t; }
    static uint64_t bit(int seq) { return (uint64_t) 1 << seq; }
    void disown(Snap& s, int seq) { s.owners &= ~bit(seq); if (!s.owners) { s.pos = s.good = -1; s.has_logits = false; } }
    // the current sequence lost its tokens from position p on
    void drop_above(int p) {
        for (auto& s : snaps)
            if ((s.owners & bit(e.cur)) && s.good > p) {
                if (s.owners == bit(e.cur) && s.pos - p <= K::BACK) s.good = p;
                else disown(s, e.cur);
            }
    }
    bool has(int p) const { for (auto& s : snaps) if ((s.owners & bit(e.cur)) && s.pos == p && s.good == p) return true; return false; }
    // the latest usable snapshot of sequence seq for a prompt of n tokens that matches it for k, and the position to go
    // on from: before the prompt's end, or at it with the logits
    Snap* best(int seq, int k, int n, int& at) {
        Snap* b = nullptr;
        for (auto& s : snaps) {
            if (!(s.owners & bit(seq))) continue;
            const int most = std::min(k, e.pos_of(seq));   // the tokens its KV still has and the prompt begins with
            const int p = s.pos == n && s.good == n && most >= n && s.has_logits ? n : std::min({s.good, most, n - 1});
            if (p <= 0 || s.pos - p > K::BACK) continue;
            if (!b || p > at) { b = &s; at = p; }
        }
        return b;
    }
    // (neither waits for the layer-split's put-back: the state is not in the experts' memory)
    void save(bool with_logits) {
        if (snaps.empty()) return;
        Snap* s = nullptr;
        for (auto& x : snaps) if ((x.owners & bit(e.cur)) && x.pos == pos() && x.good == x.pos) s = &x;
        if (!s) for (auto& x : snaps) if (!x.owners) { s = &x; break; }
        if (!s) { s = &snaps[0]; for (auto& x : snaps) if (x.used < s->used) s = &x; }
        alloc(*s);
        for (int c = 0; c < e.C; ++c) {
            CK(cudaSetDevice(c));
            state.copy(e, c, e.cur, pos(), s->host[c], true);
        }
        for (int c = 0; c < e.C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(e.cards[c].s)); }
        if (s->pos != pos() || s->good != s->pos || !(s->owners & bit(e.cur))) s->owners = bit(e.cur);
        s->pos = s->good = pos();
        s->has_logits = with_logits;
        if (with_logits) s->logits.assign(e.logits_h, e.logits_h + e.h.vocab);
        s->used = ++tick;
    }
    // into the current sequence, whose KV and history hold at least the first `at` positions
    void restore(Snap& s, int at) {
        for (int c = 0; c < e.C; ++c) {
            CK(cudaSetDevice(c));
            state.copy(e, c, e.cur, s.pos, s.host[c], false);
        }
        for (int c = 0; c < e.C; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(e.cards[c].s)); }
        e.back_to(at);
        if (at == s.good) s.owners |= bit(e.cur);
        s.used = ++tick;
    }
};

// how the model's makers would have it sampled
struct Defaults { float temp, top_p; int top_k; };

struct Metrics {
    std::atomic<long long> requests{0}, errors{0}, prompt_tokens{0}, cached_tokens{0}, gen_tokens{0}, drafted{0}, accepted{0};
    std::atomic<long long> prompt_us{0}, gen_us{0};
    std::atomic<int> busy{0};
};

template <class K>
struct Server {
    using Model = ae::Model;
    using Snaps = Snapshots<K>;
    using Gen = typename K::Generator;
    static constexpr int MOST = K::ROWS;   // rows of a verify batch
    const Model& m;
    typename K::Engine* e = nullptr;
    typename K::Drafter* mtp = nullptr;
    typename K::Prompt* lp = nullptr;      // the fast way to read long prompts
    typename K::Tower* vision = nullptr;   // the picture reader, with --mmproj
    bool allow_files = false;       // --allow-files: image URLs may name a local file
    std::string vision_desc;
    const ae::Tokenizer& tok;
    chat::Fmt fmt;
    std::unique_ptr<chat::Custom> custom;   // --chat-template, --chat-template-file: in place of fmt's own
    bool own_template = false;              // ... given by the user, not the model's own
    bool effort_given = false;              // --effort was
    std::string model_name, mtp_desc = "off", api_key, effort = "high", host = "127.0.0.1";
    int port = 8080, draft = 3, ngram = 3, max_queue = 64, n_snap = 4;
    // the Loop adapter's passes (loop_T, 0 without one): thinking turns run them, others the model alone (as Strata's
    // loop_direct_t1), a request's "loop_passes" decides otherwise; d_budget: the default thinking budget (0: none)
    int loop_T = 0, d_budget = 0;
    std::string loop_desc = "off";
    std::vector<std::pair<std::string, float>> loras;   // the LoRA adapters loaded (file, scale)
    std::vector<int> wrap_toks;   // what closes the thinking when the budget is spent
    // the experts that the text picks move from RAM to the cards: during the answers (rb_every above 0), and between
    // requests while none waits
    int rb_every = 1;
    bool rb_idle = true;
    float draft_min_p = 0.3f;
    int draft_s = 2;               // the same when sampling (eng::Generator)
    float draft_min_p_s = 0.1f;
    // sampling defaults (negative: what the model's makers recommend for the mode)
    float d_temp = -1, d_top_p = -1, d_min_p = 0;
    int d_top_k = -1;
    eng::Sampler::Seed d_seed;     // --seed, for the requests that name none (not given: a random one for each answer)
    int eos = -1, im_end = -1, eot = -1;
    std::vector<std::string> pieces;   // every token's bytes (a required tool call's name is spelled from them)
    std::unique_ptr<Snaps> snaps;
    int parallel = 1;              // --parallel: the chats answered at the same time
    std::deque<std::shared_ptr<Job>> q;
    mutable std::mutex qm;
    std::condition_variable qcv;
    Metrics met;
    long long seq = 0;
    double t_ready = 0;

    Server(const Model& model, const ae::Tokenizer& t) : m(model), tok(t), fmt(chat::detect(model.s("tokenizer.chat_template"))) {
        eos = tok.eos;
        im_end = tok.id_of(K::TURN_END);
        pieces.resize(tok.n_vocab());
        for (int i = 0; i < tok.n_vocab(); ++i) pieces[i] = tok.piece(i);
        eot = tok.id_of("<|endoftext|>");
    }

    // ---- the engine thread -----------------------------------------------------------------------------------------

    void fail(Job& j, int status, const std::string& msg) {
        std::lock_guard<std::mutex> lk(j.mu);
        j.err_status = status;
        j.err_msg = msg;
        j.done = true;
        j.cv.notify_all();
        ++met.errors;
    }

    // ---- the progress of a prompt ----------------------------------------------------------------------------------
    // What the engine thread is reading, so that a thread of its own can look how far the cards are with it and tell
    // the request's stream, while the engine thread waits for them.
    struct Reading {
        std::shared_ptr<Job> job;   // none: nothing is being read
        int a = 0, b = 0;           // the tokens under way
        double t0 = 0, ms0 = 0;     // since when, and the time the text before them took
        int image = 0, images = 0;
    };
    Reading rd;
    std::mutex rd_m;
    std::condition_variable rd_cv;
    static void tell(Job& j, const Progress& p) {
        if (!j.return_progress || !j.stream) return;
        {
            std::lock_guard<std::mutex> lk(j.mu);
            j.prog = p;
            j.prog_new = true;
        }
        j.cv.notify_all();
    }
    void reading(const std::shared_ptr<Job>& j, int a, int b, int image, int images) {
        if (!j->return_progress || !j->stream) return;
        e->prefill_done.store(0, std::memory_order_relaxed);
        e->meter.clear();
        if (vision) vision->meter.clear();
        {
            std::lock_guard<std::mutex> lk(rd_m);
            rd = Reading{j, a, b, now_ms(), j->s.prefill_ms, image, images};
        }
        rd_cv.notify_all();
        tell(*j, Progress{a, j->s.prefill_ms, image, images, 0});
    }
    void read_done(const std::shared_ptr<Job>& j, int at, int image, int images) {
        {
            std::lock_guard<std::mutex> lk(rd_m);
            if (!rd.job) return;
            rd.job.reset();
        }
        tell(*j, Progress{at, j->s.prefill_ms, image, images, 1});
    }
    void progress_loop() {
        std::unique_lock<std::mutex> lk(rd_m);
        while (!g_stop) {
            if (!rd.job) { rd_cv.wait_for(lk, std::chrono::milliseconds(500)); continue; }
            rd_cv.wait_for(lk, std::chrono::milliseconds(70));   // a new piece begins its own wait
            if (!rd.job || now_ms() - rd.t0 < 60) continue;
            Progress p{rd.a, rd.ms0, rd.image, rd.images, 0};
            if (rd.image) p.image_part = vision ? vision->meter.part() : 0;
            else {
                const int n = rd.b - rd.a;
                p.at += std::min(n, std::max(e->prefill_done.load(std::memory_order_relaxed), (int) (n * e->meter.part())));
                p.ms += now_ms() - rd.t0;
            }
            tell(*rd.job, p);
        }
    }

    // the prompt's tokens a to b; how
    const char* prefill(const std::vector<int>& T, int a, int b, bool want) {
        std::vector<int> part(T.begin() + a, T.begin() + b);
        return K::read(*e, lp, part, want);
    }

    Value logprob_entry(const float* row, int tk, int top) {
        const int V = e->h.vocab;
        float mx = row[0];
        for (int i = 1; i < V; ++i) mx = std::max(mx, row[i]);
        double se = 0;
        for (int i = 0; i < V; ++i) se += std::exp((double) row[i] - mx);
        const double lse = mx + std::log(se);
        auto item = [&](int id) {
            Value o = Value::object();
            const std::string p = tok.piece(id);
            o.set("id", id);
            o.set("token", p);
            o.set("logprob", Value::fixed(row[id] - lse, 6));
            Value by = Value::array();
            for (unsigned char ch : p) by.push((int) ch);
            o.set("bytes", by);
            return o;
        };
        Value o = item(tk);
        Value tl = Value::array();
        if (top > 0) {
            std::vector<std::pair<float, int>> best;
            best.reserve(top + 1);
            for (int i = 0; i < V; ++i) {
                if ((int) best.size() < top) { best.push_back({row[i], i}); std::push_heap(best.begin(), best.end(), std::greater<>()); }
                else if (row[i] > best.front().first) { std::pop_heap(best.begin(), best.end(), std::greater<>()); best.back() = {row[i], i}; std::push_heap(best.begin(), best.end(), std::greater<>()); }
            }
            std::sort(best.begin(), best.end(), std::greater<>());
            for (auto& [v, id] : best) tl.push(item(id));
        }
        o.set("top_logprobs", tl);
        return o;
    }

    // ---- the slots: the chats answered at the same time -------------------------------------------------------------
    // Slot i's conversation is the engine's sequence i.  The engine thread (worker) gives waiting requests to idle
    // slots, reads prompts a piece at a time, and between the pieces runs rounds in which every answering slot gets its
    // next token(s) from one verify batch.  A single chat runs as it would alone: its prompt in one piece, its rounds
    // by itself.
    struct Slot {
        int id = 0;
        int phase = 0;                  // 0 idle, 1 its prompt is read, 2 it answers
        std::shared_ptr<Job> job;
        std::unique_ptr<Gen> G;
        int n = 0, start = 0, at = 0, n_max = 0;   // the prompt: its tokens, where the cache ended, how far it is read
        size_t pic = 0;                 // the next picture to read
        std::vector<float> logits;      // the prompt's logits when all of it was in the cache
        bool snap_end = false;          // the prompt's end is saved once the first token is out
        double snap_ms = 0, cu0 = 0;
        long long pk0 = 0, cp0 = 0;
        std::deque<double> recent;      // when the tokens of the last seconds came
        Value lp_cur;
        long long used = 0;
        long long served = 0;           // the last round it had a row in
    };
    std::vector<std::unique_ptr<Slot>> slots;
    long long round_no = 0;
    long long slot_tick = 0;
    // what /slots and /metrics show (under info_m)
    struct Info { bool busy = false; int n_past = 0, n_prompt = 0, n_done = 0, n_gen = 0; std::string task; };
    std::vector<Info> info;
    mutable std::mutex info_m;
    void show(const Slot& sl) {
        std::lock_guard<std::mutex> lk(info_m);
        Info& x = info[sl.id];
        x.busy = sl.phase != 0;
        x.n_past = e->pos_of(sl.id);
        x.n_prompt = sl.phase ? sl.n : 0;
        x.n_done = sl.phase ? sl.at : 0;
        x.n_gen = sl.job ? sl.job->s.n_gen : 0;
        x.task = sl.job ? sl.job->id : "";
    }
    Value slots_json() const {
        Value a = Value::array();
        std::lock_guard<std::mutex> lk(info_m);
        for (int i = 0; i < parallel; ++i) {
            const Info x = i < (int) info.size() ? info[i] : Info{};
            Value o = Value::object();
            o.set("id", i);
            o.set("n_ctx", e ? e->ctx_max : 0);
            o.set("is_processing", x.busy);
            o.set("id_task", x.task);
            o.set("n_past", x.n_past);
            o.set("n_prompt_tokens", x.n_prompt);
            o.set("n_prompt_tokens_processed", x.n_done);
            o.set("n_decoded", x.n_gen);
            a.push(o);
        }
        return a;
    }

    // how many of the prompt's first tokens sequence i has (its pictures the same ones)
    int common(const Job& j, int i) const {
        const std::vector<int>& hi = e->history_of(i);
        const auto& sp = e->spans_of(i);
        const int lim = std::min({(int) hi.size(), e->pos_of(i), (int) j.prompt.size()});
        size_t pi = 0, si = 0;   // the prompt's and the sequence's picture at or after k
        int k = 0;
        while (k < lim && hi[k] == j.prompt[k]) {
            while (pi < j.pics.size() && j.pics[pi].p0 + j.pics[pi].n <= k) ++pi;
            while (si < sp.size() && sp[si].p0 + sp[si].n <= k) ++si;
            const uint64_t mine = pi < j.pics.size() && k >= j.pics[pi].p0 ? j.pics[pi].key : 0;
            const uint64_t its = si < sp.size() && k >= sp[si].p0 ? sp[si].key : 0;
            if (mine != its) break;
            ++k;
        }
        return k;
    }
    // where a prompt would start in slot i: from its live end, a snapshot of its own, or one of another slot's chat
    // that begins the same (its KV is copied then)
    struct Start { int pos = 0, from = -1; typename Snaps::Snap* sn = nullptr; };
    Start start_in(const Job& j, int i, const std::vector<int>& k) const {
        const int n = (int) j.prompt.size();
        Start r;
        r.from = i;
        if (!j.cache_prompt) return r;
        auto whole = [&](int p) {   // a picture is read whole or taken whole from the cache
            for (const Pic& pc : j.pics) if (pc.p0 < p && pc.p0 + pc.n > p) return false;
            return true;
        };
        const bool same = !e->loop || e->mode_of(i) == j.lmode;   // a sequence is computed in one mode (the Loop's passes or not)
        const int live = std::min({e->pos_of(i), k[i], n - 1});
        if (same && live > 0 && e->pos_of(i) - live <= K::BACK_LIVE && whole(live)) r.pos = live;
        for (int s = 0; s < e->NS; ++s) {
            if (e->loop && e->mode_of(s) != j.lmode) continue;
            int at = 0;
            typename Snaps::Snap* b = snaps->best(s, k[s], n, at);
            if (!b || !whole(at)) continue;
            if (s == i ? at > r.pos : at > r.pos + (r.from == i ? 256 : 0)) { r.pos = at; r.sn = b; r.from = s; }
        }
        return r;
    }

    // the waiting requests to idle slots: a request that names its slot waits for that one, the others take the idle
    // slot with the longest beginning in common (of those, the one that loses the least)
    void admit() {
        for (;;) {
            std::shared_ptr<Job> j;
            int to = -1;
            Start st;
            std::vector<std::shared_ptr<Job>> gone;
            {
                std::lock_guard<std::mutex> lk(qm);
                for (size_t i = 0; i < q.size();) {
                    if (q[i]->cancel) { gone.push_back(q[i]); q.erase(q.begin() + i); continue; }
                    const int want = q[i]->id_slot;
                    bool idle = false;
                    for (auto& s : slots) idle |= s->phase == 0 && (want < 0 || want == s->id);
                    if (idle) { j = q[i]; q.erase(q.begin() + i); break; }
                    ++i;
                }
            }
            for (auto& g : gone) fail(*g, 499, "cancelled");
            if (!j) return;
            std::vector<int> k(e->NS, 0);
            if (j->cache_prompt) for (int i = 0; i < e->NS; ++i) k[i] = common(*j, i);
            int lost = 0;
            for (auto& s : slots) {
                if (s->phase != 0 || (j->id_slot >= 0 && j->id_slot != s->id)) continue;
                const Start c = start_in(*j, s->id, k);
                const int l = std::max(0, e->pos_of(s->id) - (c.from == s->id ? c.pos : 0));
                if (to < 0 || c.pos > st.pos || (c.pos == st.pos && (l < lost || (l == lost && s->used < slots[to]->used)))) { to = s->id; st = c; lost = l; }
            }
            take(*slots[to], j, st);
        }
    }

    // a request into an idle slot: checked, and its sequence brought to where the prompt continues
    void take(Slot& sl, const std::shared_ptr<Job>& jp, const Start& st) {
        Job& j = *jp;
        Stats& s = j.s;
        const int n = (int) j.prompt.size(), ctx = e->ctx_max, rows = std::max(1, e->MV);
        if (n == 0) return fail(j, 400, "the prompt is empty");
        for (int t : j.prompt) if (t < 0 || t >= e->h.vocab) return fail(j, 400, "a token id is out of range");
        if (n + rows + 1 >= ctx)
            return fail(j, 400, "the prompt is " + std::to_string(n) + " tokens; the context holds " + std::to_string(ctx) + " (the server's -c)");
        {
            std::lock_guard<std::mutex> lk(j.mu);
            j.started = true;
            s.t_start = now_ms();
            s.slot = sl.id;
        }
        ++met.busy;
        j.parser.start();
        const int room = ctx - n - rows - 1;
        sl.job = jp;
        sl.phase = 1;
        sl.used = ++slot_tick;
        sl.n = n;
        sl.n_max = j.max_tokens < 0 ? room : std::min(j.max_tokens, room);
        sl.start = sl.at = st.pos;
        sl.logits.clear();
        if (st.pos == n && st.sn) sl.logits = st.sn->logits;
        sl.pic = 0;
        sl.snap_ms = 0;
        sl.recent.clear();
        sl.snap_end = false;
        const double t0 = now_ms();
        e->select(sl.id);
        if (st.from != sl.id && st.sn) {   // another chat's beginning
            snaps->drop_above(0);
            e->copy_prefix(st.from, st.pos);
        }
        if (st.sn) snaps->restore(*st.sn, st.pos);
        else if (st.pos == 0) e->reset();
        else if (st.pos < e->pos_of(sl.id)) e->back_to(st.pos);
        if (e->loop) e->lmode = j.lmode;
        snaps->drop_above(st.pos);
        e->trim_spans(st.pos);
        s.passes = e->loop && e->lmode ? loop_T : 1;
        s.restore_ms = now_ms() - t0;
        s.cache_n = st.pos;
        s.prompt_n = n - st.pos;
        while (sl.pic < j.pics.size() && j.pics[sl.pic].p0 < st.pos) ++sl.pic;   // those are in the cache
        tell(j, Progress{st.pos, 0, sl.pic < j.pics.size() ? (int) sl.pic + 1 : 0, (int) j.pics.size(), 0});
        show(sl);
    }

    // the next pictures' files read to pixels on threads of their own, while the reader works on the one in front
    void look_ahead(Job& j, size_t from) {
        int files = 0;
        for (size_t i = from; vision && i < j.pics.size() && files < 12; ++i) {
            Pic& pc = j.pics[i];
            const auto start = [this](const std::vector<uint8_t>& f) { return std::async(std::launch::async, [t = vision, &f] { return t->read(f.data(), f.size()); }); };
            if (!pc.raw.valid()) pc.raw = start(pc.bytes);
            if (!pc.next.empty() && !pc.raw_next.valid()) pc.raw_next = start(pc.next);
            files += pc.next.empty() ? 1 : 2;
        }
    }

    // the next piece of a slot's prompt: a picture through the reader, or tokens (all that are left; when other chats
    // are answering, few enough that they do not wait long); after the last one the first token
    void piece(Slot& sl, bool others) {
        Job& j = *sl.job;
        Stats& s = j.s;
        e->select(sl.id);
        if (j.cancel || g_stop) { j.finish = "cancelled"; return finish(sl); }
        const double t0 = now_ms();
        if (sl.pic < j.pics.size()) {   // its tokens' rows to the engine
            Pic& pc = j.pics[sl.pic];
            int nx = 0, ny = 0;
            std::string err;
            reading(sl.job, sl.at, sl.at, (int) sl.pic + 1, (int) j.pics.size());
            look_ahead(j, sl.pic);
            ae::vis::Raw a, b;
            if (pc.raw.valid()) a = pc.raw.get();
            if (pc.raw_next.valid()) b = pc.raw_next.get();
            if (!vision || !K::see(*e, *vision, a, pc.next.empty() ? nullptr : &b, nx, ny, err)) return drop(sl, 400, "picture " + std::to_string(sl.pic + 1) + ": " + (vision ? err : "no picture reader"));
            if (nx != pc.nx || ny != pc.ny) return drop(sl, 500, "picture reader: unexpected token grid");
            pc.emb.assign(vision->out_h, vision->out_h + (size_t) pc.n * e->h.E);
            e->spans_of(sl.id).push_back({pc.p0, pc.n, nx, ny, pc.key, pc.emb.data()});
            ++sl.pic;
            read_done(sl.job, sl.at, (int) sl.pic, (int) j.pics.size());
            std::lock_guard<std::mutex> lk(j.mu);
            ++s.pictures;
            s.picture_tokens += pc.n;
            s.picture_ms += now_ms() - t0;
            return;
        }
        if (sl.at == sl.n) {   // the whole prompt was in the cache, its logits with the snapshot
            std::memcpy(e->logits_h, sl.logits.data(), (size_t) e->h.vocab * 4);
            s.path = "cache";
        } else {
            const double cb0 = e->cpu_b_ms;
            const long long ci0 = e->cpu_b_experts;
            const int a = sl.at;
            int b = sl.n, stop = -1;
            if (j.cache_prompt)
                for (const Job::Stop& p : j.stops)
                    if (p.pos > a && p.pos < sl.n && p.pos >= sl.start + p.least && !snaps->has(p.pos)) { b = stop = p.pos; break; }
            if (others) {
                const bool big = K::fast(*e, lp, b - a);
                const int most = big ? K::piece(*lp, a) : 256;
                if (b - a > most + (big ? lp->min_tokens : 0)) b = a + most;
            }
            reading(sl.job, a, b, 0, (int) j.pics.size());
            const char* how = prefill(j.prompt, a, b, b == sl.n);
            sl.at = b;
            const double ms = now_ms() - t0;
            {
                std::lock_guard<std::mutex> lk(j.mu);
                s.prefill_ms += ms;
                s.cpu_prefill_ms += e->cpu_b_ms - cb0;
                s.cpu_items += e->cpu_b_experts - ci0;
                if (s.path.find(how) == std::string::npos) s.path += (s.path.empty() ? "" : "+") + std::string(how);
            }
            read_done(sl.job, b, 0, (int) j.pics.size());
            if (b == stop) snapshot(sl, false);
            sl.snap_end = true;
        }
        show(sl);
        if (sl.at == sl.n) first_token(sl);
    }
    void snapshot(Slot& sl, bool logits) {
        const double a = now_ms();
        snaps->save(logits);
        sl.snap_ms += now_ms() - a;
    }

    void first_token(Slot& sl) {
        Job& j = *sl.job;
        Stats& s = j.s;
        s.snapshot_ms = sl.snap_ms;
        s.t_prompt = now_ms();
        met.prompt_tokens += s.prompt_n;
        met.cached_tokens += s.cache_n;
        met.prompt_us += (long long) (s.prefill_ms * 1000);
        sl.pk0 = e->picks;
        sl.cp0 = e->cpu_picks;
        sl.G = std::make_unique<Gen>(*e, mtp, j.smp);
        Gen& G = *sl.G;
        G.slot = sl.id;
        G.draft = draft;
        G.min_p = draft_min_p;
        G.draft_s = draft_s;
        G.min_p_s = draft_min_p_s;
        G.ngram = ngram;
        if (j.logprobs >= 0) G.on_logits = [this, &sl, &j](const float* row, int tk) { sl.lp_cur = logprob_entry(row, tk, j.logprobs); };
        sl.cu0 = mtp ? mtp->ms_catchup : 0;
        sl.phase = 2;
        G.begin(sl.n_max, [this, &sl](int tk) { return token(sl, tk); });
        if (sl.snap_end) {   // before the state moves on
            snapshot(sl, true);
            std::lock_guard<std::mutex> lk(j.mu);
            s.snapshot_ms = sl.snap_ms;
        }
        if (!G.go) return finish(sl);
        G.warm();
        std::lock_guard<std::mutex> lk(j.mu);
        s.catchup_ms = mtp ? mtp->ms_catchup - sl.cu0 : 0;
    }

    // a token of a slot's answer: through the parser, to the request's stream; false: the answer ends with it
    bool token(Slot& sl, int tk) {
        Job& j = *sl.job;
        Stats& s = j.s;
        const auto& gs = sl.G->st;
        const double t = now_ms();
        const bool stop_tok = tk == eos || tk == im_end || tk == eot;
        if (!stop_tok) j.parser.feed(tok.piece(tk));
        chat::Delta d = j.parser.take();
        // the speed of the last two seconds: the tokens after the first moment of them (a round brings several at once)
        sl.recent.push_back(t);
        while (sl.recent.size() > 2 && t - sl.recent.front() > 2000) sl.recent.pop_front();
        const double t_old = sl.recent.front();
        int came = 0;
        for (size_t i = sl.recent.size(); i-- > 0 && sl.recent[i] > t_old + 1;) ++came;
        {
            std::lock_guard<std::mutex> lk(j.mu);
            if (s.n_gen == 0) s.t_first = t;
            ++s.n_gen;
            s.t_last = t;
            s.recent_tps = came ? came * 1000.0 / (t - t_old) : 0;
            s.rounds = gs.rounds; s.drafted = gs.drafted; s.accepted = gs.accepted; s.ngram_rounds = gs.ngram_rounds;
            j.pend.append(std::move(d));
            j.pend_tok.push_back(tk);
            j.tokens.push_back(tk);
            if (j.logprobs >= 0 && !stop_tok) { j.pend_lp.push(sl.lp_cur); j.logprob_list.push(sl.lp_cur); }
            if (stop_tok || j.parser.stopped) j.finish = "stop";
            else if (j.cancel || g_stop) j.finish = "cancelled";
        }
        j.cv.notify_all();
        return j.finish.empty();
    }

    // the slot free again, its conversation kept for the next request
    void release(Slot& sl) {
        e->select(sl.id);
        for (auto& sp : e->spans_of(sl.id)) sp.emb = nullptr;   // the rows were only needed for the prompt (and MTP's catch-up)
        sl.phase = 0;
        sl.G.reset();
        sl.job.reset();
        --met.busy;
        show(sl);
    }
    long long tab_reads = 0;
    double tab_ms = 0;
    void drop(Slot& sl, int status, const std::string& msg) {
        const std::shared_ptr<Job> j = sl.job;
        e->trim_spans(e->pos_of(sl.id));
        release(sl);
        fail(*j, status, msg);
    }
    void finish(Slot& sl) {
        const std::shared_ptr<Job> jp = sl.job;
        Job& j = *jp;
        Stats& s = j.s;
        e->select(sl.id);
        if (sl.phase == 1) e->trim_spans(e->pos_of(sl.id));   // ended while its prompt was read
        // cut off by its limit or stopped, not ended by the model: a call being written stays as far as it came
        j.parser.finish(j.finish == "cancelled" || (j.finish.empty() && s.n_gen >= sl.n_max));
        chat::Delta d = j.parser.take();
        {
            std::lock_guard<std::mutex> lk(j.mu);
            j.pend.append(std::move(d));
            if (j.finish.empty()) j.finish = s.n_gen >= sl.n_max ? "length" : "stop";
            if (!j.parser.calls.empty() && j.finish == "stop") j.finish = "tool_calls";
            j.reasoning = j.parser.full_reasoning;
            j.content = j.parser.full_content;
            j.calls = j.parser.calls;
            if (sl.G) {
                const auto& gs = sl.G->st;
                s.rounds = gs.rounds; s.drafted = gs.drafted; s.accepted = gs.accepted; s.ngram_rounds = gs.ngram_rounds;
                s.cpu_share = e->picks > sl.pk0 ? (double) (e->cpu_picks - sl.cp0) / (double) (e->picks - sl.pk0) : 0;
            }
            if (s.n_gen == 0) s.t_first = s.t_last = now_ms();
            j.done = true;
        }
        j.cv.notify_all();
        ++met.requests;
        met.gen_tokens += s.n_gen;
        met.drafted += s.drafted;
        met.accepted += s.accepted;
        met.gen_us += (long long) ((s.t_last - s.t_first) * 1000);
        const double dec = s.n_gen > 1 && s.t_last > s.t_first ? (s.n_gen - 1) * 1000.0 / (s.t_last - s.t_first) : 0;
        const std::string who = parallel > 1 ? " slot " + std::to_string(sl.id) + "," : "";
        char cpu[2][64] = {"", ""};   // (a model without experts has nothing on the CPU)
        if (e->picks > 0) {
            std::snprintf(cpu[0], sizeof cpu[0], "; CPU experts %lld items, %.0f ms", s.cpu_items, s.cpu_prefill_ms);
            std::snprintf(cpu[1], sizeof cpu[1], " (CPU %.1f%% of the picks)", 100 * s.cpu_share);
        }
        std::fprintf(stderr, "[%s]%s prompt %d tokens (%d cached, %d new in %.0f ms%s%s%s), %d generated at %.1f tok/s%s, TTFT %.0f ms",
                     j.id.c_str(), who.c_str(), sl.n, s.cache_n, s.prompt_n, s.prefill_ms, s.path.empty() ? "" : ", ", s.path.c_str(), cpu[0],
                     s.n_gen, dec, cpu[1], s.t_first - s.t_recv);
        if (s.pictures) std::fprintf(stderr, ", %d picture%s read (%d tokens) in %.0f ms", s.pictures, s.pictures > 1 ? "s" : "", s.picture_tokens, s.picture_ms);
        if (s.drafted) std::fprintf(stderr, ", drafts %lld/%lld kept (%.0f%%)", s.accepted, s.drafted, 100.0 * s.accepted / s.drafted);
        if (s.swaps) std::fprintf(stderr, ", %d experts moved to the cards", s.swaps);
        if (const ae::RowFile* f = K::table(*e)) {   // since the last answer that ended
            std::fprintf(stderr, ", n-gram table: %lld rows read from the SSD, %.0f ms waited while writing", f->reads - tab_reads, e->table_ms - tab_ms);
            tab_reads = f->reads;
            tab_ms = e->table_ms;
        }
        if (e->loop) std::fprintf(stderr, ", %d pass%s", s.passes, s.passes > 1 ? "es" : "");
        if (j.smp.wrapped) std::fprintf(stderr, ", thinking budget of %d reached", j.budget);
        std::fprintf(stderr, ", %s\n", j.finish.c_str());
        release(sl);
    }

    // What a verify batch of n rows takes against one of another size: the shape measured before (K::shape), corrected by
    // the rounds since.  How long all of them take follows the text (the share of the experts the CPU computes), so a
    // time is compared with the going rate (vt_rate) and only what is left is put down to its size; a single slow round
    // (the first of a graph) moves neither far, and a size that is not used returns to the measured shape.
    double vt_rate = 1, vt_fix[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    double batch_ms(int n) const {
        return K::shape(std::min(n, 8)) * vt_fix[n];
    }
    void batch_took(int n, double ms) {
        const double r = std::min(2.0, std::max(0.5, ms / (vt_rate * batch_ms(n))));
        vt_rate *= std::pow(r, 0.1);
        for (int i = 1; i <= MOST; ++i) vt_fix[i] = i == n ? std::min(1.6, std::max(0.6, vt_fix[i] * std::pow(r, 0.02))) : vt_fix[i] + 0.002 * (1 - vt_fix[i]);
    }

    // One round of the answers in A (all in one Loop mode, at most MV of them) in one verify batch: a row each for the
    // last tokens, then as many of the likeliest drafts as bring the most tokens a second.
    void round_of(std::vector<Slot*>& A) {
        const int L = (int) A.size(), MV = e->MV;
        std::vector<int> take_n(L, 0), best_n(L, 0);
        std::vector<float> cum(L, 1.f);
        double expect = L, best = L / batch_ms(L);
        int n = L;
        for (int m = L + 1; m <= MV; ++m) {   // the drafts in the order of their chance to be kept; the best size of all
            int bi = -1;
            float bp = 0;
            for (int i = 0; i < L; ++i) {
                const auto& p = A[i]->G->dr_p;
                if (take_n[i] < (int) p.size() && cum[i] * p[take_n[i]] > bp) { bi = i; bp = cum[i] * p[take_n[i]]; }
            }
            if (bi < 0) break;
            cum[bi] = bp;
            ++take_n[bi];
            expect += bp;
            if (expect / batch_ms(m) > best) { best = expect / batch_ms(m); best_n = take_n; n = m; }
        }
        take_n = best_n;
        std::vector<typename K::Engine::Run> runs(L);
        for (int i = 0; i < L; ++i) {
            A[i]->G->trim(take_n[i]);
            const std::vector<int>& t = A[i]->G->rows();
            runs[i].seq = A[i]->id; runs[i].toks = t.data(); runs[i].n = (int) t.size();
        }
        const int grows = e->n_grows;
        const double t0 = now_ms();
        e->verify(runs);
        const double ms = now_ms() - t0;
        if (e->n_grows == grows) batch_took(n, ms);
        std::vector<int> keep(L);
        for (int i = 0; i < L; ++i) keep[i] = A[i]->G->absorb(runs[i].r0);
        e->accept(keep);
        // each one's share of the next batch's rows for drafts
        for (int i = 0; i < L; ++i) { A[i]->G->cap = (MV - 1) / L; A[i]->G->advance(runs[i].r0); }
    }
    void rounds(std::vector<Slot*>& A) {
        if (rb_every > 0) {   // between rounds
            const int moved = e->follow();
            for (Slot* s : A) s->job->s.swaps += moved;
        }
        if (A.size() == 1) {
            A[0]->G->cap = MOST;
            A[0]->G->round();
        } else {   // those that have waited longest, as many as a batch has rows, all in the first one's Loop mode
            std::vector<Slot*> B(A);
            std::stable_sort(B.begin(), B.end(), [](const Slot* a, const Slot* b) { return a->served < b->served; });
            if (e->loop) { const int mode = B[0]->job->lmode; B.erase(std::remove_if(B.begin(), B.end(), [&](const Slot* s) { return s->job->lmode != mode; }), B.end()); }
            if ((int) B.size() > e->MV) B.resize(e->MV);
            ++round_no;
            for (Slot* s : B) s->served = round_no;
            round_of(B);
        }
        for (Slot* s : A) show(*s);
        for (Slot* s : A) if (!s->G->go) finish(*s);
    }

    void worker() {
        double owed = 0;   // how long the answers still go on before the next piece of a prompt
        std::vector<Slot*> P, A;
        while (!g_stop) {
            admit();
            P.clear(); A.clear();
            for (auto& s : slots) if (s->phase == 1) P.push_back(s.get()); else if (s->phase == 2) A.push_back(s.get());
            if (P.empty() && A.empty()) {
                rebalance_idle();
                std::unique_lock<std::mutex> lk(qm);
                qcv.wait_for(lk, std::chrono::milliseconds(200), [&] { return !q.empty() || g_stop; });
                continue;
            }
            if (A.empty()) owed = 0;
            const double t0 = now_ms();
            if (!P.empty() && owed <= 0) {   // the one that came first
                Slot* f = P[0];
                for (Slot* s : P) if (s->used < f->used) f = s;
                piece(*f, !A.empty());
                owed = A.empty() ? 0 : 0.3 * (now_ms() - t0);
            } else {
                rounds(A);
                owed -= now_ms() - t0;
            }
        }
        for (auto& s : slots) if (s->phase) { if (s->job->finish.empty()) s->job->finish = "cancelled"; finish(*s); }
    }
    // between requests, while none waits: the experts the last ones picked from the CPU go to the cards
    long long rb_seen = 0;
    void rebalance_idle() {
        if (!rb_idle || rb_seen == met.requests) return;
        rb_seen = met.requests;
        const double t0 = now_ms();
        int moved = 0;
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(qm);
                if (!q.empty() || g_stop) break;
            }
            const int n = e->rebalance_idle(32, 60);
            moved += n;
            if ((n == 0 && !e->moving()) || now_ms() - t0 > 3000) break;
        }
        if (moved) std::fprintf(stderr, "moved %d experts to the cards in %.0f ms (%lld in all)\n", moved, now_ms() - t0, e->n_swaps);
    }
    // once the engine is loaded
    void make_slots() {
        for (int i = 0; i < parallel; ++i) { slots.push_back(std::make_unique<Slot>()); slots.back()->id = i; }
        std::lock_guard<std::mutex> lk(info_m);
        info.resize(parallel);
    }

    // ---- requests --------------------------------------------------------------------------------------------------

    static int opt_bool(const Value& v) { return v.is_bool() ? (v.b ? 1 : 0) : -1; }

    void sampling(const Value& b, Job& j, bool thinking) {
        eng::Sampler& p = j.smp;
        const Defaults df = K::defaults(thinking);
        p.temp = d_temp >= 0 ? d_temp : df.temp;
        p.top_p = d_top_p >= 0 ? d_top_p : df.top_p;
        p.top_k = d_top_k >= 0 ? d_top_k : df.top_k;
        p.min_p = d_min_p;
        if (b["temperature"].is_num()) p.temp = (float) std::max(0.0, b["temperature"].num());
        if (b["top_p"].is_num()) p.top_p = (float) std::min(1.0, std::max(0.0, b["top_p"].num()));
        if (b["top_k"].is_num()) p.top_k = (int) b["top_k"].integer();
        if (b["min_p"].is_num()) p.min_p = (float) std::min(1.0, std::max(0.0, b["min_p"].num()));
        if (b["presence_penalty"].is_num()) p.presence = (float) b["presence_penalty"].num();
        if (b["frequency_penalty"].is_num()) p.frequency = (float) b["frequency_penalty"].num();
        for (const char* k : {"repetition_penalty", "repeat_penalty"})
            if (b[k].is_num() && b[k].num() > 0) p.repetition = (float) b[k].num();
        if (b["logit_bias"].is_obj())
            for (auto& kv : b["logit_bias"].o)
                if (kv.second.is_num()) p.bias.push_back({std::atoi(kv.first.c_str()), (float) std::max(-100.0, std::min(100.0, kv.second.num()))});
        eng::Sampler::Seed sd = d_seed;   // the request's seed, else the server's (--seed), else a random one for this answer
        if (!b["seed"].is_null()) {
            sd = eng::Sampler::read_seed(b["seed"].is_num() ? b["seed"].s : "");
            if (!sd.ok) throw chat::Error("seed: expected a whole number (-1: a random one)");
        }
        if (sd.given) p.set_seed(sd.v); else p.set_random();
        int mt = -1;
        for (const char* k : {"max_completion_tokens", "max_tokens", "n_predict"})
            if (b[k].is_num()) { mt = (int) b[k].integer(); break; }
        j.max_tokens = mt < 0 ? -1 : mt;
        const Value& st = b["stop"];
        if (st.is_str() && !st.s.empty()) j.parser.stops.push_back(st.s);
        else if (st.is_arr())
            for (auto& x : st.a) if (x.is_str() && !x.s.empty() && j.parser.stops.size() < 16) j.parser.stops.push_back(x.s);
        if (b["n"].is_num() && b["n"].integer() != 1) throw chat::Error("only n = 1 is supported");
        j.stream = b["stream"].truthy();
        j.include_usage = b["stream_options"]["include_usage"].truthy();
        if (b["timings_per_token"].is_bool()) j.timings_per_token = b["timings_per_token"].b;
        j.return_tokens = b["return_tokens"].truthy();
        j.return_progress = b["return_progress"].truthy();
        if (b["cache_prompt"].is_bool()) j.cache_prompt = b["cache_prompt"].b;
        if (b["id_slot"].is_num()) {
            j.id_slot = (int) std::max(-1LL, b["id_slot"].integer());
            if (j.id_slot >= parallel)
                throw chat::Error("id_slot " + std::to_string(j.id_slot) + ": the server has " + std::to_string(parallel) + " slot" + (parallel > 1 ? "s (0 to " + std::to_string(parallel - 1) + ")" : " (0)") +
                                  "; start it with a larger --parallel");
        }
        // the Loop: by the turn (thinking runs the passes), or the request's loop_passes (1: the model alone)
        j.lmode = loop_T > 1 && (thinking || !j.chat) ? 1 : 0;
        if (b["loop_passes"].is_num()) j.lmode = loop_T > 1 && b["loop_passes"].integer() >= 2 ? 1 : 0;
        // the thinking budget: reasoning_budget_tokens, or the names other servers read; 0 or less: none
        const Value* bv = &b["reasoning_budget_tokens"];
        for (const char* k : {"thinking_token_budget", "thinking_budget", "thinking_budget_tokens"})
            if (bv->is_null()) bv = &b[k];
        if (!bv->is_null()) {
            if (!bv->is_num() || bv->num() != (double) (long long) bv->num())
                throw chat::Error("reasoning_budget_tokens: expected a whole number of tokens (0: no budget)");
            j.budget = (int) std::max(0LL, std::min(1LL << 30, bv->integer()));
        } else j.budget = d_budget;
        if (j.budget > 0 && thinking && j.parser.reasoning) {
            j.smp.pieces = &pieces;
            j.smp.set_budget(j.budget, tok.id_of("</think>"), wrap_toks);
        } else j.budget = 0;
    }

    // the request's pictures: read their files (data: URIs, or a local path when --allow-files), put n image tokens in
    // the prompt for each placeholder (n from the picture's size, as the reader will make them)
    void add_pictures(chat::Prompt& P, Job& j) {
        if (!vision) throw chat::Error("image input is not supported: start the server with --mmproj (the model's picture reader)");
        // a picture's place: one token between its marks, or alone
        const char* const* pt = K::picture();
        const int pad = tok.id_of(pt[0]), vs = pt[1] ? tok.id_of(pt[1]) : -1, ve = pt[2] ? tok.id_of(pt[2]) : -1;
        if (pad < 0 || (pt[1] && vs < 0) || (pt[2] && ve < 0)) throw chat::Error("the model's tokenizer has no vision tokens");
        const int img_id = e && e->h.img_tok >= 0 ? e->h.img_tok : pad;
        std::vector<int> out;
        out.reserve(j.prompt.size() + 4096 * P.pictures.size());
        size_t pi = 0;
        for (size_t i = 0; i < j.prompt.size(); ++i) {
            out.push_back(j.prompt[i]);
            if (j.prompt[i] != pad || (pt[1] && !(i > 0 && j.prompt[i - 1] == vs)) || (pt[2] && !(i + 1 < j.prompt.size() && j.prompt[i + 1] == ve))) continue;
            if (pi >= P.pictures.size()) throw chat::Error("an image placeholder in the text has no picture");
            out.pop_back();
            Pic pc;
            const std::string& url = P.pictures[pi].url;
            if (!P.pictures[pi].file.empty()) {   // of a video
                pc.bytes = std::move(P.pictures[pi].file);
                pc.next = std::move(P.pictures[pi].next);
            } else if (url.compare(0, 5, "data:") == 0) {
                const size_t comma = url.find(',');
                if (comma == std::string::npos || url.find(";base64") > comma) throw chat::Error("image " + std::to_string(pi + 1) + ": only base64 data URIs are supported");
                if (!ae::img::b64decode(url.data() + comma + 1, url.size() - comma - 1, pc.bytes)) throw chat::Error("image " + std::to_string(pi + 1) + ": bad base64");
            } else if (allow_files && (url.compare(0, 7, "file://") == 0 || (!url.empty() && url[0] == '/'))) {
                const std::string path = url.compare(0, 7, "file://") == 0 ? url.substr(7) : url;
                std::ifstream f(path, std::ios::binary);
                if (!f) throw chat::Error("image " + std::to_string(pi + 1) + ": cannot open " + path);
                pc.bytes.assign(std::istreambuf_iterator<char>(f), {});
            } else throw chat::Error("image " + std::to_string(pi + 1) + ": give the picture as a base64 data: URI (http URLs are not fetched)");
            int w = 0, h = 0;
            if (!pic_size(pc.bytes.data(), pc.bytes.size(), w, h)) throw chat::Error("image " + std::to_string(pi + 1) + ": not a PNG or JPEG file");
            if (w > 16384 || h > 16384) throw chat::Error("image " + std::to_string(pi + 1) + ": larger than 16384 pixels");
            pc.n = vision->tokens(w, h, pc.nx, pc.ny, !pc.next.empty());
            pc.p0 = (int) out.size();
            pc.key = pic_hash(pc.bytes);
            if (!pc.next.empty()) {
                int w2 = 0, h2 = 0;
                if (!vision->video) throw chat::Error("this model's picture reader takes no video");
                if (!pic_size(pc.next.data(), pc.next.size(), w2, h2) || w2 > 16384 || h2 > 16384) throw chat::Error("image " + std::to_string(pi + 1) + ": its second frame is not a PNG or JPEG file, or too large");
                pc.key = (pc.key * 1099511628211ULL ^ pic_hash(pc.next)) | 1;
            }
            out.insert(out.end(), pc.n, img_id);
            j.pics.push_back(std::move(pc));
            ++pi;
        }
        if (pi != P.pictures.size()) throw chat::Error("the prompt lost an image placeholder");
        j.prompt.swap(out);
        // the static part (the cache's snapshot point) is in front of the first picture
        if (!j.pics.empty() && j.static_tokens > (size_t) j.pics[0].p0) j.static_tokens = 0;
    }

    // "strata_anchors": where the next prompts will go on from, for a client that writes its last message anew every time
    // (Autumn Air's holds the screen).  "system": where the first message ends; "last_message": where the last one
    // begins; a number: a token's place
    // Without it: where the answer's turn begins, for a model whose state is of one position only and whose template
    // writes an answer again without its (empty) reasoning in the next prompt
    void anchors(const Value& v, Job& j, bool add_gen) const {
        if (v.is_null()) {
            if (K::BACK_LIVE > 0 || K::OWN_FORMAT || !add_gen) return;
            const auto it = std::find(j.prompt.rbegin(), j.prompt.rend(), tok.id_of("<|im_start|>"));
            if (it != j.prompt.rend() && it + 1 != j.prompt.rend()) j.stops.push_back({(int) (j.prompt.rend() - it) - 1, 0});
            return;
        }
        const auto bad = [] { return chat::Error("strata_anchors: a list of \"system\", \"last_message\" or token positions"); };
        if (!v.is_arr()) throw bad();
        const int im = tok.id_of("<|im_start|>"), n = (int) j.prompt.size();
        std::vector<int> turns;
        for (int i = 0; i < n; ++i) if (im >= 0 && j.prompt[i] == im) turns.push_back(i);
        for (const auto& a : v.a) {
            int p = 0;
            if (a.is_num()) p = (int) std::max(0LL, std::min<long long>(n, a.integer()));
            else if (a.str() == "system") p = turns.size() >= 2 ? turns[1] : 0;
            else if (a.str() == "last_message") p = turns.size() >= 3 ? turns[turns.size() - 2] : 0;   // (the last turn is the answer's)
            else throw bad();
            for (const Pic& pc : j.pics) if (pc.p0 < p && p < pc.p0 + pc.n) p = 0;
            if (p > 0 && p < n) j.stops.push_back({p, 0});
        }
    }

    // a chat request's prompt and settings (throws chat::Error); returns the rendered prompt text
    std::string build_chat(const Value& b, Job& j) {
        Value tools = b["tools"];
        const Value& tc = b["tool_choice"];
        if (tc.is_str() && tc.s == "none") tools = Value();
        const Value& kw = b["chat_template_kwargs"];
        std::string fname;
        const bool must = tool_choice(tc, tools, fname);
        std::string er = b["reasoning_effort"].str();
        if (er.empty()) er = kw["reasoning_effort"].str();
        if (er.empty() && b["reasoning"].is_obj()) er = b["reasoning"]["effort"].str();
        int et = -1;
        for (const Value* v : {&b["enable_thinking"], &kw["enable_thinking"], &b["think"]}) if (opt_bool(*v) >= 0) { et = opt_bool(*v); break; }
        const bool add_gen = !(b["add_generation_prompt"].is_bool() && !b["add_generation_prompt"].b);
        Value made;                    // the messages with the frames of the video files in them
        bool clips = false;
        try { clips = clip::expand(b["messages"], b.has("video") ? b["video"] : b["strata_video"], allow_files, made); }
        catch (const clip::Error& ex) { throw chat::Error(ex.what()); }
        const Value& msgs = clips ? made : b["messages"];
        chat::Prompt P;
        bool thinking;                 // the answer begins with reasoning
        std::string head, tail;        // a call that tool_choice asks for: in front of the function's name, and behind it
        j.parser.reasoning = false;
        if (custom) {
            chat::Custom::Ask a;
            a.messages = &msgs;
            a.tools = tools;
            a.kwargs = &kw;
            a.effort = er.empty() && et < 0 && effort_given ? effort : er;
            a.thinking = et;
            a.add_gen = add_gen;
            chat::Custom::Out o = custom->render(a);
            P = std::move(o.p);
            j.parser.reasoning = o.open;
            j.parser.may_think = !o.open && !o.closed;
            thinking = o.open || (j.parser.may_think && et != 0);
            if (must && !custom->call.known) throw chat::Error("tool_choice: the chat template shows no tool call in <tool_call> tags that the server could begin");
            head = (o.open ? custom->call.between : "") + custom->call.before;
            tail = custom->call.after;
        } else {
            const bool preserve = kw["preserve_thinking"].is_bool() ? kw["preserve_thinking"].b : true;
            const std::string eff = chat::resolve_effort(fmt, er, et, effort);
            P = chat::render(fmt, msgs, tools, eff, preserve, add_gen);
            j.parser.reasoning = thinking = eff != "off";
            // the template's own text: Qwen4 writes a call right after </think>, Qwen3.8 after "</think>\n\n"
            head = (fmt == chat::Fmt::Qwen38 && thinking ? "\n\n" : "") + std::string("<tool_call>\n<function=");
            tail = ">\n";
        }
        j.prompt = P.tokens(tok, &j.static_tokens);
        if (P.images > 0) add_pictures(P, j);
        if (j.static_tokens > 0) j.stops.push_back({(int) j.static_tokens, 512});
        anchors(b["strata_anchors"], j, add_gen);
        std::sort(j.stops.begin(), j.stops.end(), [](const Job::Stop& x, const Job::Stop& y) { return x.pos != y.pos ? x.pos < y.pos : x.least < y.least; });
        j.tools = tools;
        j.parser.schema = &j.tools;
        j.parser.tools = tools.is_arr() && !tools.a.empty();
        j.parser.trim_text = true;
        const bool open = j.parser.reasoning;
        if (b["reasoning_format"].str() == "none") { j.parser.reasoning = j.parser.may_think = false; j.parser.trim_text = false; }
        sampling(b, j, thinking);
        if (b["logprobs"].truthy()) j.logprobs = (int) std::max(0LL, std::min(20LL, b["top_logprobs"].integer(0)));
        if (must) {   // the call's start is forced once the reasoning is over
            std::vector<std::string> choices;   // "required" with several tools: the name is the model's pick among them
            if (!fname.empty()) head += fname + tail;
            else for (const auto& nm : tool_names(tools)) choices.push_back(nm + tail);
            chat::Prompt F;
            F.t(head);
            j.smp.pieces = &pieces;
            j.smp.force(F.tokens(tok), open ? tok.id_of("</think>") : -1, std::move(choices));
        }
        return P.text;
    }

    static std::vector<std::string> tool_names(const Value& tools) {
        std::vector<std::string> names;
        for (const auto& t : tools.a) {
            const Value& f = t["function"].is_obj() ? t["function"] : t;
            if (!f["name"].str().empty()) names.push_back(f["name"].str());
        }
        return names;
    }
    // tool_choice "required" or a named function: true, and the function when it is certain which
    static bool tool_choice(const Value& tc, const Value& tools, std::string& fname) {
        bool must = tc.is_str() && tc.s == "required";
        if (tc.is_obj()) {
            fname = tc["function"].is_obj() ? tc["function"]["name"].str() : tc["name"].str();
            if (fname.empty()) throw chat::Error("tool_choice: a function's name is missing");
            must = true;
        }
        if (!must) return false;
        if (!tools.is_arr() || tools.a.empty()) throw chat::Error("tool_choice requires a tool, and the request defines none");
        const std::vector<std::string> names = tool_names(tools);
        if (!fname.empty() && std::find(names.begin(), names.end(), fname) == names.end())
            throw chat::Error("tool_choice names \"" + fname + "\", which is not among the tools");
        if (fname.empty() && names.size() == 1) fname = names[0];
        return true;
    }

    // a chat template of the user's own (throws chat::Error, with the line, when it cannot be read)
    void set_template(const std::string& text, const std::string& from) {
        if (text.find_first_not_of(" \t\r\n") == std::string::npos) throw chat::Error(from + " is empty");
        if (text.find("{{") == std::string::npos && text.find("{%") == std::string::npos) throw chat::Error(from + " is not a Jinja template: it has no {{ }} and no {% %}");
        const int bos = (int) m.i("tokenizer.ggml.bos_token_id", -1);
        try { custom = std::make_unique<chat::Custom>(text, tok, bos >= 0 ? tok.piece(bos) : "", tok.eos >= 0 ? tok.piece(tok.eos) : ""); }
        catch (const jinja::Error& e) { throw chat::Error(from + ": " + e.what()); }
        // (the model's own template, also when it is given as a file)
        custom->bare_tools = K::BARE_TOOLS && text == m.s("tokenizer.chat_template");
    }

    // the model's own template, for the models whose format is not built in; false (said on stderr) when it cannot be used
    bool model_template() {
        if (K::OWN_FORMAT) return true;
        try { set_template(m.s("tokenizer.chat_template"), "the model's chat template"); }
        catch (const chat::Error& ex) { std::fprintf(stderr, "%s\n", ex.what()); return false; }
        return true;
    }

    void build_text(const Value& b, Job& j) {
        const Value& p = b["prompt"];
        if (p.is_str()) j.prompt = tok.encode(p.s);
        else if (p.is_arr() && !p.a.empty() && p.a[0].is_num()) for (auto& x : p.a) j.prompt.push_back((int) x.integer());
        else if (p.is_arr() && p.a.size() == 1 && p.a[0].is_str()) j.prompt = tok.encode(p.a[0].s);
        else if (p.is_arr() && p.a.size() == 1 && p.a[0].is_arr()) for (auto& x : p.a[0].a) j.prompt.push_back((int) x.integer());
        else throw chat::Error("prompt must be a string or an array of token ids (one prompt)");
        j.parser.reasoning = false;
        j.parser.tools = false;
        j.parser.trim_text = false;
        sampling(b, j, false);
        if (b["logprobs"].is_num()) j.logprobs = (int) std::max(0LL, std::min(20LL, b["logprobs"].integer()));
    }

    // final: the answer is over; first: the first piece of a stream (both have the numbers that do not change)
    Value timings(const Stats& s, bool final, bool first = false) const {
        Value t = Value::object();
        t.set("cache_n", s.cache_n);
        t.set("prompt_n", s.prompt_n);
        t.set("prompt_ms", Value::fixed(s.prefill_ms, 3));
        t.set("prompt_per_token_ms", Value::fixed(s.prompt_n ? s.prefill_ms / s.prompt_n : 0, 3));
        t.set("prompt_per_second", Value::fixed(s.prompt_n && s.prefill_ms > 0 ? s.prompt_n * 1000.0 / s.prefill_ms : 0, 2));
        if (final || first) {
            t.set("prompt_path", s.path);
            if (loop_T > 1) t.set("loop_passes", s.passes);
            if (s.pictures || vision) {
                t.set("images_n", s.pictures);
                t.set("image_tokens", s.picture_tokens);
                t.set("image_ms", Value::fixed(s.picture_ms, 3));
            }
            if (parallel > 1) t.set("id_slot", s.slot);
            t.set("queue_ms", Value::fixed(s.t_start - s.t_recv, 3));
            t.set("ttft_ms", Value::fixed(s.t_first - s.t_recv, 3));
        }
        const double pm = s.t_last - s.t_first;
        t.set("predicted_n", s.n_gen);
        t.set("predicted_ms", Value::fixed(pm, 3));
        t.set("predicted_per_token_ms", Value::fixed(s.n_gen > 1 ? pm / (s.n_gen - 1) : 0, 3));
        t.set("predicted_per_second", Value::fixed(s.n_gen > 1 && pm > 0 ? (s.n_gen - 1) * 1000.0 / pm : 0, 2));
        if (!final) t.set("recent_per_second", Value::fixed(s.recent_tps, 2));
        if (mtp) {
            t.set("draft_n", s.drafted);
            t.set("draft_n_accepted", s.accepted);
            if (final) {
                t.set("draft_acceptance", Value::fixed(s.drafted ? (double) s.accepted / s.drafted : 0, 4));
                t.set("rounds", s.rounds);
                t.set("tokens_per_round", Value::fixed(s.rounds ? (double) s.n_gen / s.rounds : 0, 3));
                t.set("ngram_rounds", s.ngram_rounds);
            }
        }
        if (final) {
            t.set("restore_ms", Value::fixed(s.restore_ms, 3));
            t.set("snapshot_ms", Value::fixed(s.snapshot_ms, 3));
            t.set("mtp_catchup_ms", Value::fixed(s.catchup_ms, 3));
            t.set("cpu_experts_prefill_ms", Value::fixed(s.cpu_prefill_ms, 3));
            t.set("cpu_experts_share", Value::fixed(s.cpu_share, 4));
            t.set("experts_moved", s.swaps);
            t.set("total_ms", Value::fixed(s.t_last - s.t_recv, 3));
        }
        return t;
    }

    Value usage(const Job& j) const {
        Value u = Value::object();
        const int pt = (int) j.prompt.size();
        u.set("prompt_tokens", pt);
        u.set("completion_tokens", j.s.n_gen);
        u.set("total_tokens", pt + j.s.n_gen);
        Value pd = Value::object();
        pd.set("cached_tokens", j.s.cache_n);
        u.set("prompt_tokens_details", pd);
        if (j.chat) {
            Value cd = Value::object();
            cd.set("reasoning_tokens", reasoning_tokens(j));
            u.set("completion_tokens_details", cd);
        }
        return u;
    }
    // the generated tokens before </think> (when the answer started inside the think block)
    int reasoning_tokens(const Job& j) const {
        if (!j.parser.reasoning) return 0;
        const int te = tok.id_of("</think>");
        for (size_t i = 0; i < j.tokens.size(); ++i) if (j.tokens[i] == te) return (int) i;
        return (int) j.tokens.size();
    }

    static Value tool_calls_json(const std::vector<chat::ToolCall>& calls) {
        Value a = Value::array();
        for (const auto& x : calls) {
            Value c = Value::object();
            c.set("id", x.id);
            c.set("type", "function");
            Value f = Value::object();
            f.set("name", x.name);
            f.set("arguments", x.args);
            c.set("function", f);
            a.push(c);
        }
        return a;
    }
    // the parts of a stream's piece: the id and the name with a call's first part only
    static Value tool_parts_json(const std::vector<chat::CallPart>& parts) {
        Value a = Value::array();
        for (const auto& x : parts) {
            Value c = Value::object();
            c.set("index", x.index);
            Value f = Value::object();
            if (!x.id.empty()) {
                c.set("id", x.id);
                c.set("type", "function");
                f.set("name", x.name);
            }
            f.set("arguments", x.args);
            c.set("function", f);
            a.push(c);
        }
        return a;
    }
    static Value progress_json(const Progress& p, int total, int cached) {
        Value o = Value::object();
        o.set("total", total);
        o.set("cache", cached);
        o.set("processed", p.at);
        o.set("time_ms", (long long) std::llround(p.ms));
        if (p.images) {
            o.set("images", p.images);
            o.set("image", p.image);
            o.set("image_part", Value::fixed(p.image ? p.image_part : 0, 3));
        }
        return o;
    }

    Value base_obj(const Job& j, const char* object) const {
        Value o = Value::object();
        o.set("id", j.id);
        o.set("object", object);
        o.set("created", j.created);
        o.set("model", j.model);
        o.set("system_fingerprint", "autumn-engine");
        return o;
    }

    // wait for the job; true when done, false when the client went away (the job is cancelled)
    template <class F>
    bool wait(Conn& c, Job& j, F ready) {
        std::unique_lock<std::mutex> lk(j.mu);
        for (;;) {
            if (j.cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return ready(); })) return true;
            lk.unlock();
            const bool gone = c.peer_closed();
            lk.lock();
            if (gone) { j.cancel = true; return false; }
        }
    }

    bool enqueue(const std::shared_ptr<Job>& j) {
        std::lock_guard<std::mutex> lk(qm);
        if ((int) q.size() >= max_queue) return false;
        q.push_back(j);
        qcv.notify_one();
        return true;
    }

    bool run_job(Conn& c, const Request& r, const std::shared_ptr<Job>& jp) {
        Job& j = *jp;
        if (!enqueue(jp)) return c.json(503, error_body(503, "too many requests waiting"), r.keep_alive);
        if (!j.stream) {
            if (!wait(c, j, [&] { return j.done; })) return false;
            std::lock_guard<std::mutex> lk(j.mu);
            if (j.err_status) return c.json(j.err_status == 499 ? 400 : j.err_status, error_body(j.err_status, j.err_msg), r.keep_alive);
            Value o = base_obj(j, j.chat ? "chat.completion" : "text_completion");
            Value ch = Value::object();
            ch.set("index", 0);
            if (j.chat) {
                Value msg = Value::object();
                msg.set("role", "assistant");
                msg.set("content", j.calls.empty() || !j.content.empty() ? Value(j.content) : Value());
                if (!j.reasoning.empty()) msg.set("reasoning_content", j.reasoning);
                if (!j.calls.empty()) msg.set("tool_calls", tool_calls_json(j.calls));
                ch.set("message", msg);
            } else ch.set("text", j.content);
            if (j.logprobs >= 0) {
                Value lpv = Value::object();
                lpv.set("content", j.logprob_list);
                ch.set("logprobs", lpv);
            } else ch.set("logprobs", Value());
            ch.set("finish_reason", j.finish == "cancelled" ? "stop" : j.finish);
            Value chs = Value::array();
            chs.push(ch);
            o.set("choices", chs);
            o.set("usage", usage(j));
            o.set("timings", timings(j.s, true));
            if (j.return_tokens) { Value t = Value::array(); for (int x : j.tokens) t.push(x); o.set("tokens", t); }
            return c.json(200, o, r.keep_alive);
        }
        // streaming: each wake sends what was released since the last one
        bool begun = false, role_sent = false, timed = false;
        double t_sent = 0;
        for (;;) {
            chat::Delta d;
            std::vector<int> toks;
            Value lps;
            bool done, prog;
            Progress pr;
            {
                if (!wait(c, j, [&] { return j.done || j.prog_new || !j.pend.empty() || !j.pend_tok.empty(); })) return false;
                std::lock_guard<std::mutex> lk(j.mu);
                prog = j.prog_new;
                j.prog_new = false;
                pr = j.prog;
                d = std::move(j.pend);
                j.pend = chat::Delta{};
                toks.swap(j.pend_tok);
                lps = std::move(j.pend_lp);
                j.pend_lp = Value::array();
                done = j.done;
                if (j.err_status && !begun) return c.json(j.err_status == 499 ? 400 : j.err_status, error_body(j.err_status, j.err_msg), r.keep_alive);
            }
            if (!begun) { if (!c.sse_begin(r.keep_alive)) { j.cancel = true; return false; } begun = true; }
            if (j.err_status) {   // after the stream began (a picture that cannot be read, behind its progress)
                c.sse(error_body(j.err_status, j.err_msg));
                c.sse_end();
                return r.keep_alive;
            }
            Value o = base_obj(j, j.chat ? "chat.completion.chunk" : "text_completion");
            Value ch = Value::object();
            ch.set("index", 0);
            // tokens that say nothing yet (the start of a tag) are told by the numbers alone, now and then
            const double t_now = now_ms();
            const bool has = prog || !d.empty() || (j.chat && !role_sent) || (j.return_tokens && !toks.empty()) || lps.size() > 0 ||
                             (j.timings_per_token && !toks.empty() && t_now - t_sent > 100);
            if (j.chat) {
                Value delta = Value::object();
                if (!role_sent) { delta.set("role", "assistant"); role_sent = true; }
                if (!d.reasoning.empty()) delta.set("reasoning_content", d.reasoning);
                if (!d.content.empty() || (delta.has("role") && d.reasoning.empty() && d.calls.empty())) delta.set("content", d.content);
                if (!d.calls.empty()) delta.set("tool_calls", tool_parts_json(d.calls));
                ch.set("delta", delta);
            } else ch.set("text", d.content);
            if (j.logprobs >= 0 && lps.size()) { Value lpv = Value::object(); lpv.set("content", lps); ch.set("logprobs", lpv); }
            else ch.set("logprobs", Value());
            Value fin;
            Stats snap;
            {
                std::lock_guard<std::mutex> lk(j.mu);
                snap = j.s;
                if (done) fin = Value(j.finish == "cancelled" ? std::string("stop") : j.finish);
            }
            if (has) {
                ch.set("finish_reason", Value());
                Value chs = Value::array();
                chs.push(ch);
                o.set("choices", chs);
                if (prog) o.set("prompt_progress", progress_json(pr, (int) j.prompt.size(), snap.cache_n));
                if (j.timings_per_token && snap.n_gen > 0) { o.set("timings", timings(snap, false, !timed)); timed = true; }
                t_sent = t_now;
                if (j.return_tokens) { Value t = Value::array(); for (int x : toks) t.push(x); o.set("tokens", t); }
                if (!c.sse(o)) { j.cancel = true; return false; }
            }
            if (done) {
                Value f = base_obj(j, j.chat ? "chat.completion.chunk" : "text_completion");
                Value fc = Value::object();
                fc.set("index", 0);
                if (j.chat) fc.set("delta", Value::object()); else fc.set("text", "");
                fc.set("logprobs", Value());
                fc.set("finish_reason", fin);
                Value chs = Value::array();
                chs.push(fc);
                f.set("choices", chs);
                f.set("timings", timings(snap, true));
                if (!c.sse(f)) return false;
                if (j.include_usage) {
                    Value u = base_obj(j, j.chat ? "chat.completion.chunk" : "text_completion");
                    u.set("choices", Value::array());
                    std::lock_guard<std::mutex> lk(j.mu);
                    u.set("usage", usage(j));
                    if (!c.sse(u)) return false;
                }
                if (!c.sse_end()) return false;
                return r.keep_alive;
            }
        }
    }
    Value models() const {
        Value d = Value::object();
        d.set("id", model_name);
        d.set("object", "model");
        d.set("created", (long long) std::time(nullptr));
        d.set("owned_by", "autumn-engine");
        Value meta = Value::object();
        meta.set("n_ctx", e ? e->ctx_max : 0);
        meta.set("n_vocab", tok.n_vocab());
        meta.set("arch", m.arch);
        meta.set("mtp", mtp_desc);
        d.set("meta", meta);
        Value a = Value::array();
        a.push(d);
        Value o = Value::object();
        o.set("object", "list");
        o.set("data", a);
        return o;
    }

    Value props() const {
        Value o = Value::object();
        o.set("model", model_name);
        o.set("model_path", m.paths.empty() ? "" : m.paths[0]);
        o.set("arch", m.arch);
        o.set("chat_format", custom ? (own_template ? "custom" : "model") : fmt == chat::Fmt::Qwen4 ? "qwen4" : "qwen3.5/3.8");
        o.set("chat_template", custom ? custom->source() : m.s("tokenizer.chat_template"));
        o.set("n_ctx", e ? e->ctx_max : 0);   // of each chat
        o.set("total_slots", parallel);
        o.set("default_reasoning_effort", effort);
        Value sp = Value::object();
        sp.set("mtp", mtp_desc);
        sp.set("draft_max", mtp ? draft : 0);
        sp.set("draft_min_p", Value::fixed(draft_min_p, 3));
        sp.set("draft_max_sampling", mtp ? std::min(draft, draft_s) : 0);
        sp.set("draft_min_p_sampling", Value::fixed(draft_min_p_s, 3));
        sp.set("sampled_drafts", "drawn from the draft head when top_k is 1 to 32, kept by min(1, p/q)");
        sp.set("ngram_draft_max", mtp ? ngram : 0);
        o.set("speculative", sp);
        Value lo = Value::object();
        lo.set("adapter", loop_desc);
        lo.set("passes", loop_T);
        lo.set("when", loop_T > 1 ? "thinking turns (a request's loop_passes decides otherwise)" : "never");
        o.set("loop", lo);
        Value la = Value::array();
        for (const auto& [f, sc] : loras) {
            Value x = Value::object();
            x.set("path", f);
            x.set("scale", Value::fixed(sc, 4));
            la.push(x);
        }
        o.set("lora", la);
        o.set("reasoning_budget_tokens", d_budget);
        if (e) {
            Value kv = Value::object();
            kv.set("positions", e->kv_ctx);
            kv.set("grows_to", e->ctx_max);
            kv.set("grows", e->n_grows);
            kv.set("grow_ms", Value::fixed(e->grow_ms, 1));
            o.set("kv", kv);
        }
        Value d = Value::object();
        const Defaults th = K::defaults(true), no = K::defaults(false);
        auto both = [](float a, float b) {
            char t[64];
            std::snprintf(t, sizeof t, "%g thinking, %g otherwise", a, b);
            return a == b ? Value::fixed(a, 3) : Value(t);
        };
        d.set("temperature", d_temp >= 0 ? Value::fixed(d_temp, 3) : both(th.temp, no.temp));
        d.set("top_p", d_top_p >= 0 ? Value::fixed(d_top_p, 3) : both(th.top_p, no.top_p));
        d.set("top_k", d_top_k >= 0 ? d_top_k : th.top_k);
        d.set("min_p", Value::fixed(d_min_p, 3));
        d.set("seed", d_seed.given ? Value((unsigned long long) d_seed.v) : Value(-1));
        o.set("default_generation_settings", d);
        Value mo = Value::object();
        mo.set("vision", vision != nullptr);
        o.set("modalities", mo);
        if (vision) {
            Value v = Value::object();
            v.set("mmproj", vision_desc);
            Value vc = Value::array();
            for (const auto& pt : vision->parts) vc.push(pt.dev);
            v.set("cards", vc);
            v.set("image_min_tokens", vision->min_tokens);
            v.set("image_max_tokens", vision->max_tokens);
            o.set("vision", v);
        }
        o.set("prompt_cache_snapshots", n_snap);
        o.set("snapshot_mib", Value::fixed(snaps ? snaps->total() / 1048576.0 : 0, 1));
        if (e) {
            Value cards = Value::array();
            for (int c = 0; c < e->C; ++c) cards.push(c);
            o.set("cards", cards);
        }
        o.set("state", g_state == 1 ? "ready" : "loading");
        return o;
    }

    std::string metrics() const {
        std::string o;
        auto line = [&](const char* name, const char* help, const char* type, double v) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "# HELP autumn_%s %s\n# TYPE autumn_%s %s\nautumn_%s %.6g\n", name, help, name, type, name, v);
            o += buf;
        };
        line("requests_total", "requests completed", "counter", (double) met.requests);
        line("request_errors_total", "requests refused or failed", "counter", (double) met.errors);
        line("prompt_tokens_total", "prompt tokens computed", "counter", (double) met.prompt_tokens);
        line("prompt_tokens_cached_total", "prompt tokens taken from the cache", "counter", (double) met.cached_tokens);
        line("tokens_predicted_total", "tokens generated", "counter", (double) met.gen_tokens);
        line("prompt_seconds_total", "time in prompt processing", "counter", met.prompt_us / 1e6);
        line("tokens_predicted_seconds_total", "time generating (first token to last)", "counter", met.gen_us / 1e6);
        line("drafts_total", "draft tokens verified", "counter", (double) met.drafted);
        line("drafts_accepted_total", "draft tokens kept", "counter", (double) met.accepted);
        line("requests_processing", "requests on the engine", "gauge", (double) met.busy);
        {
            std::lock_guard<std::mutex> lk(qm);
            line("requests_deferred", "requests waiting", "gauge", (double) q.size());
        }
        line("n_ctx", "context size", "gauge", e ? e->ctx_max : 0);
        long long held = 0;
        {
            std::lock_guard<std::mutex> lk(info_m);
            for (const auto& x : info) held += x.n_past;
        }
        line("sequence_position", "tokens in the cached sequences", "gauge", (double) held);
        line("slots", "chats answered at the same time", "gauge", parallel);
        if (e && g_state == 1) K::metrics(*e, line);
        return o;
    }

    // ---- a connection ----------------------------------------------------------------------------------------------

    bool authorized(const Request& r) const {
        if (api_key.empty()) return true;
        std::string a = r.header("authorization");
        if (a.rfind("Bearer ", 0) == 0) a = a.substr(7);
        return a == api_key || r.header("x-api-key") == api_key;
    }

    std::shared_ptr<Job> new_job(bool is_chat) {
        auto j = std::make_shared<Job>();
        j->chat = is_chat;
        std::lock_guard<std::mutex> lk(qm);
        char b[32];
        std::snprintf(b, sizeof b, "%lld", ++seq);
        j->id = chat::rand_id(is_chat ? "chatcmpl-" : "cmpl-", 16) + "-" + b;
        j->model = model_name;
        j->created = (long long) std::time(nullptr);
        return j;
    }

    // one request; false: close the connection
    bool handle(Conn& c, Request& r) {
        const double t_recv = now_ms();
        const bool keep = r.keep_alive;
        if (r.method == "OPTIONS") return c.respond(204, "", "", keep);
        const std::string& p = r.path;
        if (p == "/health" || p == "/v1/health") {
            if (g_state != 1) return c.json(503, error_body(503, "Loading model"), keep);
            Value o = Value::object();
            o.set("status", "ok");
            return c.json(200, o, keep);
        }
        if (!authorized(r)) return c.json(401, error_body(401, "Invalid API Key"), keep);
        if (r.method == "GET" && (p == "/v1/models" || p == "/models")) return c.json(200, models(), keep);
        if (r.method == "GET" && (p == "/props" || p == "/v1/props")) return c.json(200, props(), keep);
        if (r.method == "GET" && p == "/slots") return c.json(200, slots_json(), keep);
        if (r.method == "GET" && p == "/metrics") return c.respond(200, "text/plain; version=0.0.4", metrics(), keep);
        if (r.method == "GET" && p == "/") {
            return c.respond(200, "text/plain; charset=utf-8",
                             "autumn-engine: an OpenAI-compatible API (no UI). POST /v1/chat/completions, /v1/completions; GET /v1/models, "
                             "/health, /props, /slots, /metrics; POST /tokenize, /detokenize, /apply-template\n",
                             keep);
        }
        const bool chat_ep = p == "/v1/chat/completions" || p == "/chat/completions";
        const bool text_ep = p == "/v1/completions" || p == "/completions" || p == "/completion";
        const bool tok_ep = p == "/tokenize" || p == "/detokenize" || p == "/apply-template";
        if (!chat_ep && !text_ep && !tok_ep) return c.json(404, error_body(404, "no such endpoint: " + p), keep);
        if (r.method != "POST") return c.json(405, error_body(405, "use POST"), keep);
        Value b;
        std::string perr;
        if (!js::parse(r.body, b, &perr) || !b.is_obj()) return c.json(400, error_body(400, "the body is not a JSON object: " + perr), keep);
        try {
            if (p == "/tokenize") {
                const std::string text = b["content"].str();
                const bool special = !(b["parse_special"].is_bool() && !b["parse_special"].b);
                const std::vector<int> ids = special ? tok.encode(text) : tok.encode_plain(text);
                Value t = Value::array();
                const bool pieces = b["with_pieces"].truthy();
                for (int id : ids) {
                    if (!pieces) { t.push(id); continue; }
                    Value o = Value::object();
                    o.set("id", id);
                    o.set("piece", tok.piece(id));
                    t.push(o);
                }
                Value o = Value::object();
                o.set("tokens", t);
                return c.json(200, o, keep);
            }
            if (p == "/detokenize") {
                std::string s;
                for (auto& x : b["tokens"].a) s += tok.piece((int) x.integer());
                Value o = Value::object();
                o.set("content", s);
                return c.json(200, o, keep);
            }
            if (p == "/apply-template") {
                Job tmp;
                const std::string text = build_chat(b, tmp);
                Value o = Value::object();
                o.set("prompt", text);
                o.set("n_tokens", (int) tmp.prompt.size());
                o.set("static_tokens", (int) tmp.static_tokens);
                return c.json(200, o, keep);
            }
            if (g_state != 1) return c.json(503, error_body(503, "Loading model"), keep);
            auto j = new_job(chat_ep);
            j->s.t_recv = t_recv;
            if (chat_ep) build_chat(b, *j);
            else build_text(b, *j);
            return run_job(c, r, j);
        } catch (const chat::Error& ex) {
            ++met.errors;
            return c.json(400, error_body(400, ex.what()), keep);
        }
    }

    void connection(int fd) {
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        timeval tv{600, 0};   // an idle keep-alive connection is closed after 10 minutes
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        Conn c;
        c.fd = fd;
        for (;;) {
            Request r;
            int status = 0;
            std::string err;
            const int got = c.read_request(r, status, err);
            if (got == 0) break;
            if (got < 0) { c.json(status, error_body(status, err), false); break; }
            if (!handle(c, r) || !r.keep_alive) break;
        }
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
    }

    int listen_fd = -1;
    bool open_listener() {
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags = AI_PASSIVE;
        const std::string ps = std::to_string(port);
        if (getaddrinfo(host.c_str(), ps.c_str(), &hints, &res) != 0 || !res) { std::fprintf(stderr, "serve: cannot resolve %s\n", host.c_str()); return false; }
        for (addrinfo* a = res; a; a = a->ai_next) {
            const int fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
            if (fd < 0) continue;
            int one = 1;
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
            if (::bind(fd, a->ai_addr, a->ai_addrlen) == 0 && ::listen(fd, 128) == 0) { listen_fd = fd; break; }
            ::close(fd);
        }
        freeaddrinfo(res);
        if (listen_fd < 0) { std::fprintf(stderr, "serve: cannot listen on %s:%d (%s)\n", host.c_str(), port, std::strerror(errno)); return false; }
        return true;
    }
    void accept_loop() {
        while (!g_stop) {
            sockaddr_storage sa;
            socklen_t sl = sizeof sa;
            const int fd = ::accept(listen_fd, (sockaddr*) &sa, &sl);
            if (fd < 0) { if (errno == EINTR) continue; if (g_stop) break; usleep(10000); continue; }
            std::thread([this, fd] { connection(fd); }).detach();
        }
    }
};

}  // namespace srv
