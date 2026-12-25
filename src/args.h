// autumn-engine: reading the command line.
#pragma once
#include "chat.h"
#include "sampler.h"
#include "server.cuh"
#include "template.h"

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <dirent.h>
#include <iterator>
#include <regex>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

inline std::string read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot read %s\n", p.c_str()); std::exit(1); }
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// a chat template of the user's own: --chat-template TEXT, --chat-template-file FILE (the last one given counts)
struct TemplateArg {
    std::string text, from;
    template <class Next> bool read(const std::string& a, Next&& next) {
        if (a != "--chat-template" && a != "--chat-template-file") return false;
        const std::string v = next();
        from = a;
        if (a == "--chat-template") { text = v; return true; }
        from += " " + v;
        std::ifstream f(v, std::ios::binary);
        struct stat st;
        if (!f || stat(v.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) { std::fprintf(stderr, "%s: there is no such file, or it cannot be read\n", from.c_str()); std::exit(2); }
        text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        return true;
    }
    // false (and the reason on stderr) when it is no template that can be read
    template <class Server> bool apply(Server& S) const {
        if (from.empty()) return true;
        try { S.set_template(text, from); }
        catch (const chat::Error& ex) { std::fprintf(stderr, "%s\n", ex.what()); return false; }
        S.own_template = true;
        const chat::Custom& c = *S.custom;
        if (!c.trouble.empty()) std::fprintf(stderr, "%s: warning: it does not write a simple question into a prompt: %s\n", from.c_str(), c.trouble.c_str());
        else if (!c.uses_tools()) std::fprintf(stderr, "%s: it has no tools: the model will not hear of a request's\n", from.c_str());
        return true;
    }
};

// where the experts beside the cards are kept: --load-mode MODE, --ram-budget GIB
struct LoadArg {
    std::string mode = "auto";
    double budget = 0;
    template <class Next> bool read(const std::string& a, Next&& next) {
        if (a == "--load-mode" || a == "-lm") {
            mode = next();
            for (const char* k : {"auto", "none", "mmap", "mlock", "mmap+mlock", "dio"}) if (mode == k) return true;
            std::fprintf(stderr, "%s %s: the modes are auto, none, mmap, mlock, mmap+mlock and dio\n", a.c_str(), mode.c_str());
            std::exit(2);
        }
        if (a != "--ram-budget") return false;
        const std::string v = next();
        char* end = nullptr;
        budget = std::strtod(v.c_str(), &end);
        if (end == v.c_str() || *end || !(budget > 0)) { std::fprintf(stderr, "--ram-budget %s: a number of GiB is wanted\n", v.c_str()); std::exit(2); }
        return true;
    }
    void check() const {
        if (budget > 0 && mode != "auto" && mode != "dio") {
            std::fprintf(stderr, "--ram-budget goes with --load-mode auto or dio: %s keeps the whole model in memory or leaves it to the page cache\n", mode.c_str());
            std::exit(2);
        }
    }
};

// "0,1,2" -> {0, 1, 2}
inline std::vector<int> parse_cards(const std::string& s) {
    std::vector<int> v;
    size_t p = 0;
    while (p < s.size()) {
        const size_t c = s.find(',', p);
        v.push_back(std::atoi(s.substr(p, c == std::string::npos ? std::string::npos : c - p).c_str()));
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return v;
}

inline std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    for (const char* p = s.c_str(); *p;) {
        while (*p && !(*p >= '0' && *p <= '9')) ++p;
        if (!*p) break;
        v.push_back((int) std::strtol(p, const_cast<char**>(&p), 10));
    }
    return v;
}

// --seed N: a whole number; a negative one is the same as none (a random seed)
inline eng::Sampler::Seed seed_arg(const std::string& t) {
    const eng::Sampler::Seed s = eng::Sampler::read_seed(t);
    if (!s.ok) { std::fprintf(stderr, "--seed: expected a whole number (-1: a random one), got \"%s\"\n", t.c_str()); std::exit(2); }
    return s;
}

// `serve`'s options that every model has
struct ServerArgs {
    TemplateArg own_template;
    std::string alias;
    template <class Server, class Next>
    bool read(Server& S, const std::string& a, Next&& next) {
        if (a == "--host") S.host = next();
        else if (a == "--port") S.port = std::atoi(next().c_str());
        else if (a == "--draft") S.draft = std::max(1, std::min(Server::MOST - 1, std::atoi(next().c_str())));
        else if (a == "--draft-sampling") S.draft_s = std::max(1, std::min(Server::MOST - 1, std::atoi(next().c_str())));
        else if (a == "--draft-min-p-sampling") S.draft_min_p_s = (float) std::atof(next().c_str());
        else if (a == "--draft-min-p") S.draft_min_p = (float) std::atof(next().c_str());
        else if (a == "--ngram") S.ngram = std::max(0, std::min(Server::MOST - 1, std::atoi(next().c_str())));
        else if (a == "--alias") alias = next();
        else if (a == "--api-key") S.api_key = next();
        else if (a == "--effort") { S.effort = next(); S.effort_given = true; }
        else if (own_template.read(a, next)) {}
        else if (a == "--temp") S.d_temp = (float) std::atof(next().c_str());
        else if (a == "--top-p") S.d_top_p = (float) std::atof(next().c_str());
        else if (a == "--top-k") S.d_top_k = std::atoi(next().c_str());
        else if (a == "--seed") S.d_seed = seed_arg(next());
        else if (a == "--min-p") S.d_min_p = (float) std::atof(next().c_str());
        else if (a == "--snapshots") S.n_snap = std::max(0, std::atoi(next().c_str()));
        else if (a == "--parallel" || a == "-np") S.parallel = std::max(1, std::min(32, std::atoi(next().c_str())));
        else if (a == "--max-queue") S.max_queue = std::max(1, std::atoi(next().c_str()));
        else if (a == "--rebalance") S.rb_every = std::max(0, std::atoi(next().c_str()));
        else if (a == "--no-rebalance") { S.rb_every = 0; S.rb_idle = false; }
        else if (a == "--allow-files") S.allow_files = true;
        else if (a == "--reasoning-budget") S.d_budget = std::max(0, std::atoi(next().c_str()));
        else return false;
        return true;
    }
    // the model's name for its clients, the key
    template <class Server>
    std::string finish(Server& S, const ae::Model& m) {
        if (S.api_key.empty() && std::getenv("AE_API_KEY")) S.api_key = std::getenv("AE_API_KEY");
        if (alias.empty()) {
            std::string b = m.paths[0];
            b = b.substr(b.find_last_of('/') + 1);
            if (b.size() > 5 && b.compare(b.size() - 5, 5, ".gguf") == 0) b.resize(b.size() - 5);
            static const std::regex shard("-[0-9]{5}-of-[0-9]{5}$");
            alias = std::regex_replace(b, shard, "");
        }
        S.model_name = alias;
        return alias;
    }
};

// a .gguf file next to the model whose name begins with `begin`, or holds `has` (the first by name; empty: none)
inline std::string beside(const std::string& model, const std::string& begin, const std::string& has = "") {
    const std::string dir = model.find('/') == std::string::npos ? "." : model.substr(0, model.find_last_of('/'));
    std::vector<std::string> found;
    if (DIR* d = opendir(dir.c_str())) {
        while (dirent* de = readdir(d)) {
            const std::string nm = de->d_name;
            if (nm.compare(0, begin.size(), begin) == 0 && nm.find(has) != std::string::npos && nm.size() > 5 && nm.compare(nm.size() - 5, 5, ".gguf") == 0) found.push_back(dir + "/" + nm);
        }
        closedir(d);
    }
    std::sort(found.begin(), found.end());
    return found.empty() ? "" : found[0];
}

// what closes the thinking when its budget is spent (Strata's words)
template <class Server>
void set_wrap(Server& S, const std::string& after) {
    S.wrap_toks = S.tok.encode("\n\nI have thought about this long enough; time to give my answer.\n");
    S.wrap_toks.push_back(S.tok.id_of("</think>"));
    if (!after.empty()) for (int t : S.tok.encode(after)) S.wrap_toks.push_back(t);
}

// `chat-template`: the prompt a chat request (a JSON file) becomes, without loading the weights
template <class Server>
int template_cmd(const ae::Model& m, int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: autumn-engine chat-template <model.gguf> request.json [--tokens] [--chat-template TEXT | --chat-template-file FILE]\n"); return 2; }
    ae::Tokenizer tok(m);
    Server S(m, tok);
    TemplateArg own_template;
    bool show_tokens = false;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--tokens") show_tokens = true;
        else if (!own_template.read(a, next)) { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (!own_template.apply(S)) return 2;
    if (!S.custom && !S.model_template()) return 2;
    js::Value b;
    std::string err;
    if (!js::parse(read_file(argv[3]), b, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    srv::Job j;
    try {
        const std::string text = S.build_chat(b, j);
        std::fwrite(text.data(), 1, text.size(), stdout);
        if (show_tokens) {
            std::printf("\n---- %zu tokens, static part %zu\n", j.prompt.size(), j.static_tokens);
            for (int id : j.prompt) std::printf("%d ", id);
            std::printf("\n");
        }
    } catch (const chat::Error& ex) { std::fprintf(stderr, "error: %s\n", ex.what()); return 1; }
    return 0;
}

// the server's door: it listens (and says "loading") while the model loads.  A stop during the load ends it at once: there
// is nothing to save yet
inline void on_signal(int) {
    if (srv::g_stop) _exit(130);
    if (srv::g_state == 0) _exit(0);
    srv::g_stop = true;
}
template <class Server>
struct Open {
    Server& S;
    bool ok;
    std::thread acc, tell;
    explicit Open(Server& s) : S(s) {
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        std::signal(SIGPIPE, SIG_IGN);
        ok = S.open_listener();
        if (!ok) return;
        std::fprintf(stderr, "listening on http://%s:%d (loading %s)\n", S.host.c_str(), S.port, S.model_name.c_str());
        acc = std::thread([this] { S.accept_loop(); });
        tell = std::thread([this] { S.progress_loop(); });
    }
    void close() {
        std::fprintf(stderr, "stopping\n");
        ::shutdown(S.listen_fd, SHUT_RDWR);
        ::close(S.listen_fd);
        acc.join();
        tell.join();
    }
};
