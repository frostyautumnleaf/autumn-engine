// autumn-engine: the commands for the dense Qwen3.5 models (GGUF architecture qwen35), a unit of its own beside main.cu.
//   autumn-engine serve <model.gguf> [--host H] [--port P] [-c N] ...        the HTTP server
//   autumn-engine run <model.gguf> -p TEXT | -f FILE | --ids "1 2 3" ...      one answer
//   autumn-engine chat-template <model.gguf> request.json                    the prompt a request becomes
#include "q35.h"

#include "args.h"
#include "kit_q35.cuh"

using namespace ae;
using Server = srv::Server<q35::Kit>;

static int first_card(const std::string& s) {
    const std::vector<int> v = parse_cards(s);
    if (v.size() != 1) { std::fprintf(stderr, "--card %s: these models run on one card; name one\n", s.c_str()); std::exit(2); }
    return v[0];
}

static int serve(const Model& m, int argc, char** argv) {
    Tokenizer tok(m);
    Server S(m, tok);
    S.ngram = Server::MOST - 1;   // (drafts from the text cost next to nothing here)
    ServerArgs common;
    int ctx = 32768, card = 0;
    std::string mmproj;
    std::vector<int> vcards;
    int vmin = 64, vmax = 16384;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (common.read(S, a, next)) {}
        else if (a == "-c" || a == "--ctx-size") ctx = std::max(1024, std::atoi(next().c_str()));
        else if (a == "--card") card = first_card(next());
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--no-mmproj") mmproj = "off";
        else if (a == "--vision-card" || a == "--vision-cards") vcards = parse_cards(next());
        else if (a == "--image-min-tokens") vmin = std::max(1, std::atoi(next().c_str()));
        else if (a == "--image-max-tokens") vmax = std::max(1, std::atoi(next().c_str()));
        else { std::fprintf(stderr, "%s: not an option for this model (%s)\n", a.c_str(), m.arch.c_str()); return 2; }
    }
    if (mmproj.empty()) mmproj = beside(m.paths[0], "mmproj");
    if (vmin > vmax) { std::fprintf(stderr, "--image-min-tokens is above --image-max-tokens\n"); return 2; }
    const std::string alias = common.finish(S, m);
    if (!common.own_template.apply(S)) return 2;
    if (!S.custom && !S.model_template()) return 2;
    Open<Server> open(S);
    if (!open.ok) return 1;
    std::unique_ptr<vis::Tower> tower;
    try {
        if (!mmproj.empty() && mmproj != "off") {
            tower = std::make_unique<vis::Tower>();
            if (vcards.empty()) vcards.push_back(card);
            tower->sums16 = true;    // 27% faster, and the answers' rounding is that of the fp16 values in between either way
            tower->resident = true;
            tower->grow = true;
            tower->load(mmproj, vcards, vmin, vmax);
            S.vision = tower.get();
            S.vision_desc = mmproj.substr(mmproj.find_last_of('/') + 1);
        }
        q35::Engine e(m, ctx);
        e.dev = card;
        e.NS = S.parallel;
        if (tower && tower->P != e.h.E) {
            std::fprintf(stderr, "%s: the reader makes %d-wide tokens, the model takes %d\n", mmproj.c_str(), tower->P, e.h.E);
            return 1;
        }
        set_wrap(S, "\n\n");
        e.load();
        std::fprintf(stderr, "%s: %d layers, width %d, %.2f GiB on card %d, loaded in %.1f s\n", alias.c_str(), e.h.n_layer, e.h.E, e.bytes_dev / 1073741824.0, card, e.load_s);
        q35::Prompts quick;
        S.e = &e;
        S.lp = &quick;
        S.snaps = std::make_unique<srv::Snapshots<q35::Kit>>(e);
        S.snaps->init(S.n_snap * S.parallel);
        S.make_slots();
        srv::g_state = 1;
        std::fprintf(stderr, "ready: %s, context %d, %d chat%s at the same time, %d prompt-cache snapshots of %.1f MiB, pictures and video %s\n", alias.c_str(), ctx, S.parallel,
                     S.parallel > 1 ? "s" : "", S.n_snap * S.parallel, S.snaps->total() / 1048576.0,
                     tower ? (S.vision_desc + ", " + std::to_string(vmin) + "-" + std::to_string(vmax) + " tokens").c_str() : "off");
        S.worker();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        std::fflush(stderr);
        _exit(1);   // (the listener's threads are still there)
    }
    open.close();
    return 0;
}

// Options: -p TEXT | -f FILE | --ids "1 2 3"; --raw (no chat template); --think; -n N (256); -c N (32768); --temp T
// (0: the likeliest), --top-k, --top-p, --seed; --ngram N (7); --top N (the N likeliest tokens at each step, with their
// probabilities); --force "4 5" (these tokens as the answer: how likely they were); --logits FILE (each step's row, float32);
// --batch N (tokens of a prompt read at once)
static int run(const Model& m, int argc, char** argv) {
    Tokenizer tok(m);
    std::string text, ids, logits;
    bool raw = false, think = false;
    int n_gen = 256, ctx = 32768, card = 0, top = 0, ngram = q35::Engine::MV - 1, batch = 0;
    std::vector<int> prompt, forced;
    eng::Sampler smp;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "-p") text = next();
        else if (a == "-f") text = read_file(next());
        else if (a == "--ids") prompt = parse_ids(next());
        else if (a == "--ids-file") prompt = parse_ids(read_file(next()));
        else if (a == "--raw") raw = true;
        else if (a == "--think") think = true;
        else if (a == "-n") n_gen = std::atoi(next().c_str());
        else if (a == "-c") ctx = std::atoi(next().c_str());
        else if (a == "--card") card = first_card(next());
        else if (a == "--temp") smp.temp = (float) std::atof(next().c_str());
        else if (a == "--top-k") smp.top_k = std::atoi(next().c_str());
        else if (a == "--top-p") smp.top_p = (float) std::atof(next().c_str());
        else if (a == "--seed") { const auto s = seed_arg(next()); if (s.given) smp.set_seed(s.v); else smp.set_random(); }
        else if (a == "--ngram") ngram = std::max(0, std::atoi(next().c_str()));
        else if (a == "--top") top = std::atoi(next().c_str());
        else if (a == "--force") forced = parse_ids(next());
        else if (a == "--logits") logits = next();
        else if (a == "--batch") batch = std::atoi(next().c_str());
        else { std::fprintf(stderr, "%s: not an option for this model (%s)\n", a.c_str(), m.arch.c_str()); return 2; }
    }
    if (prompt.empty()) {
        if (!raw) {
            Server S(m, tok);
            if (!S.model_template()) return 2;
            js::Value msg = js::Value::object(), msgs = js::Value::array(), b = js::Value::object();
            msg.set("role", "user");
            msg.set("content", text);
            msgs.push(msg);
            b.set("messages", msgs);
            b.set("enable_thinking", think);
            srv::Job j;
            S.build_chat(b, j);
            prompt = j.prompt;
        } else prompt = tok.encode(text);
    }
    if (prompt.empty()) { std::fprintf(stderr, "the prompt is empty (-p TEXT, -f FILE or --ids)\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size();
    q35::Engine e(m, std::max(ctx, (int) prompt.size() + n_gen + 16));
    e.dev = card;
    if (batch > 0) e.NB = batch;
    e.load();
    std::fprintf(stderr, "loaded in %.1f s, %.2f GiB on card %d; prompt %zu tokens\n", e.load_s, e.bytes_dev / 1073741824.0, card, prompt.size());
    double t0 = now_ms();
    e.prefill(prompt, true);
    double ms = now_ms() - t0;
    std::fprintf(stderr, "prompt read in %.1f ms (%.0f tokens/s)\n", ms, prompt.size() * 1000.0 / ms);
    const int im_end = tok.id_of("<|im_end|>"), eot = tok.id_of("<|endoftext|>");
    FILE* lf = logits.empty() ? nullptr : std::fopen(logits.c_str(), "wb");
    const auto look = [&](const float* row, int tk) {
        if (lf) std::fwrite(row, 4, e.h.vocab, lf);
        if (top <= 0) return;
        std::vector<std::pair<float, int>> v;
        for (int i = 0; i < e.h.vocab; ++i) v.push_back({row[i], i});
        std::partial_sort(v.begin(), v.begin() + top, v.end(), std::greater<>());
        double sum = 0;
        for (int i = 0; i < e.h.vocab; ++i) sum += std::exp((double) row[i] - v[0].first);
        std::fprintf(stderr, "[%d]", tk);
        for (int i = 0; i < top; ++i) std::fprintf(stderr, " %d:%.4f:%.5f", v[i].second, v[i].first, std::exp((double) v[i].first - v[0].first) / sum);
        std::fprintf(stderr, "\n");
    };
    int made = 0;
    double t1 = 0;
    std::vector<int> out;
    if (!forced.empty()) {
        for (int t : forced) {
            look(made ? e.logits_v_h : e.logits_h, t);
            e.verify(&t, 1);
            e.accept(1);
            if (++made == 1) t1 = now_ms();
        }
    } else {
        q35::Generator G(e, nullptr, smp);
        G.ngram = std::min(ngram, q35::Engine::MV - 1);
        G.on_logits = look;
        G.generate(n_gen, [&](int t) {
            if (++made == 1) t1 = now_ms();
            out.push_back(t);
            if (t == tok.eos || t == im_end || t == eot) return false;
            const std::string p = tok.piece(t);
            std::fwrite(p.data(), 1, p.size(), stdout);
            std::fflush(stdout);
            return true;
        });
        std::printf("\n");
        std::fprintf(stderr, "tokens:");
        for (int t : out) std::fprintf(stderr, " %d", t);
        std::fprintf(stderr, "\n");
        if (G.st.drafted) std::fprintf(stderr, "prompt lookup: %lld of %lld drafts kept in %lld rounds\n", G.st.accepted, G.st.drafted, G.st.rounds);
    }
    ms = now_ms() - t1;
    if (made > 1) std::fprintf(stderr, "%d tokens: %.1f a second after the first\n", made, (made - 1) * 1000.0 / ms);
    for (int n = 1; n <= q35::Engine::MV; ++n) if (e.n_verify[n]) std::fprintf(stderr, "%d-row steps: %.2f ms (%ld)\n", n, e.t_verify[n] / e.n_verify[n], e.n_verify[n]);
    if (lf) std::fclose(lf);
    return 0;
}

int q35_main(const std::string& cmd, const Model& m, int argc, char** argv) {
    try {
        if (cmd == "serve") return serve(m, argc, argv);
        if (cmd == "run") return run(m, argc, argv);
        if (cmd == "chat-template") return template_cmd<Server>(m, argc, argv);
    } catch (const std::exception& ex) { std::fprintf(stderr, "%s\n", ex.what()); return 1; }
    std::fprintf(stderr, "%s: there is no such command for this model (%s): serve, run, chat-template and tokenize\n", cmd.c_str(), m.arch.c_str());
    return 2;
}
