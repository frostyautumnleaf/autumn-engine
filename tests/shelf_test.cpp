// the reader and the shelf (src/shelf.h) on a file of its own: every piece as it is in the file, the bookkeeping whole after
// many picks, memory given back and taken again.   g++ -O2 -std=c++17 -pthread tests/shelf_test.cpp -o shelf_test && ./shelf_test DIR
#include "../src/shelf.h"
#include <random>

int main(int argc, char** argv) {
    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/shelf_test.bin";
    const int L = 6, NE = 64;
    std::mt19937 r(7);
    std::vector<size_t> size(L);                       // both parts together: 2 * size
    for (int l = 0; l < L; ++l) size[l] = l == 4 ? 230400 : 172800;
    std::vector<size_t> at;
    size_t total = 12345;                              // not on a block's edge
    for (int l = 0; l < L; ++l) for (int e = 0; e < NE; ++e) { at.push_back(total); total += 2 * size[l]; }
    std::vector<uint8_t> all(total + 777);
    for (auto& b : all) b = (uint8_t) r();
    { FILE* f = fopen(path.c_str(), "wb"); if (!f || fwrite(all.data(), 1, all.size(), f) != all.size()) { perror(path.c_str()); return 1; } fsync(fileno(f)); fclose(f); }
    int bad = 0;
    for (int mode = 0; mode < 4; ++mode) {
        const bool direct = mode % 2 == 0, later = mode >= 2;   // later: the places are filled while the picks go on
        ae::PieceReader R({path}, direct);
        if (direct && !R.direct()) printf("(no direct reads on this file system)\n");
        ae::Shelf S;
        S.parts = 2;
        S.init(L, NE, size);
        std::vector<int> list;
        for (int i = 0; i < L * NE; ++i) list.push_back(i);
        std::shuffle(list.begin(), list.end(), r);
        const size_t budget = 75u << 20;
        const size_t n = S.fill(list, budget);
        for (int p = 0; p < 2; ++p) S.buf[p] = ae::socket_memory(S.space(), 0);
        auto get = [&](int i, ae::PieceReader::Batch& b) { const size_t z = size[i / NE]; R.add({0, at[i], 2 * z, S.buf[0] + S.off[i], z, S.buf[1] + S.off[i]}, b); };
        auto same = [&](int i) { const size_t z = size[i / NE]; return !memcmp(S.buf[0] + S.off[i], &all[at[i]], z) && !memcmp(S.buf[1] + S.off[i], &all[at[i] + z], z); };
        if (later) S.expect(list);
        else { ae::PieceReader::Batch b; for (int i = 0; i < L * NE; ++i) if (S.off[i] >= 0) get(i, b); R.wait(b); }
        // the filler, as the engine's (engine.cuh fill, awaited)
        struct Flight { int i = -1; ae::PieceReader::Batch came; };
        std::deque<Flight> fl(4);
        const auto fly = [&](int i, int64_t o, ae::PieceReader::Batch& b) { const size_t z = size[i / NE]; R.add({0, at[i], 2 * z, S.buf[0] + o, z, S.buf[1] + o}, b); };
        size_t asked = 0, late = 0, flown = 0;
        const auto fill = [&](bool all) {
            for (auto& f : fl) {
                if (f.i >= 0) { if (all) R.wait(f.came); else if (!ae::PieceReader::there(f.came)) continue; if (S.awaited(f.i)) S.came(f.i); f.i = -1; ++flown; }
                while (f.i < 0 && !S.to_come.empty()) {
                    const int i = S.to_come.front();
                    S.to_come.pop_front();
                    if (S.awaited(i)) { f.i = i; fly(i, S.place_of(i), f.came); }
                }
            }
        };
        for (int i = 0; i < L * NE; ++i) if (S.off[i] >= 0 && !same(i)) ++bad;
        printf("%s%s: %zu of %d experts held, %.1f of %.1f MiB\n", direct ? "direct" : "through the page cache", later ? ", filled while they are picked" : "", n, L * NE, S.held() / 1048576.0, budget / 1048576.0);
        if (S.held() > budget) ++bad;
        // an expert leaves for a card while the picks go on and another comes back from it (the engine's Follower): the one that
        // leaves is held, its place still read, the other is written to a place lent meanwhile
        S.spare(3);
        struct Move { int a = -1, b = -1; int64_t to = -1; };
        std::deque<Move> moves;
        size_t moved = 0, dropped = 0;
        const auto move = [&](int t) {
            for (auto m = moves.begin(); m != moves.end();) {
                if (r() % 3) { ++m; continue; }
                if (S.off[m->a] < 0 || !same(m->a)) ++bad;             // held: as it was, wherever the picks went
                const size_t z = size[m->b / NE];
                if (S.off[m->b] >= 0 || S.awaited(m->b)) {             // picked meanwhile: it has a place of its own
                    S.let_go(m->a); if (m->to >= 0) S.take_lent(m->b / NE, m->to); ++dropped;
                } else {
                    if (m->to >= 0) { memcpy(S.buf[0] + m->to, &all[at[m->b]], z); memcpy(S.buf[1] + m->to, &all[at[m->b] + z], z); }
                    S.trade(m->a, m->b, m->to);
                    if (S.off[m->a] >= 0 || (m->to >= 0 && !same(m->b))) ++bad;
                    ++moved;
                }
                m = moves.erase(m);
            }
            const int l = t % L;
            int a = -1, b = -1;
            for (int k = 0; k < 20 && (a < 0 || b < 0); ++k) {
                const int i = l * NE + (int) (r() % NE);
                bool busy = false;
                for (auto& m : moves) busy |= m.a == i || m.b == i;
                if (busy) continue;
                if (S.off[i] >= 0) a = i; else if (!S.awaited(i)) b = i;
            }
            if (a >= 0 && b >= 0 && moves.size() < 6) { S.hold(a); moves.push_back({a, b, S.lend(l)}); }
        };
        // picks: a few experts often, the others now and then
        for (int t = 0; t < 3000; ++t) {
            if (t == 1000) printf("  given back %.1f MiB, ", S.give_back(9 << 20) / 1048576.0);
            if (later && t % 5 == 0) fill(false);
            if (later && t == 20) {
                const size_t before = S.left, off = S.call_off(3 << 20);
                printf("  %zu experts there, %.1f MiB to come, called off %.1f MiB, ", flown, before / 1048576.0, off / 1048576.0);
                if (before != S.left + off) ++bad;
                for (int i = 0; i < L * NE; ++i) if (S.awaited(i)) {   // each one still to come is on the list or on its way
                    bool on = std::find(S.to_come.begin(), S.to_come.end(), i) != S.to_come.end();
                    for (auto& f : fl) on |= f.i == i;
                    if (!on) ++bad;
                }
            }
            if (later && t % 7 == 0 && t < 300) {   // a card takes one and gives another of the same layer
                const int l = t % L;
                int a = -1, b = -1;
                for (int k = 0; k < 40 && (a < 0 || b < 0); ++k) { const int i = l * NE + (int) (r() % NE); bool on = false; for (auto& f : fl) on |= f.i == i; if (on) continue; if (S.off[i] >= 0 || S.awaited(i)) a = i; else b = i; }
                if (a >= 0 && b >= 0) { const bool was = S.off[a] >= 0; S.swap(a, b); if (was) { ae::PieceReader::Batch x; get(b, x); R.wait(x); } else if (!S.awaited(b)) ++bad; if (S.off[a] >= 0 || S.awaited(a)) ++bad; }
            }
            if (t == 2000) printf("taken again %.1f MiB\n", S.take_back(9 << 20) / 1048576.0);
            if (t % 3 == 0 && t >= 300) move(t);
            const int l = t % L;
            S.begin();
            S.tick(1);
            std::vector<int> pk, miss;
            for (int k = 0; k < 10; ++k) { const int e = r() % 4 ? r() % 16 : r() % NE; const int i = l * NE + e; if (std::find(pk.begin(), pk.end(), i) == pk.end()) pk.push_back(i); }
            for (int i : pk) S.touch(i, 1.f);
            ae::PieceReader::Batch b;
            for (int i : pk) if (S.off[i] < 0) {
                if (S.awaited(i)) {
                    S.came(i);
                    Flight* on = nullptr;
                    for (auto& f : fl) if (f.i == i) on = &f;
                    if (on) { R.hurry(on->came); b.also.push_back(&on->came); ++late; } else { get(i, b); ++asked; }
                    continue;
                }
                if (S.take(i) < 0) { ++bad; continue; } get(i, b); }
            R.wait(b);
            for (int i : pk) if (S.off[i] < 0 || !same(i)) ++bad;
        }
        if (later) {
            while (!S.to_come.empty()) fill(true);
            fill(true);
            if (S.left != 0) ++bad;
            for (int i = 0; i < L * NE; ++i) if (S.off[i] >= 0 ? !same(i) : S.awaited(i)) ++bad;
            printf("  %zu came by themselves, %zu were picked before, %zu of them on their way\n", flown, asked + late, late);
        }
        for (auto& m : moves) { S.let_go(m.a); if (m.to >= 0) S.take_lent(m.b / NE, m.to); }
        printf("  %zu left for a card while another came, %zu given up\n", moved, dropped);
        if (!moved) ++bad;
        std::vector<int64_t> used;                      // no place has two owners
        for (int64_t o : S.off) if (o >= 0) used.push_back(o);
        std::sort(used.begin(), used.end());
        if (std::adjacent_find(used.begin(), used.end()) != used.end()) ++bad;
        if (R.failed()) ++bad;
        printf("  3000 calls: %.1f%% of the picks were there\n", 100.0 * (S.hits) / (S.hits + S.misses));
        for (int p = 0; p < 2; ++p) munmap(S.buf[p], S.space());
    }
    remove(path.c_str());
    printf(bad ? "%d WRONG\n" : "all as in the file\n", bad);
    return bad != 0;
}
