// The engine's tokenizer alone: lines of JSON strings in, their token ids out (tests/tokenizer_cmp.py compares them with
// llama.cpp's).  g++ -std=c++17 -O2 -Isrc -o DIR/tokenizer_cmp tests/tokenizer_cmp.cpp src/tokenizer.cpp src/gguf.cpp
#include "gguf.h"
#include "json.h"
#include "tokenizer.h"
#include <iostream>
int main(int c, char** v) {
    if (c < 2) return 2;
    ae::Model m(v[1]);
    ae::Tokenizer t(m);
    for (std::string line; std::getline(std::cin, line);) {
        js::Value x;
        if (!js::parse(line, x)) return 1;
        for (int id : t.encode(x.s)) std::cout << id << ' ';
        std::cout << '\n';
    }
}
