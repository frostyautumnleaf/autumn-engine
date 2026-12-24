#include "jinja.h"
#include <fstream>
#include <iostream>
#include <sstream>
int main(int c, char** v) {   // jt TEMPLATE VARS.json: the text; --own: with the template's words in [[ ]]
    auto rd = [](const char* p) { std::ifstream f(p); std::stringstream s; s << f.rdbuf(); return s.str(); };
    try {
        jinja::Template t(rd(v[1]));
        js::Value x;
        if (!js::parse(rd(v[2]), x)) { std::cerr << "bad json\n"; return 2; }
        std::cout << t.render(x).s;
    } catch (const jinja::Error& e) { std::cout << "ERROR " << e.what(); return 1; }
}
