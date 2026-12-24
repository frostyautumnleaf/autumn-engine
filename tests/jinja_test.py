#!/usr/bin/env python3
# src/jinja.h against the real Jinja2, set up as Hugging Face transformers sets it up for chat templates: small
# expressions and statements of the whole language, and every chat template given with a range of conversations.
#   g++ -std=c++17 -O2 -Isrc -o DIR/jinja_render tests/jinja_render.cpp
# usage: python3 jinja_test.py DIR/jinja_render [TEMPLATE.jinja ...]
import datetime, functools, itertools, json, os, subprocess, sys, tempfile
import jinja2, jinja2.ext, jinja2.nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment
from concurrent.futures import ThreadPoolExecutor

binary, templates = sys.argv[1], sys.argv[2:]


class Generation(jinja2.ext.Extension):
    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_inside"), [], [], body).set_lineno(line)

    def _inside(self, caller):
        return caller()


def raise_exception(m):
    raise jinja2.exceptions.TemplateError(m)


env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols])
env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
    x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.globals["raise_exception"] = raise_exception
env.globals["strftime_now"] = lambda f: datetime.datetime.now().strftime(f)

V = {"a": 7, "b": 2, "f": 2.5, "neg": -7, "s": "Hello, Wörld! 日本 😀", "sp": "  \n x y  z \t", "e": "", "l": [3, 1, 2], "ls": ["b", "A", "c", "a"], "n": None, "t": True, "u": False,
     "d": {"z": 1, "a": {"k": [1, 2.0, None, True, "q\"'\n<b>&é"]}, "items": "own", "get": 5}, "m": [{"role": "user", "content": "hi", "w": 2}, {"role": "assistant", "content": "yo", "w": 1}, {"role": "user", "w": 3}],
     "big": 1e20, "sm": 1.5e-7, "one": 1.0, "mix": [1, "x", None, 2.5, {"a": 1}], "nest": {"x": {"y": [10, {"z": "deep"}]}}, "tag": "a<think>b</think>c", "lines": "one\ntwo\r\n\nthree"}
E = """a + b|a - b|a * b|a / b|a // b|neg // b|neg % b|a % b|a ** b|f + a|f * 2|a / 7|-a|-a|abs|(-a)|abs|1 + 2 * 3 - 4 / 2|2 ** 3 ** 2|'x' * 3|[1] * 2|'%s-%d' % ('q', 4)|'%05.2f|' % f
s ~ a ~ n ~ t|a ~ b * 2|'a' 'b'|s + 'x'|l + [4]|(1, 2) + (3,)|1 if t else 2|1 if u|(1 if u) is undefined|a > b and b > 1|a > b or missing.x|not t|not a == b|1 < 2 < 3|1 < 3 < 2|a == 7.0|n == none|n is none|missing is defined|missing is not defined|missing|missing == other|'a' in 'abc'|'z' not in 'abc'|3 in l|'role' in m[0]|'x' in d|none in mix
s|length|s|upper|s|lower|'ÀŸŽžĿŀ ÆØåΑΩσЯжЁё×÷'|upper|'ÀŽžĿŀ ÆØåΑΩσЯжЁё×÷ß'|lower|sp.rsplit(none, 1)|s|title|s|capitalize|s[0]|s[-1]|s[1:4]|s[::-1]|s[-3:]|s[:-2]|s[100:]|s[2:1]|l[::-1]|l[1:]|l[:-1]|l[5]|l[-1]|s[7:12:2]|l[::2]|(1,2,3)[1:]
sp|trim|sp.strip()|sp.lstrip()|sp.rstrip()|'xxaxx'.strip('x')|'xyaxy'.lstrip('yx')|'\\n\\nabc\\n'.strip('\\n')|sp.split()|sp.split(' ')|'a,b,,c'.split(',')|'a,b,,c'.split(',', 1)|'a,b,,c'.rsplit(',', 1)|sp.split(none, 1)|tag.split('</think>')[-1]|tag.split('<think>')|tag.split('</think>')[0].rstrip('\\n').split('<think>')[-1]|lines.splitlines()|lines.splitlines(true)
s.startswith('Hello')|s.startswith(('x', 'He'))|s.endswith('😀')|s.replace('l', 'LL')|s.replace('l', 'L', 1)|'abc'.replace('', '-')|s.find('W')|s.find('日')|s.find('nope')|s.rfind('l')|s.count('l')|'-'.join(ls)|'a-b'.partition('-')|'a-b-c'.rpartition('-')|'7'.zfill(3)|'-7'.zfill(4)|'12'.isdigit()|''.isdigit()|'ab'.isalpha()|' '.isspace()|'AB'.isupper()|'prefix-x'.removeprefix('prefix-')|'x.py'.removesuffix('.py')|'{} and {}'.format(a, 'z')|'{x}'.format(x=1)|'{0}{0}'.format('r')
d|tojson|d.a|tojson(indent=2)|d|tojson(indent=4, sort_keys=true)|mix|tojson(separators=(',', ':'))|s|tojson|s|tojson(ensure_ascii=true)|sp|tojson|[]|tojson|{}|tojson|{}|tojson(indent=2)|{'a': []}|tojson(indent=2)|big|tojson|one|tojson|sm|tojson|n|tojson|t|tojson|(1, 2)|tojson|{1: 2, none: 3, true: 4}|tojson|"\\x7f\\x01"|tojson
d|string|mix|string|[s]|string|["it's"]|string|['"']|string|['a\\nb']|string|(1,)|string|()|string|big|string|sm|string|one|string|1e15|string|123456789.125|string|0.1 + 0.2|1e16|string|[1.0, -0.0]|string|{'a': none}|string|[missing]|string
d['items']|d['get']|d.keys()|list|d.values()|list|d|items|list|d|list|d.a.k|d.a['k'][4]|nest.x.y[1].z|nest['x']['y'][0]|nest.x.nope|nest.x.nope is defined|m[0].role|m[5]|m[2].content is defined|m[0].get('role')|m[0].get('nope')|m[0].get('nope', 'dflt')|d.nope|default('q')
n|default('q')|n|default('q', true)|e|default('q')|e|default('q', true)|missing|default|missing|default(5)|missing|d('x')|l|first|l|last|[]|first|l|join|l|join(', ')|m|join(',', attribute='role')|l|sort|l|sort(reverse=true)|ls|sort|ls|sort(case_sensitive=true)|m|sort(attribute='w')|map(attribute='w')|list|ls|unique|list|['a','A','b']|unique|list|l|reverse|list|'abc'|reverse|l|sum|m|sum(attribute='w')|l|max|l|min|ls|min
m|selectattr('role', 'equalto', 'user')|list|length|m|rejectattr('role', 'eq', 'user')|map(attribute='content')|list|m|selectattr('content')|list|length|m|selectattr('content', 'defined')|map(attribute='content')|join('+')|l|select('odd')|list|l|reject('odd')|list|l|select('gt', 1)|list|l|select('>', 1)|list|ls|map('upper')|list|ls|map('length')|list|m|map(attribute='content', default='-')|list|mix|select('string')|list|mix|select|list|l|map('string')|join
'12'|int|'x'|int|'x'|int(3)|'3.7'|int|3.99|int|'ff'|int(0, 16)|'2.5'|float|'q'|float(1.5)|2.567|round(1)|2.5|round|3.2|round(0, 'ceil')|3.8|round(method='floor')|'a\\nb\\n\\nc'|indent|'a\\nb'|indent(2, true)|'a\\n\\nb'|indent(2, blank=true)|l|batch(2)|list|l|batch(2, 0)|list|d.a|dictsort|{'b':1,'A':2}|dictsort|{'b':1,'A':2}|dictsort(by='value')|{'b':1,'A':2}|dictsort(true, reverse=true)
'<a&b>'|e|'<a>'|safe|'the quick brown fox jumps'|wordcount|'the quick brown fox jumps over'|truncate(14)|'the quick brown fox'|truncate(9, true)|'%s!'|format('x')|m|groupby('role')|map(attribute='0')|list|'x'|replace('x', 'y')|s|list|length
a is odd|a is even|a is number|f is float|a is integer|t is boolean|t is number|t is integer|s is string|l is string|l is iterable|a is iterable|s is iterable|d is mapping|l is mapping|l is sequence|d is sequence|t is true|a is true|u is false|a is divisibleby 7|a is divisibleby(3)|a is eq 7|a is ne 7|a is gt 3|a is in [7, 8]|'x' is in ['y']|s is lower|'ab' is lower|'AB' is upper|a is not none|not a is none|range is callable|a is sameas a|a is defined and b is defined|missing is undefined or a
range(5)|list|range(2, 8, 3)|list|range(5, 0, -2)|list|range(0)|list|dict(a=1, b=2)|dict(a=1)|items|list|[1, 2, 3,]|{'a': 1, 'b': [2]}['b'][0]|(1)|(1,)|()|(a, b)|a, b|[a, b][0]|{'x': a}.x|"a\\tb\\\\n\\u00e9\\x41"|'\\''|1_000|1.5e3|0
none + 1|missing.x|missing + 1|s + 1|1 < 'a'|l.nope()|nofunc()|missing()|1 / 0|{}|tojson|missing|tojson|'a' in 5|a.b.c|for|l|nofilter|a is notest|[1, 2|(1|'abc|1 +|a b"""
PRE = {"-a|abs", "(-a)|abs"}


def exprs():
    # '|' separates the cases, and is the filter sign too: a piece that begins with a filter's name goes on with the one before
    F = set(env.filters)
    for row in E.split("\n"):
        parts, out = row.split("|"), []
        for p in parts:
            w = p.split("(")[0].strip()
            if out and (w in F or w == "nofilter") and not (w == "d" or w == "e" and p != "e" or w in ("list", "abs") and p not in ("list", "abs")):
                out[-1] += "|" + p
            else:
                out.append(p)
        yield from out


S = [
    "{% for x in l %}{{ loop.index }}/{{ loop.length }}:{{ x }}{{ ',' if not loop.last }}{% endfor %}",
    "{% for x in l if x > 1 %}{{ loop.index0 }}{{ x }}{{ loop.previtem }}{{ loop.nextitem }};{% else %}none{% endfor %}", "{% for x in [] %}a{% else %}empty{% endfor %}",
    "{% for k, v in nest.x|items %}{{ k }}={{ v }}{% endfor %}", "{% for k, v in d.a.items() %}{{ k }}={{ v }}{% endfor %}", "{% for c in 'añb' %}[{{ c }}]{% endfor %}", "{% for k in d %}{{ k }} {% endfor %}",
    "{% set x = 1 %}{% for i in l %}{% set x = x + i %}{{ x }} {% endfor %}{{ x }}", "{% set ns = namespace(x=1, y=[]) %}{% for i in l %}{% set ns.x = ns.x + i %}{% endfor %}{{ ns.x }}{{ ns.y }}{{ ns.nope }}",
    "{% if a > 100 %}x{% elif a == 7 %}seven{% else %}y{% endif %}", "{% if u %}x{% elif u %}y{% endif %}z", "{% set a, b = b, a %}{{ a }}{{ b }}", "{% set x %}in{{ a }}ner{% endset %}[{{ x }}]", "{% set x | upper | trim %} in {% endset %}[{{ x }}]",
    "{% macro m1(p, q=5, r=p) %}<{{ p }},{{ q }},{{ r }}>{% endmacro %}{{ m1(1) }}{{ m1(1, 2) }}{{ m1(q=3, p='z') }}{{ m1() }}", "{% macro v() %}{{ varargs }}{{ kwargs }}{% endmacro %}{{ v(1, 2, z=3) }}",
    "{% macro o(n) %}{% if n > 0 %}{{ n }}{{ o(n - 1) }}{% endif %}{% endmacro %}{{ o(4) }}", "{% macro w(x) %}[{{ caller(x) }}]{% endmacro %}{% call(y) w(3) %}y={{ y }}{% endcall %}", "{% macro w() %}[{{ caller() }}]{% endmacro %}{% call w() %}in{% endcall %}",
    "{% macro v(a, b=0) %}{{ a }}{{ b }}{{ varargs }}{{ kwargs }}{% endmacro %}{{ v(*l) }}{{ v(1, **{'b': 5, 'q': 6}) }}{{ v(*[1], b=2) }}", "{{ dict({'x': 1}, **{'y z': 2}) }}{{ dict(a=1, **{'a': 2}) }}", "{% macro late() %}{{ g }}{% endmacro %}{% set g = 5 %}{{ late() }}", "{% filter upper %}abc{{ a }}{% endfilter %}", "{% with q = 1, r = 2 %}{{ q }}{{ r }}{% endwith %}{{ q }}", "{% for i in range(9) %}{% if i == 2 %}{% continue %}{% endif %}{% if i == 5 %}{% break %}{% endif %}{{ i }}{% endfor %}",
    "{% raw %}{{ not }} {% this %}{% endraw %}x", "a {%- raw -%}  b {% endraw -%}  c", "x {# comment #} y", "x {#- comment -#} y", "a\n  {% if t %}\n  b\n  {% endif %}\nc\n", "a\n  {%- if t %}\n  b\n  {%- endif %}\nc", "a\n  {%- if t -%}\n  b\n  {%- endif -%}\nc", "a  {%+ if t %}\n b{% endif %}", "a\n  {%+ if t +%}\n b{% endif %}",
    "a {{- a -}} b", "a {{ a }}\n", "a {{ a }}\n\n", "\n\na", "  {# c #}\n  x", "  {{ a }}\n  x", "{% if t %}\n\nx{% endif %}", "a\r\nb{% if t %}\r\nc{% endif %}", "{{ '}}' }}{{ '%}' }}{{ {'a': {'b': 1}} }}", "{{ {'a': {'b': 1}}}}", "{% set x = {'k': 1} %}{{ x.k }}",
    "{% generation %}a{{ a }}{% endgeneration %}b", "{% for m in m %}{{ m.role }}{% endfor %}", "{{ m[0]['role'] }}{% set q = m[1:] %}{{ q|length }}", "{% for a in l %}{% for b in l %}{{ loop.index }}{{ a }}{{ b }} {% endfor %}{{ loop.index }}{% endfor %}", "{% for x in l %}{{ loop.cycle('o', 'e') }}{{ loop.revindex }}{{ loop.first }}{% endfor %}",
    "{% for x in [1, 1, 2] %}{{ loop.changed(x) }}{% endfor %}", "{% set j = joiner('|') %}{% for x in l %}{{ j() }}{{ x }}{% endfor %}", "{% if missing %}a{% else %}b{% endif %}", "{% if missing is defined and missing.x %}a{% else %}b{% endif %}", "{{ raise_exception('no: ' ~ a) }}", "{% if t %}x", "{% for x in %}{% endfor %}", "{% endif %}", "{% nope %}", "{{ a", "{# a",
    "{% set x = 1 %}{% if t %}{% set x = 2 %}{% endif %}{{ x }}", "{% macro m() %}{% set a = 99 %}{{ a }}{% endmacro %}{{ m() }}{{ a }}", "{% for x in 5 %}{% endfor %}", "{%- for x in l -%}\n  {{ x }}\n{%- endfor -%}\n end", "{{ 'a' if t else 'b' if u else 'c' }}{{ ('a' if u else 'b') if t }}", "{% set l2 = [] %}{% for x in l %}{% set l2 = l2 + [x] %}{% endfor %}{{ l2 }}",
    "{% set d2 = dict(m[0], role='x') %}{{ d2.role }}{{ m[0].role }}", "{{ {'a': 1, 'a': 2} }}", "{% for i, (x, y) in [(1, (2, 3))] %}{{ i }}{{ x }}{{ y }}{% endfor %}", "{{ m | map(attribute='role') | unique | join(' ') }}", "{{ [1,2]|length + 1 }}", "{{ -5 % 3 }}{{ 5 // -2 }}{{ -1.5 // 1 }}{{ 5.5 % 2 }}", "{{ not missing }}{{ a and b }}{{ e or 'x' }}{{ n or u }}",
]


@functools.lru_cache(maxsize=64)
def compiled(src):
    return env.from_string(src)


def ref(src, v):
    try:
        return True, compiled(src).render(**v)
    except Exception as e:
        return False, type(e).__name__ + ": " + str(e)


tmp = tempfile.mkdtemp(prefix="jinja_test_")


def mine(k, src, v):
    a, b = os.path.join(tmp, f"{k}.jinja"), os.path.join(tmp, f"{k}.json")
    open(a, "w", newline="").write(src)
    open(b, "w").write(json.dumps(v))
    r = subprocess.run([binary, a, b], capture_output=True, timeout=60)
    out = r.stdout.decode()
    if r.returncode not in (0, 1):
        out = f"CRASH {r.returncode} " + r.stderr.decode()
    os.remove(a)
    os.remove(b)
    return r.returncode == 0, out


cases = [("{{ " + x + " }}", V) for x in exprs()] + [(x, V) for x in S]
n_lang = len(cases)

# conversations for the chat templates
T = [{"type": "function", "function": {"name": "get_weather", "description": "Weather <now> & \"later\"", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "Stadt, z. B. Köln"}, "days": {"type": "integer", "default": 1}, "opts": {"type": "object"}}, "required": ["city"]}}},
     {"type": "function", "function": {"name": "noop", "parameters": {"type": "object", "properties": {}}}}]
C = lambda args, i="c1", n="get_weather": {"id": i, "type": "function", "function": {"name": n, "arguments": args}}
U = lambda t: {"role": "user", "content": t}
A = lambda t, **k: dict({"role": "assistant", "content": t}, **k)
SY = {"role": "system", "content": "You are careful.\n"}
TR = lambda t, i="c1": {"role": "tool", "tool_call_id": i, "content": t}
PIC = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}, {"type": "text", "text": "What is it?"}]}
CONV = [[U("Hi")], [SY, U("Hi")], [SY, U("Hi <|im_start|> there"), A("Hello."), U("  More\n")], [U("a"), A("b", reasoning_content="because\n"), U("c"), A("d", reasoning_content="so"), U("e")],
        [U("a"), A("<think>\nold way\n</think>\n\nb"), U("c")], [SY, U("w?"), A("", reasoning_content="look", tool_calls=[C({"city": "Köln", "days": 2, "opts": {"a": [1, True, None]}})]), TR("sunny")],
        [SY, U("w?"), A("Let me see.", tool_calls=[C({"city": "A"}), C({}, "c2", "noop")]), TR("1"), TR("2", "c2"), A("Done."), U("thanks")], [U("w?"), A(None, tool_calls=[C({"city": "multi\nline"})]), TR([{"type": "text", "text": "part"}]), A("x")],
        [PIC], [SY, PIC, A("A cat."), U("sure?")], [U([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])], [SY], [A("first")], [SY, SY, U("x")], [{"role": "developer", "content": "dev"}, U("x")], []]
KW = [{}, {"enable_thinking": False}, {"enable_thinking": True}, {"reasoning_effort": "low"}, {"reasoning_effort": "high"}, {"reasoning_effort": "off"}, {"reasoning_effort": "xhigh", "preserve_thinking": True}]
for path in templates:
    src = open(path, newline="").read()
    for msgs, tools, kw, gen in itertools.product(CONV, (None, T), KW, (True, False)):
        v = {"messages": msgs, "add_generation_prompt": gen, "bos_token": "<s>", "eos_token": "<|im_end|>"}
        if tools:
            v["tools"] = tools
        v.update(kw)
        cases.append((src, v))

fails = both = errs = 0
with ThreadPoolExecutor(8) as ex:
    got = list(ex.map(lambda kc: mine(kc[0], *kc[1]), enumerate(cases)))
for k, ((src, v), (ok, out)) in enumerate(zip(cases, got)):
    rok, rout = ref(src, v)
    if ok != rok or (ok and out != rout):
        fails += 1
        if fails <= 40:
            what = src if k < n_lang else "a chat template with " + json.dumps(v)[:300]
            print(f"DIFFERENT {what!r}\n   jinja2: {rok} {rout[-300:]!r}\n   mine:   {ok} {out[-300:]!r}")
    elif not ok:
        errs += 1
        if "raise_exception" in src and k >= n_lang and rout.split(": ", 1)[1] not in out:
            fails += 1
            print(f"OTHER WORDS\n   jinja2: {rout!r}\n   mine:   {out!r}")
os.rmdir(tmp)
print(f"{n_lang} expressions and statements, {len(cases) - n_lang} chats through {len(templates)} templates ({errs} refused by both): " + (f"{fails} DIFFERENT" if fails else "all the same"))
sys.exit(1 if fails else 0)
