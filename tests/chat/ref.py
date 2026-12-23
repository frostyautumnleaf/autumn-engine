# the reference prompt: the GGUF's own chat template rendered as Hugging Face's apply_chat_template does
# usage: python3 ref.py TEMPLATE.jinja REQUEST.json qwen4|qwen38
import json, sys
import jinja2
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

class Generation(Extension):
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)

def raise_exception(m): raise ValueError(m)
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols])
env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.globals["raise_exception"] = raise_exception
tmpl = env.from_string(open(sys.argv[1]).read())
req = json.load(open(sys.argv[2]))
fmt = sys.argv[3]
msgs = req["messages"]
for m in msgs:
    for tc in m.get("tool_calls") or []:
        f = tc.get("function", tc)
        if isinstance(f.get("arguments"), str): f["arguments"] = json.loads(f["arguments"])
kw = dict(req.get("chat_template_kwargs", {}))
for k in ("enable_thinking", "reasoning_effort"):
    if k in req: kw[k] = req[k]
# the server's default effort is high; Qwen3.8's template calls it xhigh
eff = kw.get("reasoning_effort")
if fmt == "qwen38" and eff == "high": kw["reasoning_effort"] = "xhigh"
args = dict(messages=msgs, add_generation_prompt=True, **kw)
if req.get("tools"): args["tools"] = req["tools"]
sys.stdout.write(tmpl.render(**args))
