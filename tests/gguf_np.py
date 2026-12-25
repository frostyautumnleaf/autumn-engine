# A GGUF file for the numpy references: its settings, and its tensors (F32, F16, BF16, Q8_0) as float32 arrays, each made
# when it is asked for.
import mmap, struct
import numpy as np

class Tensors:
    def __init__(self, mm, base, infos):
        self.mm, self.base, self.at = mm, base, {name: (ne, t, o) for name, ne, t, o in infos}
    def __contains__(self, name): return name in self.at
    def __iter__(self): return iter(self.at)
    def __getitem__(self, name):
        ne, t, o = self.at[name]
        n, o = int(np.prod(ne)), self.base + o
        if t == 0: a = np.frombuffer(self.mm, dtype=np.float32, count=n, offset=o)
        elif t == 1: a = np.frombuffer(self.mm, dtype=np.float16, count=n, offset=o).astype(np.float32)
        elif t == 30: a = (np.frombuffer(self.mm, dtype=np.uint16, count=n, offset=o).astype(np.uint32) << 16).view(np.float32)
        elif t == 8:   # blocks of 32: a fp16 scale, then the int8 values
            b = np.frombuffer(self.mm, dtype=np.dtype([("d", "<f2"), ("q", "i1", 32)]), count=n // 32, offset=o)
            a = (b["q"].astype(np.float32) * b["d"].astype(np.float32)[:, None]).ravel()
        else: raise ValueError("%s: type %d is not read here" % (name, t))
        return a.reshape(list(reversed(ne)))

def read_gguf(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    off = 0
    def rd(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, mm, off)
        off += struct.calcsize("<" + fmt)
        return v[0] if len(v) == 1 else v
    def rstr():
        nonlocal off
        n = rd("Q")
        s = bytes(mm[off:off + n]).decode("utf-8", "replace")
        off += n
        return s
    def rval(t):
        if t == 0: return rd("B")
        if t == 1: return rd("b")
        if t == 2: return rd("H")
        if t == 3: return rd("h")
        if t == 4: return rd("I")
        if t == 5: return rd("i")
        if t == 6: return rd("f")
        if t == 7: return rd("B") != 0
        if t == 8: return rstr()
        if t == 9:
            et = rd("I"); n = rd("Q")
            return [rval(et) for _ in range(n)]
        if t == 10: return rd("Q")
        if t == 11: return rd("q")
        if t == 12: return rd("d")
        raise ValueError(t)
    assert bytes(mm[0:4]) == b"GGUF"
    off = 4
    ver = rd("I"); nt = rd("Q"); nkv = rd("Q")
    kv = {}
    for _ in range(nkv):
        k = rstr(); t = rd("I"); kv[k] = rval(t)
    infos = []
    for _ in range(nt):
        name = rstr(); nd = rd("I"); ne = [rd("Q") for _ in range(nd)]; t = rd("I"); o = rd("Q")
        infos.append((name, ne, t, o))
    align = kv.get("general.alignment", 32)
    base = (off + align - 1) // align * align
    return kv, Tensors(mm, base, infos)
