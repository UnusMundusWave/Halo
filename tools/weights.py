# Author: UnusMundusWave
#
# Halo — weights: reads the tensors of a GGUF file, or of its parts, as 32-bit numbers. Rows and experts can be read alone.
import glob, os, re, struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np

KIND = {0: (1, 4), 1: (1, 2), 3: (32, 20), 7: (32, 24), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 18: (256, 98), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 30: (1, 2), 42: (64, 18)}  # values and bytes of a block
PIECE, pool = 1 << 21, ThreadPoolExecutor(16)
CURVE = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
GRID = {n: np.array([int(x) for x in v.split(",") if x.strip()], np.uint32) for n, v in re.findall(r"u16 (GRID\w+)\[\d+\] = \{(.*?)\};", open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../src/core/Blocks.cppm"), encoding="utf8").read(), re.S)}  # the codes of ggml
half = lambda b: np.frombuffer(b.tobytes(), "<f2").astype(np.float32).reshape(b.shape[0], -1)


def levels(b):
    """The eight steps and eight offsets, 6 bits each, of blocks of 256 values."""
    a, m, h = b[:, 0:4], b[:, 4:8], b[:, 8:12]
    return np.concatenate([a & 63, (h & 15) | (a >> 6 << 4)], 1).astype(np.float32), np.concatenate([m & 63, (h >> 4) | (m >> 6 << 4)], 1).astype(np.float32)


def grids(b, kind):
    """The three formats that name their weights by groups of 4 or 8: index of the group, its signs, and the scale of 16 columns."""
    n, u = len(b), lambda x: x.astype(np.uint32); d = half(b[:, :2])
    if kind == 18:
        x = b[:, 66:98].copy().view("<u4"); s = x[:, :, None] >> np.arange(0, 28, 7, dtype=np.uint32) & 127; s |= (np.bitwise_count(s) & 1).astype(np.uint32) << 7
        index, signs, scale, table, level, bits = u(b[:, 2:66]), s, (0.5 + (x >> 28)) * 0.5, GRID["GRID3XXS"], np.array([4, 12, 20, 28, 36, 44, 52, 62], np.float32), 3; scale = scale.repeat(2, 1)
    elif kind == 21:
        high = np.unpackbits(b[:, 66:74], axis=1, bitorder="little"); index = u(b[:, 2:66]) | u(high) << 8; signs = b[:, 74:106]; k = np.stack([b[:, 106:110] & 15, b[:, 106:110] >> 4], 2).reshape(n, 8)
        scale, table, level, bits = (1 + 2 * k.astype(np.float32)).repeat(2, 1), GRID["GRID3S"], np.arange(1, 16, 2, dtype=np.float32), 3
    else:
        high = b[:, 66:74, None] >> np.arange(0, 8, 2, dtype=np.uint8) & 3; index = u(b[:, 2:34]) | u(high.reshape(n, 32)) << 8; signs = b[:, 34:66]; k = np.stack([b[:, 74:82] & 15, b[:, 74:82] >> 4], 2).reshape(n, 16)
        scale, table, level, bits = (0.5 + k.astype(np.float32)) * 0.25, GRID["GRID2S"], np.array([8, 25, 43, 0], np.float32), 2
    many = 4 if bits == 3 else 8; v = level[table[index][:, :, None] >> bits * np.arange(many, dtype=np.uint32) & (1 << bits) - 1].reshape(n, 256); minus = np.unpackbits(np.ascontiguousarray(signs).astype(np.uint8).reshape(n, 32), axis=1, bitorder="little")
    return (d * scale.astype(np.float32)).repeat(16, 1) * np.where(minus == 1, -v, v)


def decode(raw, kind):
    if kind == 0: return np.frombuffer(raw.tobytes(), "<f4")
    if kind == 1: return np.frombuffer(raw.tobytes(), "<f2").astype(np.float32)
    if kind == 30: return (np.frombuffer(raw.tobytes(), "<u2").astype(np.uint32) << 16).view(np.float32)
    b = np.ascontiguousarray(raw).reshape(-1, KIND[kind][1])
    if kind == 8: return (half(b[:, :2]) * b[:, 2:].view(np.int8)).ravel()
    if kind == 20: q = b[:, 2:]; return (half(b[:, :2]) * CURVE[np.concatenate([q & 15, q >> 4], 1)]).ravel()
    if kind in (18, 21, 22): return np.concatenate([grids(b[i:i + 16384], kind).ravel() for i in range(0, len(b), 16384)])
    if kind == 42: return (half(b[:, :2]) * ((b[:, 2:, None] >> np.arange(0, 8, 2, dtype=np.uint8) & 3).reshape(len(b), 64).astype(np.float32) - 1)).ravel()
    if kind == 23:
        k = np.stack([b[:, 4:8] & 15, b[:, 4:8] >> 4], 2).reshape(-1, 8).astype(np.int32) | (b[:, 2:4].copy().view("<u2").astype(np.int32) >> np.arange(0, 16, 2) & 3) << 4; q = b[:, 8:].reshape(-1, 8, 16)
        return ((half(b[:, :2]) * (k - 32).astype(np.float32))[:, :, None] * CURVE[np.concatenate([q & 15, q >> 4], 2)]).ravel()
    if kind == 14:
        lo = b[:, :128].reshape(-1, 2, 2, 32); hi = b[:, 128:192].reshape(-1, 2, 1, 32); v = np.concatenate([lo & 15, lo >> 4], 2) | (hi >> np.arange(0, 8, 2, dtype=np.uint8)[:, None] & 3) << 4
        return ((half(b[:, 208:210]) * b[:, 192:208].view(np.int8)).repeat(16, 1) * (v.reshape(-1, 256).astype(np.float32) - 32)).ravel()
    if kind == 3: q = b[:, 4:]; s = half(b[:, :4]); return (s[:, :1] * np.concatenate([q & 15, q >> 4], 1) + s[:, 1:]).ravel()
    if kind == 7:
        q = b[:, 8:]; high = np.unpackbits(b[:, 4:8], axis=1, bitorder="little"); s = half(b[:, :4])
        return (s[:, :1] * (np.concatenate([q & 15, q >> 4], 1) | high << 4) + s[:, 1:]).ravel()
    s = half(b[:, :4]); step, low = levels(b[:, 4:16]); q = b[:, 16 if kind == 12 else 48:].reshape(-1, 4, 32); v = np.concatenate([q & 15, q >> 4], 2)
    if kind == 13: h = b[:, 16:48, None]; v = v | np.concatenate([(h >> 2 * i + k & 1) << 4 for i in range(4) for k in range(2)], 2).transpose(0, 2, 1).reshape(-1, 4, 64)
    return (s[:, :1, None] * step[:, :, None] * v.reshape(-1, 8, 32) - s[:, 1:, None] * low[:, :, None]).ravel()


class File:
    def __init__(self, path):
        m = re.match(r"(.*)-00001-of-(\d+)\.gguf$", path); self.meta, self.at = {}, {}
        for p in sorted(glob.glob(glob.escape(m[1]) + f"-*-of-{m[2]}.gguf")) if m else [path]: self.part(p)

    def part(self, path):
        f = open(path, "rb"); _, _, n, k = struct.unpack("<4sIQQ", f.read(24)); num = lambda t: struct.unpack("<" + t, f.read(struct.calcsize("<" + t)))[0]
        text = lambda: f.read(num("Q")).decode("utf8", "replace")
        def value(t):
            if t == 8: return text()
            if t == 9: e, c = num("I"), num("Q"); return [value(e) for _ in range(c)]
            return num({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])
        for _ in range(k): key = text(); self.meta.setdefault(key, value(num("I")))
        found = []
        for _ in range(n): name = text(); shape = [num("Q") for _ in range(num("I"))]; found.append((name, shape, num("I"), num("Q")))
        a = self.meta.get("general.alignment", 32); start = -(-f.tell() // a) * a; raw = os.open(path, os.O_RDONLY)
        for name, shape, kind, o in found: self.at[name] = (raw, start + o, shape[::-1], kind)

    def __contains__(self, name): return name in self.at

    def get(self, name, index=None):
        """A tensor, or, along its first dimension, the entries of `index`."""
        raw, at, shape, kind = self.at[name]; values, size = KIND[kind]; row = int(np.prod(shape[1:])) // values * size if len(shape) > 1 else int(np.prod(shape)) // values * size
        read = lambda o, n: b"".join(pool.map(lambda k: os.pread(raw, min(PIECE, n - k), at + o + k), range(0, n, PIECE))) if n > PIECE else os.pread(raw, n, at + o); take = lambda o, n: decode(np.frombuffer(read(o, n), np.uint8), kind)
        if index is None: return take(0, row * (shape[0] if len(shape) > 1 else 1)).reshape(shape)
        if isinstance(index, range): return take(row * index.start, row * len(index)).reshape(len(index), *shape[1:])
        return np.stack([take(row * int(i), row).reshape(shape[1:]) for i in index])
