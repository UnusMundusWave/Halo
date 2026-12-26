# Author: UnusMundusWave
#
# Halo — weights: reads the tensors of a GGUF file, or of its parts, as 32-bit numbers. Rows and experts can be read alone.
import glob, os, re, struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np

KIND = {0: (1, 4), 1: (1, 2), 7: (32, 24), 8: (32, 34), 12: (256, 144), 13: (256, 176), 20: (32, 18), 30: (1, 2)}  # values and bytes of a block
PIECE, pool = 1 << 21, ThreadPoolExecutor(16)
CURVE = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
half = lambda b: np.frombuffer(b.tobytes(), "<f2").astype(np.float32).reshape(b.shape[0], -1)


def levels(b):
    """The eight steps and eight offsets, 6 bits each, of blocks of 256 values."""
    a, m, h = b[:, 0:4], b[:, 4:8], b[:, 8:12]
    return np.concatenate([a & 63, (h & 15) | (a >> 6 << 4)], 1).astype(np.float32), np.concatenate([m & 63, (h >> 4) | (m >> 6 << 4)], 1).astype(np.float32)


def decode(raw, kind):
    if kind == 0: return np.frombuffer(raw.tobytes(), "<f4")
    if kind == 1: return np.frombuffer(raw.tobytes(), "<f2").astype(np.float32)
    if kind == 30: return (np.frombuffer(raw.tobytes(), "<u2").astype(np.uint32) << 16).view(np.float32)
    b = np.ascontiguousarray(raw).reshape(-1, KIND[kind][1])
    if kind == 8: return (half(b[:, :2]) * b[:, 2:].view(np.int8)).ravel()
    if kind == 20: q = b[:, 2:]; return (half(b[:, :2]) * CURVE[np.stack([q & 15, q >> 4], 2).reshape(len(b), 32)]).ravel()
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
