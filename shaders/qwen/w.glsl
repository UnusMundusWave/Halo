// Weights as the file holds them, laid out by tiles of 64 rows (one per lane) and blocks of columns: see `packRaw` in Quant.cppm.
layout(constant_id = 0) const uint FMT = 8; // numbers of ggml: 0 F32, 7 Q5_1, 8 Q8_0, 12 Q4_K, 13 Q5_K, 30 BF16
layout(constant_id = 1) const uint C = 2560; // columns
#ifndef NT
#define NT 1 // tokens per group
#endif
const uint PER = FMT == 8 ? 128 : FMT == 12 || FMT == 13 ? 256 : 64;                             // columns of a block
const uint SIZE = FMT == 8 || FMT == 12 ? 9 : FMT == 13 ? 11 : FMT == 7 ? 3 : FMT == 30 ? 8 : 16; // its length, in uvec4
const uint ROW = (C + PER - 1) / PER * SIZE;
const bool SHIFTED = FMT == 7 || FMT == 12 || FMT == 13;
vec4 bytes(uint w) { return vec4(w & 255u, w >> 8 & 255u, w >> 16 & 255u, w >> 24) - 128; }
vec4 low(uint w) { return vec4(w & 15u, w >> 8 & 15u, w >> 16 & 15u, w >> 24 & 15u); }
vec4 fifth(uint h, uint s) { h >>= s; return vec4(h & 1u, h >> 8 & 1u, h >> 16 & 1u, h >> 24 & 1u) * 16; }
vec4 fifth1(uint h, uint s) { h >>= s; return vec4(h & 1u, h >> 1 & 1u, h >> 2 & 1u, h >> 3 & 1u) * 16; }
vec4 pair(uint a, uint b) { return uintBitsToFloat(uvec4(a << 16, a & 0xFFFF0000u, b << 16, b & 0xFFFF0000u)); }
/// Step and offset of the j-th group of 32 columns, 6 bits each.
vec2 steps(uvec4 h, uint j) {
    const uint s = (j & 3) * 8; const vec2 d = unpackHalf2x16(h.x); uint a, m;
    if (j < 4) { a = h.y >> s & 63u; m = h.z >> s & 63u; } else { const uint e = h.w >> s; a = (e & 15u) | (h.y >> s >> 6 & 3u) << 4; m = (e >> 4 & 15u) | (h.z >> s >> 6 & 3u) << 4; }
    return d * vec2(a, -float(m));
}
/// Product of the row whose first block is at `at` with the vectors that start at x[xi[t]].
float[NT] product(W4 w, uint at, V4 x, uint xi[NT]) {
    float acc[NT]; [[unroll]] for (uint t = 0; t < NT; t++) acc[t] = 0;
    uvec4 h = uvec4(0), hi[2]; hi[0] = hi[1] = uvec4(0);
    for (uint b = 0; b < C; b += 256) {
        vec4 xb[NT]; [[unroll]] for (uint t = 0; t < NT; t++) xb[t] = b / 4 + LANE < C / 4 ? x.v[xi[t] + b / 4 + LANE] : vec4(0);
        [[unroll]] for (uint q = 0; q < 4; q++) if (b + q * 64 < C) {
            const uint k = at + (b + q * 64) / PER * SIZE * 64; uvec4 a[16];
            if (FMT == 8) { if ((q & 1) == 0) h = w.v[k]; [[unroll]] for (uint i = 0; i < 4; i++) a[i] = w.v[k + (1 + (q & 1) * 4 + i) * 64]; }
            else if (FMT == 12) { if (q == 0) h = w.v[k]; [[unroll]] for (uint i = 0; i < 2; i++) a[i] = w.v[k + (1 + q * 2 + i) * 64]; }
            else if (FMT == 13) { if (q == 0) { h = w.v[k]; hi[0] = w.v[k + 64]; hi[1] = w.v[k + 128]; } [[unroll]] for (uint i = 0; i < 2; i++) a[i] = w.v[k + (3 + q * 2 + i) * 64]; }
            else if (FMT == 7) { h = w.v[k]; [[unroll]] for (uint i = 0; i < 2; i++) a[i] = w.v[k + (1 + i) * 64]; }
            else [[unroll]] for (uint i = 0; i < SIZE; i++) a[i] = w.v[k + i * 64];
            [[unroll]] for (uint f = 0; f < 2; f++) {
                float part[NT], sum[NT]; [[unroll]] for (uint t = 0; t < NT; t++) { part[t] = 0; sum[t] = 0; }
                [[unroll]] for (uint c = 0; c < 8; c++) {
                    const uint i = f * 8 + c; vec4 d;
                    if (FMT == 8) d = bytes(a[i / 4][i % 4]);
                    else if (FMT == 12 || FMT == 13) { d = low(a[c / 4][c % 4] >> f * 4); if (FMT == 13) d += fifth(hi[c / 4][c % 4], q * 2 + f); }
                    else if (FMT == 7) d = low(a[f][c % 4] >> c / 4 * 4) + fifth1(h[f * 2 + 1], c * 4);
                    else if (FMT == 30) d = pair(a[i / 2][i % 2 * 2], a[i / 2][i % 2 * 2 + 1]);
                    else d = uintBitsToFloat(a[i]);
                    [[unroll]] for (uint t = 0; t < NT; t++) { const vec4 v = subgroupBroadcast(xb[t], q * 16 + i); part[t] += dot(d, v); if (SHIFTED) sum[t] += v.x + v.y + v.z + v.w; }
                }
                vec2 s = vec2(1, 0);
                if (FMT == 8) { const uint j = (q & 1) * 2 + f; s.x = unpackHalf2x16(h[j / 2])[j % 2]; }
                else if (FMT == 12 || FMT == 13) s = steps(h, q * 2 + f);
                else if (FMT == 7) s = unpackHalf2x16(h[f * 2]);
                [[unroll]] for (uint t = 0; t < NT; t++) acc[t] += part[t] * s.x + (SHIFTED ? sum[t] * s.y : 0);
            }
        }
    }
    return acc;
}
