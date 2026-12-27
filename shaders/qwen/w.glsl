// Weights as the file holds them: see `packRaw` in Gguf.cppm.
layout(constant_id = 0) const uint FMT = 8; // numbers of ggml: 0 F32, 7 Q5_1, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 30 BF16; held as codes: 18 IQ3_XXS, 20 IQ4_NL, 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 42 Q2_0
#ifndef HAVE_C
layout(constant_id = 1) const uint C = 2560; // columns
#endif
#ifndef NT
#define NT 1 // tokens per group
#endif
const uint PER = FMT == 8 ? 128 : FMT == 12 || FMT == 13 || FMT == 14 ? 256 : 64;                                 // columns of a block
const uint SIZE = FMT == 8 || FMT == 12 ? 9 : FMT == 13 ? 11 : FMT == 14 ? 14 : FMT == 7 ? 3 : FMT == 30 ? 8 : 16; // its length, in uvec4
const uint CODES = FMT < 18 ? 0 : FMT < 24 ? 1 : FMT == 42 ? 1 : 0;
#define CODED (CODES == 1)
const uint HEAD = FMT == 42 ? (C + 511) / 512 : FMT == 22 ? (C + 2047) / 2048 : FMT == 18 ? (C + 2047) / 2048 + (C + 1023) / 1024 : (C + 255) / 256; // of a row of codes, in uvec4: its scales,
const uint BODY = FMT == 42 ? C / 64 : FMT == 22 ? C / 256 * 5 : FMT == 18 ? C / 256 * 6 : FMT == 21 ? C / 256 * 6 : C / 32;     // then the codes
const uint ROW = CODES * (HEAD + BODY) + (1 - CODES) * ((C + PER - 1) / PER * SIZE);
const uint GRID_ = FMT == 22 ? 1024 : FMT == 21 ? 512 : FMT == 18 ? 256 : 1;
const bool SHIFTED = FMT == 7 || FMT == 12 || FMT == 13;
#define HALVES (FMT == 14 || FMT == 22) // a scale for 16 columns, not 32
shared uint pairs[256]; // the two levels of a byte of codes, over 64
#ifdef GRID
shared uint grid[GRID_]; // the codes of 8 or 4 weights that a file names together
#endif
float level(uint c) {
    if (FMT == 20 || FMT == 23) { const int v[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}; return v[c]; }
    if (FMT == 42) return float(c & 3) - 1;
    const uint k = c & 7; const float v = FMT == 22 ? (k == 0 ? 1.0 : k == 1 ? 3.125 : 5.375) : FMT == 18 && k == 7 ? 15.5 : 2 * k + 1; return c > 7 ? -v : v;
}
/// To be called first when the weights are held as codes.
void tables() {
    if (!CODED) return; for (uint i = gl_LocalInvocationIndex; i < 256; i += gl_WorkGroupSize.x) pairs[i] = packHalf2x16(vec2(level(i & 15), level(i >> 4)) / 64);
#ifdef GRID
    if (GRID_ > 1) for (uint i = gl_LocalInvocationIndex; i < GRID_; i += gl_WorkGroupSize.x) grid[i] = GRID.v[i];
#endif
    barrier();
}
/// Codes of the l-th group of 32 columns of a block of 256, in the row that starts at `at`.
uvec4 codes(W4 w, uint at, uint block, uint l) {
    if (FMT == 20 || FMT == 23) return w.v[at + (HEAD + block * 8 + l) * 64];
    uvec4 r = uvec4(0);
    if (FMT == 42) { const uvec4 a = w.v[at + (HEAD + block * 4 + l / 2) * 64]; [[unroll]] for (uint i = 0; i < 4; i++) { r[i] = a[l % 2 * 2 + i / 2] >> i % 2 * 2 & 0x33333333u; } return r; }
#ifdef GRID
    const uint b = at + (HEAD + block * (FMT == 22 ? 5 : 6)) * 64;
    if (FMT == 22) {
        const uint q = w.v[b + l / 4 * 64][l % 4], s = w.v[b + (2 + l / 4) * 64][l % 4], h = w.v[b + 256][l / 4] >> l % 4 * 8 & 255u;
        [[unroll]] for (uint i = 0; i < 4; i++) r[i] = grid[(q >> 8 * i & 255u) | (h << (8 - 2 * i) & 0x300u)] | (s << (3 - i) & 0x88888888u);
    } else {
        const uvec4 a = w.v[b + l / 2 * 64]; const uint x = w.v[b + (4 + l / 4) * 64][l % 4], h = FMT == 21 ? w.v[at + block * 64][2 + l / 4] >> l % 4 * 8 & 255u : 0;
        [[unroll]] for (uint i = 0; i < 4; i++) {
            const uint q = a[l % 2 * 2 + i / 2] >> i % 2 * 16; uint m = q & 255u, n = q >> 8 & 255u;
            if (FMT == 21) { m |= h << (8 - 2 * i) & 256u; n |= h << (7 - 2 * i) & 256u; }
            r[i] = grid[m] | grid[n] << 16 | (x << (3 - i) & 0x88888888u);
        }
    }
#endif
    return r;
}
/// Scales of the j-th group of 64 columns of a block, for `scales`.
uint scale(W4 w, uint at, uint block, uint j) {
    if (FMT == 20 || FMT == 23) return w.v[at + block * 64][j];
    if (FMT == 42) { const uint i = block * 4 + j, d = w.v[at + i / 8 * 64][i % 8 / 2] >> i % 2 * 16 & 0xFFFFu; return d | d << 16; }
    if (FMT == 21) { const uvec4 h = w.v[at + block * 64]; const uint k = h.y >> j * 8; return (h.x & 0xFFFFu) | (2 * (k & 15u) + 1) << 16 | (2 * (k >> 4 & 15u) + 1) << 24; }
    const uint d = w.v[at + block / 8 * 64][block % 8 / 2] >> block % 2 * 16 & 0xFFFFu;
    if (FMT == 22) return d | w.v[at + (HEAD + block * 5 + 4) * 64][2 + j / 2] >> j % 2 * 16 << 16;
    const uint k = w.v[at + ((C + 2047) / 2048 + block / 4) * 64][block % 4] >> j * 8; return d | (2 * (k & 15u) + 1) << 16 | (2 * (k >> 4 & 15u) + 1) << 24;
}
/// Scales of the two halves of the j-th group of 32 columns, for levels over 64.
vec2 scales(uint s, uint j) {
    if (FMT == 20 || FMT == 42) return vec2(unpackHalf2x16(s)[j]) * 64;
    const float d = unpackHalf2x16(s).x * 64; if (FMT == 22) { const uint n = s >> (16 + 8 * j); return d * (2 * vec2(n & 15u, n >> 4 & 15u) + 1); }
    return vec2(d * float(bitfieldExtract(int(s), int(16 + 8 * j), 8)));
}
vec4 bytes(uint w) { return vec4(w & 255u, w >> 8 & 255u, w >> 16 & 255u, w >> 24) - 128; }
vec4 four(uint w) { return vec4(w & 255u, w >> 8 & 255u, w >> 16 & 255u, w >> 24); }
vec4 low(uint w) { return four(w & 0x0F0F0F0Fu); }
vec4 low5(uint w, uint h, uint s) { return four((w & 0x0F0F0F0Fu) | (h >> s & 0x01010101u) << 4); }
vec4 fifth1(uint h, uint s) { h >>= s; return vec4(h & 1u, h >> 1 & 1u, h >> 2 & 1u, h >> 3 & 1u) * 16; }
vec4 low6(uint w, uint h, uint s) { return four((w & 0x0F0F0F0Fu) | (h >> s & 0x03030303u) << 4) - 32; }
vec4 pair(uint a, uint b) { return uintBitsToFloat(uvec4(a << 16, a & 0xFFFF0000u, b << 16, b & 0xFFFF0000u)); }
/// Step and offset of the j-th group of 32 columns, 6 bits each.
vec2 steps(uvec4 h, uint j) {
    const uint s = (j & 3) * 8; const vec2 d = unpackHalf2x16(h.x); uint a, m;
    if (j < 4) { a = h.y >> s & 63u; m = h.z >> s & 63u; } else { const uint e = h.w >> s; a = (e & 15u) | (h.y >> s >> 6 & 3u) << 4; m = (e >> 4 & 15u) | (h.z >> s >> 6 & 3u) << 4; }
    return d * vec2(a, -float(m));
}
/// Q6_K: scales of the two halves of the j-th group.
vec2 sixths(uvec4 e, float d, uint j) { const uint w = e[j / 2] >> (j & 1) * 16; return d * vec2(bitfieldExtract(int(w), 0, 8), bitfieldExtract(int(w), 8, 8)); }
#ifndef COLUMNS
#ifndef VEC
#define VEC(t, i) x.v[xi[t] + (i)] // four columns of the vector of a token
#define LO 0
#define HI C
#endif
/// Product of the row that starts at `at`, from column LO to HI, with the vectors that start at x[xi[t]].
float[NT] product(W4 w, uint at, V4 x, uint xi[NT]) {
    float acc[NT]; [[unroll]] for (uint t = 0; t < NT; t++) acc[t] = 0;
    uvec4 h = uvec4(0), hi[2], l6[4]; hi[0] = hi[1] = uvec4(0); [[unroll]] for (uint i = 0; i < 4; i++) l6[i] = uvec4(0); float d6 = 0;
    for (uint b = LO; b < HI; b += 256) {
        vec4 xb[NT]; [[unroll]] for (uint t = 0; t < NT; t++) xb[t] = b / 4 + LANE < C / 4 ? VEC(t, b / 4 + LANE) : vec4(0);
        if (CODED) [[unroll]] for (uint q = 0; q < 4; q++) h[q] = b + q * 64 < C ? scale(w, at, b / 256, q) : 0;
        [[unroll]] for (uint q = 0; q < 4; q++) if (b + q * 64 < C) {
            const uint k = at + (b + q * 64) / PER * SIZE * 64; uvec4 a[16];
            if (CODED) [[unroll]] for (uint i = 0; i < 2; i++) a[i] = codes(w, at, b / 256, q * 2 + i);
            else if (FMT == 8) { if ((q & 1) == 0) h = w.v[k]; [[unroll]] for (uint i = 0; i < 4; i++) a[i] = w.v[k + (1 + (q & 1) * 4 + i) * 64]; }
            else if (FMT == 12) { if (q == 0) h = w.v[k]; [[unroll]] for (uint i = 0; i < 2; i++) a[i] = w.v[k + (1 + q * 2 + i) * 64]; }
            else if (FMT == 13) { if (q == 0) { h = w.v[k]; hi[0] = w.v[k + 64]; hi[1] = w.v[k + 128]; } [[unroll]] for (uint i = 0; i < 2; i++) a[i] = w.v[k + (3 + q * 2 + i) * 64]; }
            else if (FMT == 14) { if (q == 0) { h = w.v[k + 12 * 64]; d6 = unpackHalf2x16(w.v[k + 13 * 64].x).x; } if ((q & 1) == 0) { [[unroll]] for (uint i = 0; i < 4; i++) l6[i] = w.v[k + (q * 2 + i) * 64]; [[unroll]] for (uint i = 0; i < 2; i++) hi[i] = w.v[k + (8 + q + i) * 64]; } }
            else if (FMT == 7) { h = w.v[k]; [[unroll]] for (uint i = 0; i < 2; i++) a[i] = w.v[k + (1 + i) * 64]; }
            else [[unroll]] for (uint i = 0; i < SIZE; i++) a[i] = w.v[k + i * 64];
            [[unroll]] for (uint f = 0; f < 2; f++) {
                vec2 s = vec2(1, 0); float part[NT], sum[NT]; [[unroll]] for (uint t = 0; t < NT; t++) { part[t] = 0; sum[t] = 0; }
                if (CODED) s = scales(h[q], f); else if (FMT == 14) s = sixths(h, d6, q * 2 + f);
                [[unroll]] for (uint c = 0; c < 8; c++) {
                    const uint i = f * 8 + c; vec4 d;
                    if (CODED) { const uint u = a[f][c / 2] >> (c & 1) * 16; d = vec4(unpackHalf2x16(pairs[u & 255u]), unpackHalf2x16(pairs[u >> 8 & 255u])); }
                    else if (FMT == 8) d = bytes(a[i / 4][i % 4]);
                    else if (FMT == 12 || FMT == 13) d = FMT == 13 ? low5(a[c / 4][c % 4] >> f * 4, hi[c / 4][c % 4], q * 2 + f) : low(a[c / 4][c % 4] >> f * 4);
                    else if (FMT == 14) d = low6(l6[f * 2 + c / 4][c % 4] >> (q & 1) * 4, hi[c / 4][c % 4], ((q & 1) * 2 + f) * 2);
                    else if (FMT == 7) d = low(a[f][c % 4] >> c / 4 * 4) + fifth1(h[f * 2 + 1], c * 4);
                    else if (FMT == 30) d = pair(a[i / 2][i % 2 * 2], a[i / 2][i % 2 * 2 + 1]);
                    else d = uintBitsToFloat(a[i]);
                    if (HALVES) d *= c < 4 ? s.x : s.y;
                    [[unroll]] for (uint t = 0; t < NT; t++) { const vec4 v = subgroupBroadcast(xb[t], q * 16 + i); part[t] += dot(d, v); if (SHIFTED) sum[t] += v.x + v.y + v.z + v.w; }
                }
                if (HALVES) s = vec2(1, 0);
                else if (FMT == 8) { const uint j = (q & 1) * 2 + f; s.x = unpackHalf2x16(h[j / 2])[j % 2]; }
                else if (FMT == 12 || FMT == 13) s = steps(h, q * 2 + f);
                else if (FMT == 7) s = unpackHalf2x16(h[f * 2]);
                [[unroll]] for (uint t = 0; t < NT; t++) acc[t] += part[t] * s.x + (SHIFTED ? sum[t] * s.y : 0);
            }
        }
    }
    return acc;
}
#endif
