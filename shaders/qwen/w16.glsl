// Weights of 32 columns of a row, in half precision, for the products by blocks.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#define COLUMNS
#include "w.glsl"
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define PUT4(o, x) { const vec4 x_ = x; v[o] = f16vec2(x_.xy); v[(o) + 1] = f16vec2(x_.zw); }
void columns(W4 w, uint at, uint k, out f16vec2 v[16]) {
    if (CODED) {
        const uvec4 a = codes(w, at, k / 8, k % 8); const f16vec2 s = f16vec2(scales(scale(w, at, k / 8, k % 8 / 2), k & 1));
        [[unroll]] for (uint i = 0; i < 16; i++) v[i] = unpackFloat2x16(pairs[a[i / 4] >> i % 4 * 8 & 255u]) * s[i / 8];
    } else if (FMT == 30) {
        [[unroll]] for (uint i = 0; i < 4; i++) { const uvec4 a = w.v[at + (k * 4 + i) * 64]; [[unroll]] for (uint j = 0; j < 4; j++) v[i * 4 + j] = f16vec2(uintBitsToFloat(uvec2(a[j] << 16, a[j] & 0xFFFF0000u))); }
    } else if (FMT == 8) {
        const uint b = k / 4 * 9, j = k % 4; const float s = unpackHalf2x16(w.v[at + b * 64][j / 2])[j % 2];
        [[unroll]] for (uint i = 0; i < 2; i++) { const uvec4 a = w.v[at + (b + 1 + j * 2 + i) * 64]; [[unroll]] for (uint c = 0; c < 4; c++) PUT4(i * 8 + c * 2, bytes(a[c]) * s) }
    } else if (FMT == 14) {
        const uint b = k / 8 * 14, j = k % 8, m = j / 4, n = j % 4; const vec2 s = sixths(w.v[at + (b + 12) * 64], unpackHalf2x16(w.v[at + (b + 13) * 64].x).x, j);
        [[unroll]] for (uint i = 0; i < 2; i++) { const uvec4 a = w.v[at + (b + m * 4 + (n & 1) * 2 + i) * 64], h = w.v[at + (b + 8 + m * 2 + i) * 64]; [[unroll]] for (uint c = 0; c < 4; c++) PUT4(i * 8 + c * 2, low6(a[c] >> n / 2 * 4, h[c], n * 2) * s[i]) }
    } else if (FMT == 12 || FMT == 13) {
        const uint b = k / 8 * SIZE, j = k % 8; const vec2 s = steps(w.v[at + b * 64], j);
        [[unroll]] for (uint i = 0; i < 2; i++) {
            const uvec4 a = w.v[at + (b + (FMT == 13 ? 3 : 1) + j / 2 * 2 + i) * 64]; const uvec4 h = FMT == 13 ? w.v[at + (b + 1 + i) * 64] : uvec4(0);
            [[unroll]] for (uint c = 0; c < 4; c++) PUT4(i * 8 + c * 2, (FMT == 13 ? low5(a[c] >> (j & 1) * 4, h[c], j) : low(a[c] >> (j & 1) * 4)) * s.x + s.y)
        }
    } else if (FMT == 7) {
        const uint b = k / 2 * 3, f = k & 1; const uvec4 h = w.v[at + b * 64], a = w.v[at + (b + 1 + f) * 64]; const vec2 s = unpackHalf2x16(h[f * 2]);
        [[unroll]] for (uint c = 0; c < 8; c++) PUT4(c * 2, (low(a[c % 4] >> c / 4 * 4) + fifth1(h[f * 2 + 1], c * 4)) * s.x + s.y)
    } else [[unroll]] for (uint i = 0; i < 8; i++) PUT4(i * 2, uintBitsToFloat(w.v[at + (k * 8 + i) * 64]))
}
