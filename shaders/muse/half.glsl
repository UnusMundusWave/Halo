uint half2(vec2 v) { const uint a = packHalf2x16(v), b = a + 0x00010001u; const vec2 x = abs(v - unpackHalf2x16(a)), y = abs(v - unpackHalf2x16(b)); return ((y.x < x.x ? b : a) & 0xffffu) | ((y.y < x.y ? b : a) & 0xffff0000u); }
uvec2 half4(vec4 v) { return uvec2(half2(v.xy), half2(v.zw)); }
