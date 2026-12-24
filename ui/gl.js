// Author: UnusMundusWave
// The little of WebGL2 the views need: programs, buffers, a camera one turns by hand.
export function start(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "low-power" }); if (!gl) return null;
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); return gl;
}
export function program(gl, vertex, fragment) {
    const p = gl.createProgram(); for (const [type, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) { const s = gl.createShader(type); gl.shaderSource(s, `#version 300 es\nprecision highp float;\n${text}`); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); gl.attachShader(p, s); }
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const at = new Map(); return { p, at: n => { if (!at.has(n)) at.set(n, gl.getUniformLocation(p, n)); return at.get(n); } };
}
/// One vertex array; `parts`: [location, size, buffer, divisor, stride, offset] in floats.
export function layout(gl, parts) { const v = gl.createVertexArray(); gl.bindVertexArray(v); for (const [at, size, buffer, divisor = 0, stride = 0, offset = 0] of parts) { gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, size, gl.FLOAT, false, stride * 4, offset * 4); gl.vertexAttribDivisor(at, divisor); } gl.bindVertexArray(null); return v; }
export function buffer(gl, data) { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW); return b; }
export function refill(gl, b, data) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW); }
export function resize(gl) { const c = gl.canvas, r = Math.min(devicePixelRatio || 1, 2), w = Math.max(1, Math.round(c.clientWidth * r)), h = Math.max(1, Math.round(c.clientHeight * r)); if (c.width !== w || c.height !== h) { c.width = w; c.height = h; } gl.viewport(0, 0, w, h); return { w: w / r, h: h / r, r }; }

/// Column-major product of two 4 × 4 matrices.
const times = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; ++c) for (let r = 0; r < 4; ++r) for (let k = 0; k < 4; ++k) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k]; return o; };
export class Camera {
    constructor(yaw, pitch, distance) { Object.assign(this, { yaw, pitch, distance, home: [yaw, pitch, distance], held: false, touched: -1e9 }); }
    attach(e) {
        let x = 0, y = 0; e.addEventListener("pointerdown", v => { this.held = true; this.moved = 0; x = v.clientX; y = v.clientY; e.setPointerCapture(v.pointerId); }); e.addEventListener("pointerup", () => { this.held = false; });
        e.addEventListener("pointermove", v => { if (!this.held) return; this.yaw += (v.clientX - x) * 0.006; this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + (v.clientY - y) * 0.005)); this.moved += Math.abs(v.clientX - x) + Math.abs(v.clientY - y); x = v.clientX; y = v.clientY; this.touched = performance.now(); });
        e.addEventListener("wheel", v => { v.preventDefault(); this.distance = Math.max(this.home[2] * 0.25, Math.min(this.home[2] * 3, this.distance * Math.exp(v.deltaY * 0.001))); }, { passive: false }); e.addEventListener("dblclick", () => { [this.yaw, this.pitch, this.distance] = this.home; });
    }
    /// Turns slowly when nobody holds it.
    drift(dt, now, on) { if (on && !this.held && now - this.touched > 6000) this.yaw += dt * 0.00007; }
    matrix(aspect, flat = 0) {
        const s = Math.sin, c = Math.cos, y = this.yaw * (1 - flat), p = this.pitch * (1 - flat), f = 1 / Math.tan(0.36), n = 0.05, z = 100, d = this.distance;
        const view = new Float32Array([c(y), s(y) * s(p), -s(y) * c(p), 0, 0, c(p), s(p), 0, s(y), -c(y) * s(p), c(y) * c(p), 0, 0, 0, -d, 1]), lens = new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (z + n) / (n - z), -1, 0, 0, 2 * z * n / (n - z), 0]); return times(lens, view);
    }
}
/// Screen position, in CSS pixels, of a point; the third value is its depth (negative: behind the camera).
export function project(m, x, y, z, w, h) { const q = m[3] * x + m[7] * y + m[11] * z + m[15]; return [(1 + (m[0] * x + m[4] * y + m[8] * z + m[12]) / q) * w / 2, (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / q) * h / 2, q]; }

/// Two kinds of light, enough for the scenes drawn by hand: soft points and beams. Everything adds up; nothing hides anything.
export class Scene {
    constructor(gl) {
        this.gl = gl; this.dots = []; this.beams = []; this.view = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
        this.dotted = program(gl, `layout(location=0) in vec4 at; layout(location=1) in vec4 tint; uniform mat4 view; uniform float ratio, depth; out vec4 c; void main() { gl_Position = view * vec4(at.xyz, 1.); gl_PointSize = clamp(at.w * ratio * (depth > 0. ? depth / gl_Position.w : 1.), 2., 400.); c = tint; }`,
            `in vec4 c; out vec4 o; void main() { vec2 d = gl_PointCoord * 2. - 1.; float r = dot(d, d); if (r > 1.) discard; o = vec4(c.rgb * (c.a * smoothstep(.11, .045, r) + .5 * pow(1. - r, 3.)), 1.); }`);
        this.beamed = program(gl, `layout(location=0) in vec4 from; layout(location=1) in vec4 to; layout(location=2) in vec3 ca; layout(location=3) in vec3 cb; uniform mat4 view; uniform vec2 box; uniform float ratio, depth; out vec3 c; out float side; void main() {
            vec4 p = view * vec4(from.xyz, 1.), q = view * vec4(to.xyz, 1.); float e = float(gl_VertexID & 1), s = float(gl_VertexID >> 1) * 2. - 1.; vec4 m = mix(p, q, e); vec2 d = q.xy / q.w * box - p.xy / p.w * box; d = length(d) > 1e-4 ? normalize(d) : vec2(1., 0.); float w = mix(from.w, to.w, e) * ratio * (depth > 0. ? depth / m.w : 1.); vec2 n = vec2(-d.y, d.x) * s * w; gl_Position = p.w > .01 && q.w > .01 ? vec4(m.xy + n / box * 2. * m.w, m.zw) : vec4(2., 2., 2., 1.); c = mix(ca, cb, e); side = s; }`,
            `in vec3 c; in float side; out vec4 o; void main() { float v = side * side; o = vec4(c * (exp(-9. * v) + .25 * (1. - v)), 1.); }`);
        this.db = buffer(gl, new Float32Array(8)); this.bb = buffer(gl, new Float32Array(14)); this.da = layout(gl, [[0, 4, this.db, 0, 8, 0], [1, 4, this.db, 0, 8, 4]]); this.ba = layout(gl, [[0, 4, this.bb, 1, 14, 0], [1, 4, this.bb, 1, 14, 4], [2, 3, this.bb, 1, 14, 8], [3, 3, this.bb, 1, 14, 11]]);
    }
    /// `depth`: distance at which sizes are the ones given; 0 when they do not depend on the distance.
    begin(view, depth) { const gl = this.gl; this.box = resize(gl); this.view = view(this.box.w / this.box.h); this.depth = depth; this.dots.length = this.beams.length = 0; gl.clearColor(0.027, 0.039, 0.063, 1); gl.clear(gl.COLOR_BUFFER_BIT); return this.box; }
    dot(p, size, tint, k = 1, core = 1) { this.dots.push(p[0], p[1], p[2], size, tint[0] * k, tint[1] * k, tint[2] * k, core); }
    beam(a, b, width, tint, k = 1, l = k, wide = width) { this.beams.push(a[0], a[1], a[2], width, b[0], b[1], b[2], wide, tint[0] * k, tint[1] * k, tint[2] * k, tint[0] * l, tint[1] * l, tint[2] * l); }
    end() {
        const gl = this.gl, { r } = this.box; for (const [p, v, b, list, step] of [[this.beamed, this.ba, this.bb, this.beams, 14], [this.dotted, this.da, this.db, this.dots, 8]]) {
            if (!list.length) continue; refill(gl, b, Float32Array.from(list)); gl.useProgram(p.p); gl.uniformMatrix4fv(p.at("view"), false, this.view); gl.uniform1f(p.at("ratio"), r); gl.uniform1f(p.at("depth"), this.depth); gl.bindVertexArray(v); if (step === 14) { gl.uniform2f(p.at("box"), gl.drawingBufferWidth, gl.drawingBufferHeight); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, list.length / step); } else gl.drawArrays(gl.POINTS, 0, list.length / step);
        }
    }
    on(p) { return project(this.view, p[0], p[1], p[2], this.box.w, this.box.h); }
}
