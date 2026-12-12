/* Sophia 2x super-resolution student on WebGL2.
 *
 * A tiny network distilled from dlss5-distill on Sophia's own frames, run as fragment-shader passes
 * inside the Super 8 FX context, so frames never leave the GPU:
 *   head conv3x3 (3->C) + PReLU -> n x [conv3x3 (C->C) + PReLU] (+ skip from head)
 *   -> conv3x3 (C->12) -> PixelShuffle(2) residual + learnable-scaled bicubic 2x of the input.
 * Activations are stored in RGBA16F textures (FP16), math runs in highp float.
 *
 * Returns null when the GPU cannot render to half-float textures; callers then skip SR.
 */

const VS = `#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }`;

// Textures arrive from fx_super8.js uploaded with UNPACK_FLIP_Y, so texture row 0 is the image's
// bottom row. Convolutions are written in image space: an image offset (dx, dy) is texel offset
// (dx, -dy). Bicubic is symmetric under the flip, so it can work in texel space directly.

function convShader({ cin, cout, srcIsImage, addSkip }) {
  const nIn = srcIsImage ? 1 : cin / 4;
  const nOut = cout / 4;
  const ins = Array.from({ length: nIn }, (_, i) => `uniform highp sampler2D u_in${i};`).join("\n");
  const skips = addSkip ? Array.from({ length: nOut }, (_, i) => `uniform highp sampler2D u_skip${i};`).join("\n") : "";
  const outs = Array.from({ length: nOut }, (_, i) => `layout(location=${i}) out vec4 o${i};`).join("\n");
  // weight texel index for (group g, tap t, input channel i) = base + (g*9 + t)*cin + i ; bias/prelu after
  let body = "";
  for (let g = 0; g < nOut; g++) body += `vec4 acc${g} = W(u_base + ${nOut * 9 * cin + g});\n`;
  body += `for (int t = 0; t < 9; t++) {
    ivec2 d = ivec2(t % 3 - 1, -(t / 3 - 1));
    ivec2 q = clamp(p + d, ivec2(0), u_size - 1);
    bool inside = all(equal(p + d, q));\n`;
  for (let k = 0; k < nIn; k++) {
    body += `    vec4 x${k} = inside ? texelFetch(u_in${k}, q, 0) : vec4(0.0);\n`;
  }
  const chans = srcIsImage ? 3 : cin;
  for (let i = 0; i < chans; i++) {
    const comp = "xyzw"[i % 4], tex = srcIsImage ? 0 : (i / 4) | 0;
    for (let g = 0; g < nOut; g++) {
      body += `    acc${g} += x${tex}.${comp} * W(u_base + (${g} * 9 + t) * ${cin} + ${i});\n`;
    }
  }
  body += "  }\n";
  for (let g = 0; g < nOut; g++) {
    if (srcIsImage || cout !== 12 || true) {
      // PReLU (skipped for the tail, which has u_act = 0)
      body += `  if (u_act == 1) { vec4 a = W(u_base + ${nOut * 9 * cin + nOut + g}); acc${g} = max(acc${g}, 0.0) + a * min(acc${g}, 0.0); }\n`;
    }
    if (addSkip) body += `  acc${g} += texelFetch(u_skip${g}, p, 0);\n`;
    body += `  o${g} = acc${g};\n`;
  }
  return `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D u_w;
uniform int u_base;
uniform int u_act;
uniform ivec2 u_size;
${ins}
${skips}
${outs}
vec4 W(int i) { return texelFetch(u_w, ivec2(i % 1024, i / 1024), 0); }
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
${body}}`;
}

// Final pass at 2x: bicubic (PyTorch, a=-0.75, align_corners=False, clamped edges) of the 8-bit input,
// times per-channel scale + bias, plus the pixel-shuffled residual, clamped to [0,1].
const FINAL_FS = `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D u_src;
uniform highp sampler2D u_r0;
uniform highp sampler2D u_r1;
uniform highp sampler2D u_r2;
uniform ivec2 u_lr;
uniform vec3 u_scale, u_bias;
out vec4 outColor;
vec4 cubicW(float t) {
  const float A = -0.75;
  float t1 = t + 1.0, t2 = t, t3 = 1.0 - t, t4 = 2.0 - t;
  return vec4(((A * t1 - 5.0 * A) * t1 + 8.0 * A) * t1 - 4.0 * A,
              ((A + 2.0) * t2 - (A + 3.0)) * t2 * t2 + 1.0,
              ((A + 2.0) * t3 - (A + 3.0)) * t3 * t3 + 1.0,
              ((A * t4 - 5.0 * A) * t4 + 8.0 * A) * t4 - 4.0 * A);
}
void main() {
  ivec2 P = ivec2(gl_FragCoord.xy);
  vec2 s = (vec2(P) + 0.5) * 0.5 - 0.5;
  vec2 f = floor(s), t = s - f;
  vec4 wx = cubicW(t.x), wy = cubicW(t.y);
  ivec2 b = ivec2(f) - 1;
  vec3 bic = vec3(0.0);
  for (int j = 0; j < 4; j++) {
    vec3 row = vec3(0.0);
    for (int i = 0; i < 4; i++) {
      ivec2 q = clamp(b + ivec2(i, j), ivec2(0), u_lr - 1);
      row += texelFetch(u_src, q, 0).rgb * wx[i];
    }
    bic += row * wy[j];
  }
  // Pixel shuffle: residual channel c*4 + dy*2 + dx (image space). Texture y is flipped, so the
  // image-space row parity is the opposite of the texel row parity.
  ivec2 L = P / 2;
  int dx = P.x & 1;
  int dy = 1 - (P.y & 1);
  int k = dy * 2 + dx;
  vec3 res = vec3(texelFetch(u_r0, L, 0)[k], texelFetch(u_r1, L, 0)[k], texelFetch(u_r2, L, 0)[k]);
  outColor = vec4(clamp(bic * u_scale + u_bias + res, 0.0, 1.0), 1.0);
}`;

export function createStudentSR(gl, weights, lrW, lrH) {
  if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float")) return null;
  const C = weights.ch;
  if (C % 4) return null;
  const nG = C / 4;
  if (gl.getParameter(gl.MAX_DRAW_BUFFERS) < Math.max(nG, 3)) return null;

  const compile = (type, src) => {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { console.error("SR shader:", gl.getShaderInfoLog(s)); return null; }
    return s;
  };
  const prog = (fs) => {
    const v = compile(gl.VERTEX_SHADER, VS), f = compile(gl.FRAGMENT_SHADER, fs);
    if (!v || !f) return null;
    const p = gl.createProgram(); gl.attachShader(p, v); gl.attachShader(p, f);
    gl.bindAttribLocation(p, 0, "a_pos"); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) { console.error("SR link:", gl.getProgramInfoLog(p)); return null; }
    return p;
  };

  // ---- pack weights: per layer [ (g*9+t)*cin + i -> vec4 over 4 outputs of group g ], then bias[g], prelu[g]
  const texels = [];
  const bases = [];
  const packLayer = (L, act) => {
    const { cin, cout } = L; const nOut = cout / 4;
    bases.push(texels.length / 4);
    for (let g = 0; g < nOut; g++)
      for (let t = 0; t < 9; t++)
        for (let i = 0; i < cin; i++)
          for (let o = 0; o < 4; o++) texels.push(L.w[(((g * 4 + o) * cin + i) * 9) + t]);
    for (let g = 0; g < nOut; g++) for (let o = 0; o < 4; o++) texels.push(L.b[g * 4 + o]);
    for (let g = 0; g < nOut; g++) for (let o = 0; o < 4; o++) texels.push(act ? L.a[g * 4 + o] : 0);
  };
  weights.layers.forEach((L) => packLayer(L, true));
  packLayer(weights.tail, false);
  const nTex = texels.length / 4, TW = 1024, TH = Math.ceil(nTex / TW);
  const wData = new Float32Array(TW * TH * 4); wData.set(texels);
  const wTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, wTex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, TW, TH, 0, gl.RGBA, gl.FLOAT, wData);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST]]) gl.texParameteri(gl.TEXTURE_2D, k, v);

  // ---- programs
  const pHead = prog(convShader({ cin: 3, cout: C, srcIsImage: true }));
  const pBody = prog(convShader({ cin: C, cout: C }));
  const pBodySkip = weights.skip ? prog(convShader({ cin: C, cout: C, addSkip: true })) : pBody;
  const pTail = prog(convShader({ cin: C, cout: 12 }));
  const pFinal = prog(FINAL_FS);
  if (![pHead, pBody, pBodySkip, pTail, pFinal].every(Boolean)) return null;

  // ---- render targets
  const tex = (w, h, internal, format, type) => {
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  };
  const half = () => tex(lrW, lrH, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
  const mrt = (texes) => {
    const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    texes.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return ok ? { fb, texes, bufs: texes.map((_, i) => gl.COLOR_ATTACHMENT0 + i) } : null;
  };
  const f0 = mrt(Array.from({ length: nG }, half));
  const fa = mrt(Array.from({ length: nG }, half));
  const fb2 = mrt(Array.from({ length: nG }, half));
  const res = mrt([half(), half(), half()]);
  const outTex = tex(lrW * 2, lrH * 2, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  gl.bindTexture(gl.TEXTURE_2D, outTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  const out = mrt([outTex]);
  if (![f0, fa, fb2, res, out].every(Boolean)) return null;

  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  const vbo = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  const U = (p, n) => gl.getUniformLocation(p, n);
  const bindTex = (unit, t, p, name) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(U(p, name), unit); };

  const conv = (p, base, act, inputs, target, skip) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb);
    gl.drawBuffers(target.bufs);
    gl.viewport(0, 0, lrW, lrH);
    gl.useProgram(p);
    let unit = 0;
    bindTex(unit++, wTex, p, "u_w");
    inputs.forEach((t, i) => bindTex(unit++, t, p, `u_in${i}`));
    if (skip) skip.forEach((t, i) => bindTex(unit++, t, p, `u_skip${i}`));
    gl.uniform1i(U(p, "u_base"), base);
    gl.uniform1i(U(p, "u_act"), act ? 1 : 0);
    gl.uniform2i(U(p, "u_size"), lrW, lrH);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };

  // srcTex: lrW x lrH RGBA8 texture (flipped-Y upload, as in fx_super8.js). Returns a 2x RGBA8 texture.
  function run(srcTex) {
    gl.bindVertexArray(vao);
    conv(pHead, bases[0], true, [srcTex], f0);
    let cur = f0, ping = fa, pong = fb2;
    for (let i = 0; i < weights.n; i++) {
      const last = i === weights.n - 1;
      conv(last && weights.skip ? pBodySkip : pBody, bases[i + 1], true, cur.texes, ping, last && weights.skip ? f0.texes : null);
      cur = ping; [ping, pong] = [pong, ping];
    }
    conv(pTail, bases[weights.n + 1], false, cur.texes, res);

    gl.bindFramebuffer(gl.FRAMEBUFFER, out.fb);
    gl.drawBuffers(out.bufs);
    gl.viewport(0, 0, lrW * 2, lrH * 2);
    gl.useProgram(pFinal);
    bindTex(0, srcTex, pFinal, "u_src");
    res.texes.forEach((t, i) => bindTex(1 + i, t, pFinal, `u_r${i}`));
    gl.uniform2i(U(pFinal, "u_lr"), lrW, lrH);
    gl.uniform3fv(U(pFinal, "u_scale"), weights.skip_scale);
    gl.uniform3fv(U(pFinal, "u_bias"), weights.skip_bias);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.drawBuffers([gl.BACK]);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindVertexArray(null);
    return outTex;
  }

  return { run, outTex, width: lrW * 2, height: lrH * 2 };
}
