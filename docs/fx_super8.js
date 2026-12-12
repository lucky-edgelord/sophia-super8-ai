/* Headless fixed-preset WebGL2 FX post-processor for Sophia Solo (Super 8 Talker).
 * Pipeline: 500ms idle<->speech crossfade -> [2x super-resolution, Sophia student, optional]
 *           -> 3D LUT (Kodak 2383) -> Instagram (Inkwell B&W)
 *           -> Super 8 (grain, halation, scratches, dust, weave, grade) -> RGB Shift + Barrel Blur.
 * With SR on, the film passes run at 1024x1024; grain size and halation radius stay tied to the
 * 512 "look" resolution so the film style is unchanged, just sharper.
 */
import { createStudentSR } from "./sr_student.js?v=1";

const VERT_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const GLSL_COMMON = `#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 v_uv;
out vec4 outColor;
uniform sampler2D u_tex;
uniform vec2 u_res;
uniform float u_time;

float hash11(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}
float hash21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
`;

function clamp01(x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
function mix(a, b, t) { return a + (b - a) * t; }
function smoothstep(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

// Preset 0: Kodak 2383 (Cinema) 33x33x33 3D LUT
function buildKodak2383Lut(size = 33) {
  const data = new Uint8Array(size * size * size * 4);
  const scurve = (v, amt) => mix(v, v * v * (3.0 - 2.0 * v), amt);
  let ptr = 0;
  for (let b = 0; b < size; b++) {
    const bf = b / (size - 1);
    for (let g = 0; g < size; g++) {
      const gf = g / (size - 1);
      for (let r = 0; r < size; r++) {
        const rf = r / (size - 1);
        const lum = 0.299 * rf + 0.587 * gf + 0.114 * bf;
        const sh = 1.0 - smoothstep(0.0, 0.55, lum);
        const hi = smoothstep(0.45, 1.0, lum);
        const ro = scurve(rf, 0.42) * 1.04 + hi * 0.05 - sh * 0.03;
        const go = scurve(gf, 0.38) * 1.00 + hi * 0.02 + sh * 0.015;
        const bo = scurve(bf, 0.36) * 0.94 - hi * 0.04 + sh * 0.055;
        data[ptr++] = Math.round(clamp01(ro) * 255);
        data[ptr++] = Math.round(clamp01(go) * 255);
        data[ptr++] = Math.round(clamp01(bo) * 255);
        data[ptr++] = 255;
      }
    }
  }
  return { size, data };
}

const BLEND_FRAG = GLSL_COMMON + `
  uniform sampler2D u_blendTex;
  uniform float u_alpha;
  void main() {
    vec3 a = texture(u_tex, v_uv).rgb;
    vec3 b = texture(u_blendTex, v_uv).rgb;
    outColor = vec4(mix(a, b, clamp(u_alpha, 0.0, 1.0)), 1.0);
  }
`;

const LUT_FRAG = GLSL_COMMON + `
  uniform sampler3D u_lut;
  uniform float u_lutSize;
  uniform float u_amount, u_exposure, u_warmth;
  void main() {
    vec3 orig = texture(u_tex, v_uv).rgb;
    vec3 col = clamp(orig * exp2(u_exposure * 1.2), 0.0, 1.0);
    col.r = clamp(col.r + u_warmth * 0.08, 0.0, 1.0);
    col.b = clamp(col.b - u_warmth * 0.08, 0.0, 1.0);
    vec3 coord = (col * (u_lutSize - 1.0) + 0.5) / u_lutSize;
    vec3 graded = texture(u_lut, coord).rgb;
    outColor = vec4(mix(orig, clamp(graded, 0.0, 1.0), u_amount), 1.0);
  }
`;

const INSTAGRAM_FRAG = GLSL_COMMON + `
  uniform float u_filter, u_amount, u_vignette, u_fade;
  vec3 setContrast(vec3 c, float k) { return clamp((c - 0.5) * k + 0.5, 0.0, 1.0); }
  void main() {
    vec3 orig = texture(u_tex, v_uv).rgb;
    vec3 col = orig;
    int f = int(floor(u_filter + 0.5));
    if (f == 9) { // Inkwell (B&W)
      col = vec3(luma(col));
      col = setContrast(col, 1.25);
    }
    col = clamp(col, 0.0, 1.0);
    col = col * (1.0 - u_fade * 0.22) + u_fade * 0.16;
    float dist = length(v_uv - 0.5);
    float vig = 1.0 - smoothstep(0.32, 0.85, dist) * u_vignette * 0.85;
    col *= vig;
    outColor = vec4(mix(orig, clamp(col, 0.0, 1.0), u_amount), 1.0);
  }
`;

const SUPER8_FRAG = GLSL_COMMON + `
  uniform float u_grain, u_halation, u_scratches, u_dust, u_artifactBlur, u_weave, u_grade;
  uniform float u_fragScale; // look-res / render-res (1.0 without SR)

  float s8Noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
      f.y
    );
  }

  vec3 filmCurve(vec3 x) {
    x = clamp(x, 0.0, 1.0);
    vec3 s = x * x * (3.0 - 2.0 * x);
    vec3 rolled = mix(x, s, 0.45);
    rolled = rolled / (0.86 + 0.18 * rolled);
    return clamp(rolled * 0.96 + vec3(0.032, 0.022, 0.016), 0.0, 1.0);
  }

  void main() {
    float fpsT = floor(u_time * 18.0);
    vec2 uv = v_uv;

    if (u_weave > 0.001) {
      float jx = (hash11(fpsT * 1.13) - 0.5) * 0.0065 * u_weave;
      float jy = (hash11(fpsT * 2.71 + 4.2) - 0.5) * 0.0105 * u_weave;
      float slowDrift = sin(u_time * 1.7) * 0.002 * u_weave;
      uv += vec2(jx + slowDrift, jy);
    }

    vec3 col = texture(u_tex, clamp(uv, 0.0, 1.0)).rgb;

    if (u_halation > 0.001) {
      vec2 px = 1.0 / u_res;
      vec3 soft = (
        col * 2.0 +
        texture(u_tex, clamp(uv + vec2( px.x,  px.y) * 1.35, 0.0, 1.0)).rgb +
        texture(u_tex, clamp(uv + vec2(-px.x,  px.y) * 1.35, 0.0, 1.0)).rgb +
        texture(u_tex, clamp(uv + vec2( px.x, -px.y) * 1.35, 0.0, 1.0)).rgb +
        texture(u_tex, clamp(uv + vec2(-px.x, -px.y) * 1.35, 0.0, 1.0)).rgb
      ) / 6.0;
      col = mix(col, soft, 0.45 * u_halation);

      vec3 hal = vec3(0.0);
      float r1 = 3.5 + 3.5 * u_halation;
      float r2 = 8.0 + 6.0 * u_halation;
      for (int i = 0; i < 8; i++) {
        float a = float(i) * 0.785398;
        vec2 dir = vec2(cos(a), sin(a)) * px;
        vec3 s1 = texture(u_tex, clamp(uv + dir * r1, 0.0, 1.0)).rgb;
        vec3 s2 = texture(u_tex, clamp(uv + dir * r2, 0.0, 1.0)).rgb;
        hal += max(s1 - 0.55, 0.0) * 0.65 + max(s2 - 0.62, 0.0) * 0.35;
      }
      hal /= 8.0;
      col += hal * vec3(1.15, 0.38, 0.14) * 0.85 * u_halation;
    }

    if (u_grade > 0.001) {
      vec3 graded = filmCurve(col);
      float l = luma(graded);
      float hi = smoothstep(0.45, 1.0, l);
      float sh = 1.0 - smoothstep(0.0, 0.48, l);
      graded *= vec3(1.04 + 0.05 * hi, 1.00 + 0.01 * hi, 0.91 - 0.05 * hi + 0.03 * sh);
      graded = mix(vec3(luma(graded)), graded, 0.90);
      col = mix(col, graded, u_grade);
    }

    if (u_weave > 0.001) {
      float flick = 1.0 + (hash11(fpsT * 3.17) - 0.5) * 0.11 * u_weave
                        + sin(u_time * 18.0 * 3.14159) * 0.018 * u_weave;
      col *= flick;
    }

    if (u_grain > 0.001) {
      float lum = luma(col);
      float grainMask = mix(0.35, 1.0, clamp(4.0 * lum * (1.0 - lum), 0.0, 1.0));
      vec2 fc = floor(gl_FragCoord.xy * u_fragScale) + 0.5;
      vec2 pCoarse = fc / 2.2;
      vec2 pFine = fc / 1.25;
      float gCoarse = (s8Noise(pCoarse + vec2(fpsT * 11.3, fpsT * 7.1)) - 0.5);
      float gFine = (hash21(floor(pFine) + fpsT * 17.9) - 0.5);
      float gL = (gCoarse * 0.62 + gFine * 0.38) * 0.32 * u_grain * grainMask;
      vec3 gDye = vec3(
        s8Noise(pCoarse * 0.85 + vec2(fpsT * 3.1, 1.7)) - 0.5,
        s8Noise(pCoarse * 0.85 + vec2(fpsT * 5.7, 9.2)) - 0.5,
        s8Noise(pCoarse * 0.85 + vec2(fpsT * 8.9, 4.3)) - 0.5
      ) * 0.08 * u_grain * grainMask;
      col += gL + gDye;
    }

    if (u_scratches > 0.001) {
      float blurW = mix(0.0018, 0.0115, u_artifactBlur);
      float scratchAcc = 0.0;
      float scratchT = floor(u_time * 6.0);
      for (int i = 0; i < 6; i++) {
        float fi = float(i);
        float life = hash11(fi * 17.3 + scratchT * 0.37);
        if (life > 1.0 - 0.55 * u_scratches) {
          float sx = hash11(fi * 43.1 + scratchT * 0.71);
          sx += (s8Noise(vec2(uv.y * 5.5, fi + scratchT * 0.13)) - 0.5) * 0.009;
          float dx = abs(uv.x - sx);
          float core = exp(-(dx * dx) / (blurW * blurW));
          float halo = exp(-(dx * dx) / (blurW * blurW * 7.5)) * (0.30 + 0.45 * u_artifactBlur);
          float yMask = smoothstep(0.16, 0.76, s8Noise(vec2(fi * 9.7, uv.y * 4.2 + u_time * 0.85)));
          scratchAcc += (core + halo) * yMask;
        }
      }
      scratchAcc = clamp(scratchAcc, 0.0, 1.0);
      float scStrength = mix(0.42, 0.30, u_artifactBlur);
      col = mix(col, vec3(0.90, 0.86, 0.79), scratchAcc * scStrength * u_scratches);
    }

    if (u_dust > 0.001) {
      float dBlur = mix(0.11, 0.46, u_artifactBlur);
      vec2 g1 = vec2(16.0, 14.0);
      vec2 c1 = floor(uv * g1);
      float r1 = hash21(c1 + fpsT * 1.9);
      if (r1 > 1.0 - 0.06 * u_dust) {
        vec2 jitter = vec2(hash21(c1 + 3.1), hash21(c1 + 7.7)) - 0.5;
        vec2 f = fract(uv * g1) - 0.5 - jitter * 0.30;
        float dist = length(f * vec2(1.0, 1.35));
        float speck = exp(-(dist * dist) / (dBlur * dBlur * 0.65));
        speck *= smoothstep(0.55, 0.10, dist);
        vec3 dCol = r1 > 0.985 ? vec3(0.94, 0.89, 0.80) : vec3(0.08, 0.06, 0.05);
        col = mix(col, dCol, speck * mix(0.68, 0.50, u_artifactBlur) * u_dust);
      }
      vec2 g2 = vec2(28.0, 22.0);
      vec2 c2 = floor(uv * g2);
      float r2 = hash21(c2 + fpsT * 3.7 + 19.0);
      if (r2 > 1.0 - 0.05 * u_dust) {
        vec2 f = fract(uv * g2) - 0.5;
        float ang = hash21(c2 + 11.3) * 6.283185;
        vec2 rf = mat2(cos(ang), -sin(ang), sin(ang), cos(ang)) * f;
        float dist = length(rf * vec2(0.68, 2.0));
        float speck = exp(-(dist * dist) / (dBlur * dBlur * 0.55));
        speck *= smoothstep(0.55, 0.08, dist);
        vec3 dCol = r2 > 0.99 ? vec3(0.93, 0.87, 0.76) : vec3(0.06, 0.04, 0.03);
        col = mix(col, dCol, speck * mix(0.60, 0.42, u_artifactBlur) * u_dust);
      }
    }

    if (u_grade > 0.001) {
      vec2 q = abs(uv - 0.5) * 2.0;
      float rGate = length(max(q - vec2(0.76, 0.74), 0.0));
      float gateMask = 1.0 - smoothstep(0.11, 0.27, rGate);
      float vig = 1.0 - dot(q * 0.60, q * 0.60) * 0.42 * u_grade;
      col *= mix(1.0, gateMask * vig, u_grade);
    }

    outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }
`;

const RGB_SHIFT_FRAG = GLSL_COMMON + `
  uniform float u_amount;
  uniform float u_angle;
  uniform float u_radial;
  uniform float u_barrelBlur;

  vec2 barrelDistort(vec2 uv, float amt) {
    vec2 cc = uv - 0.5;
    float dist = dot(cc, cc);
    return uv + cc * dist * amt;
  }

  void main() {
    vec2 dir = u_radial > 0.5
      ? (v_uv - 0.5) * 2.0
      : vec2(cos(u_angle), sin(u_angle));
    vec2 off = dir * u_amount;

    if (u_barrelBlur <= 0.001) {
      float r = texture(u_tex, clamp(v_uv + off, 0.0, 1.0)).r;
      float g = texture(u_tex, v_uv).g;
      float b = texture(u_tex, clamp(v_uv - off, 0.0, 1.0)).b;
      outColor = vec4(r, g, b, 1.0);
      return;
    }

    const int TAPS = 10;
    vec3 sum = vec3(0.0);
    float wSum = 0.0;
    float maxAmt = u_barrelBlur * 1.1;
    for (int i = 0; i < TAPS; i++) {
      float t = float(i) / float(TAPS - 1);
      float w = 1.0 - 0.45 * abs(t - 0.5) * 2.0;
      float k = (t - 0.5) * maxAmt;
      vec2 uvR = clamp(barrelDistort(v_uv + off, k * 1.18), 0.0, 1.0);
      vec2 uvG = clamp(barrelDistort(v_uv,       k * 1.00), 0.0, 1.0);
      vec2 uvB = clamp(barrelDistort(v_uv - off, k * 0.82), 0.0, 1.0);
      sum.r += texture(u_tex, uvR).r * w;
      sum.g += texture(u_tex, uvG).g * w;
      sum.b += texture(u_tex, uvB).b * w;
      wSum += w;
    }
    outColor = vec4(sum / wSum, 1.0);
  }
`;

export const SUPER8_PRESET = {
  blend: { enabled: true, ms: 500 },
  filters: {
    lut: { preset: 0, amount: 1, exposure: 0, warmth: 0 },
    instagram: { filter: 9, amount: 1, vignette: 0.25, fade: 0.1 },
    super8: { grain: 0.1, halation: 0.42, scratches: 0.06, dust: 0.11, artifactBlur: 0.17, weave: 0.25, grade: 0.16 },
    rgbShift: { amount: 0.001, angle: 0.56, radial: 0.0, barrelBlur: 0.04 },
  },
};

export function initSuper8FX({ canvas, idleVideo, liveCanvas }) {
  const gl = canvas.getContext("webgl2", {
    antialias: false,
    alpha: false,
    preserveDrawingBuffer: false,
  });
  if (!gl) return null;

  const compile = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.error("FX shader compile error:", gl.getShaderInfoLog(s));
      gl.deleteShader(s);
      return null;
    }
    return s;
  };

  const makeProg = (fragSrc) => {
    const vs = compile(gl.VERTEX_SHADER, VERT_SRC);
    const fs = compile(gl.FRAGMENT_SHADER, fragSrc);
    if (!vs || !fs) return null;
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error("FX link error:", gl.getProgramInfoLog(prog));
      gl.deleteProgram(prog);
      return null;
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return prog;
  };

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  const progs = {
    blend: makeProg(BLEND_FRAG),
    lut: makeProg(LUT_FRAG),
    instagram: makeProg(INSTAGRAM_FRAG),
    super8: makeProg(SUPER8_FRAG),
    rgbShift: makeProg(RGB_SHIFT_FRAG),
  };
  if (Object.values(progs).some((p) => !p)) return null;

  const makeTex = (w, h) => {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    return tex;
  };

  const makeFbo = (w, h) => {
    const tex = makeTex(w, h);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, tex };
  };

  // Source (video / lip-sync canvas) resolution, and the "look" resolution the film passes are tuned for.
  const W = 512, H = 512;
  canvas.width = W;
  canvas.height = H;
  const sourceTex = makeTex(W, H);
  const blendTex = makeTex(W, H);
  const ping = makeFbo(W, H);
  const pong = makeFbo(W, H);

  // Optional 2x super-resolution stage (enabled later via enableSR once its weights are loaded).
  let sr = null;          // { run(tex) -> tex, width, height }
  let outW = W, outH = H; // film-pass render size
  let hiPing = null, hiPong = null;
  const enableSR = (weights) => {
    try {
      const s = createStudentSR(gl, weights, W, H);
      if (!s) return false;
      sr = s;
      outW = s.width; outH = s.height;
      hiPing = makeFbo(outW, outH);
      hiPong = makeFbo(outW, outH);
      canvas.width = outW; canvas.height = outH;
      return true;
    } catch (e) {
      console.warn("SR disabled:", e);
      sr = null; outW = W; outH = H; canvas.width = W; canvas.height = H;
      return false;
    }
  };
  const disableSR = () => { sr = null; outW = W; outH = H; canvas.width = W; canvas.height = H; };

  // Upload Kodak 2383 3D LUT
  const lut = buildKodak2383Lut(33);
  const lutTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_3D, lutTex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, lut.size, lut.size, lut.size, 0, gl.RGBA, gl.UNSIGNED_BYTE, lut.data);

  // 500ms crossfade state between idleVideo (0) and liveCanvas (1)
  const blendMs = SUPER8_PRESET.blend.ms;
  let blendFrom = 0;
  let blendTo = 0;
  let blendStart = 0;

  const getAlpha = (now) => {
    if (blendFrom === blendTo) return blendTo;
    const t = clamp01((now - blendStart) / blendMs);
    const eased = t * t * (3 - 2 * t);
    return blendFrom + (blendTo - blendFrom) * eased;
  };

  const setSpeakTarget = (target) => {
    const now = performance.now();
    const cur = getAlpha(now);
    if (Math.abs(cur - target) < 0.001 && blendTo === target) return;
    blendFrom = cur;
    blendTo = target;
    blendStart = now;
  };

  const passes = [
    { key: "lut", prog: progs.lut, params: SUPER8_PRESET.filters.lut, usesLut: true },
    { key: "instagram", prog: progs.instagram, params: SUPER8_PRESET.filters.instagram },
    { key: "super8", prog: progs.super8, params: SUPER8_PRESET.filters.super8 },
    { key: "rgbShift", prog: progs.rgbShift, params: SUPER8_PRESET.filters.rgbShift },
  ];

  const startTime = performance.now();
  canvas.hidden = false;

  const render = (now) => {
    requestAnimationFrame(render);
    if (!idleVideo || idleVideo.readyState < 2 || !idleVideo.videoWidth) return;

    const alpha = getAlpha(now);
    const t = (now - startTime) * 0.001;

    gl.viewport(0, 0, W, H);
    gl.bindVertexArray(vao);

    let readTex = sourceTex;
    let writeFbo = ping;
    let otherFbo = pong;

    if (alpha > 0.001 && alpha < 0.999) {
      gl.bindTexture(gl.TEXTURE_2D, sourceTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, idleVideo);

      gl.bindTexture(gl.TEXTURE_2D, blendTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, liveCanvas);

      gl.bindFramebuffer(gl.FRAMEBUFFER, writeFbo.fbo);
      gl.useProgram(progs.blend);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sourceTex);
      gl.uniform1i(gl.getUniformLocation(progs.blend, "u_tex"), 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, blendTex);
      gl.uniform1i(gl.getUniformLocation(progs.blend, "u_blendTex"), 1);
      gl.uniform1f(gl.getUniformLocation(progs.blend, "u_alpha"), alpha);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      readTex = writeFbo.tex;
      const tmp = writeFbo; writeFbo = otherFbo; otherFbo = tmp;
    } else {
      const src = alpha >= 0.999 ? liveCanvas : idleVideo;
      gl.bindTexture(gl.TEXTURE_2D, sourceTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    }

    // 2x super-resolution before the film passes
    if (sr) {
      readTex = sr.run(readTex);
      writeFbo = hiPing; otherFbo = hiPong;
      gl.bindVertexArray(vao);
    }
    gl.viewport(0, 0, outW, outH);

    for (let i = 0; i < passes.length; i++) {
      const pass = passes[i];
      const isLast = i === passes.length - 1;
      gl.bindFramebuffer(gl.FRAMEBUFFER, isLast ? null : writeFbo.fbo);
      gl.useProgram(pass.prog);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, readTex);
      gl.uniform1i(gl.getUniformLocation(pass.prog, "u_tex"), 0);
      // Halation/blur offsets are in look-resolution pixels (512), not render pixels.
      gl.uniform2f(gl.getUniformLocation(pass.prog, "u_res"), W, H);
      gl.uniform1f(gl.getUniformLocation(pass.prog, "u_time"), t);
      const fs = gl.getUniformLocation(pass.prog, "u_fragScale");
      if (fs) gl.uniform1f(fs, W / outW);

      if (pass.usesLut) {
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_3D, lutTex);
        gl.uniform1i(gl.getUniformLocation(pass.prog, "u_lut"), 1);
        gl.uniform1f(gl.getUniformLocation(pass.prog, "u_lutSize"), lut.size);
      }

      for (const [k, v] of Object.entries(pass.params)) {
        const loc = gl.getUniformLocation(pass.prog, "u_" + k);
        if (loc) gl.uniform1f(loc, Number(v));
      }

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      if (!isLast) {
        readTex = writeFbo.tex;
        const tmp = writeFbo; writeFbo = otherFbo; otherFbo = tmp;
      }
    }

    gl.bindVertexArray(null);
  };

  requestAnimationFrame(render);
  return { setSpeakTarget, enableSR, disableSR, get srActive() { return !!sr; } };
}
