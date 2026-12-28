// The flower under a sun that can be moved, with the shadows it casts (relighting/yellow_flower/export_sun.py makes the data).
// Paint, fine relief and the strength of sun and shade were worked out from the photographs: under the photographs' own sun, a
// petal looks as it does in them. Everything is lit here, in every frame; nothing is baked but how open each place is to the sky.
import { M4, SHADERS, SRGB } from "./gpu.js";

const SIZE = 2048;                       // the shadow map's side
const MAP = 4;                           // the most light that the light field's light picture can hold
/** x with A x = b, for three rows A. */
function solve3(A, b) {
  const det = (a, b, c) => a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]), d = det(...A);
  return [0, 1, 2].map(k => det(...A.map((r, i) => r.map((v, j) => j === k ? b[i] : v))) / d);
}
const LIGHTING = `uniform highp sampler2DShadow shadows; uniform mat4 toSun; uniform vec3 sun, SUN, SHADE; uniform float mm, exposure, soft, fill, unlit, shadowy;
  ${SRGB}
  float reached(vec3 p, vec3 n){ p+=(n*sign(dot(n,sun))*.14+sun*.16)*mm; vec3 q=(toSun*vec4(p,1.)).xyz*.5+.5; if(any(greaterThan(abs(q-.5),vec3(.5)))) return 1.;
    float a=6.2832*fract(52.9829*fract(dot(floor(gl_FragCoord.xy),vec2(.06711,.00584)))), s=0.; vec2 d=vec2(cos(a),sin(a))*soft;
    for(int i=0;i<8;i++){ s+=texture(shadows,vec3(q.xy+d*sqrt((float(i)+.5)/8.),q.z)); d=mat2(-.7374,.6755,-.6755,-.7374)*d; }
    return mix(1.,s/8.,shadowy); }
  vec3 through(float l){ return max(-l,0.)*.5*vec3(1.,.8,.3); }        // of light from behind a petal
  vec3 film(vec3 c){ c*=exposure; c=mix(c,1.-.2*exp((.8-c)/.2),step(.8,c)); return srgb(c); }`;       // each colour fills up by itself, as in the camera
Object.assign(SHADERS, {
  sunFlower: [`in vec4 pos; in vec4 nor, col; in vec2 uvs; uniform mat4 VPM; uniform float reach; out vec3 p; out vec4 n, c; out vec2 uv;
    void main(){ p=pos.xyz*reach; n=nor; c=col; uv=uvs; gl_Position=VPM*vec4(p,1.); }`,
    `in vec3 p; in vec4 n, c; in vec2 uv; uniform sampler2D petals; uniform vec3 PAINT, eye; uniform float petal, floor_, map; out vec4 o; ${LIGHTING}
    void main(){ if(p.z>floor_) discard; vec3 N, paint, shade=SHADE; float open=1., under=1.;
      if(petal>.5){ N=normalize(texture(petals,vec2(uv.x,uv.y*.5)).rgb*2.-1.); vec3 q=texture(petals,vec2(uv.x,.5+uv.y*.5)).rgb;
        paint=PAINT*exp((q.r*2.-1.)*vec3(.35,1.,1.6)); open=.4+.6*q.g/.84; under=.4+.6*q.b/.84; }
      else { N=normalize(n.xyz); paint=linear(c.rgb); open=.45+.75*clamp(n.w,0.,1.); under=open; if(petal<-.5) shade=vec3(.30,.28,.25)*fill; }
      if(unlit>.5){ o=vec4(srgb(paint),1.); return; }
      bool away=dot(N,eye-p)<0.; if(away){ N=-N; open=under; }
      float l=dot(N,sun), v=reached(p,N);
      vec3 more=petal>.5?through(l):petal>-.5?vec3(.16,.13,.05)*(.4+.6*open):vec3(.03);      // florets are full of scattered light
      vec3 light=shade*open+SUN*v*(max(l,0.)+more);
      if(map>0.){ if(petal>.5) light*=paint/PAINT; o=vec4(sqrt(light/map),1.); return; }        // for the light field: light only, with the veins
      o=vec4(film(paint*light),1.); }`],
  sunPaper: [`uniform mat4 VPM; uniform vec4 sheet; uniform float Z; out vec3 p; void main(){ p=vec3(mix(sheet.xz,sheet.yw,vec2(gl_VertexID&1,gl_VertexID>>1)),Z); gl_Position=VPM*vec4(p,1.); }`,
    `in vec3 p; uniform vec4 sheet; out vec4 o; ${LIGHTING}
    void main(){ vec3 n=vec3(0.,0.,-1.), S=SUN/vec3(2.08,2.36,2.37)*2.26; float near=1.-.45*exp(-dot(p.xy,p.xy)*9.);           // under the head less of the sky is seen
      o=vec4(film(.72*(vec3(.118,.112,.108)*fill*near+S*max(dot(n,sun),0.)*reached(p,n))),1.); }`],
  // ---- the light field under this sun: its pictures without light, times the light that the model gets, as the middle photograph sees it
  sunFieldSheet: [`uniform mat4 VPM; uniform vec3 corner[4]; out vec2 uv; out vec3 p; void main(){ p=corner[gl_VertexID]; uv=vec2(gl_VertexID&1,gl_VertexID>>1); gl_Position=VPM*vec4(p,1.); }`,
    `in vec2 uv; in vec3 p; uniform sampler2D plate; uniform float map; out vec4 o; ${LIGHTING}
    void main(){ vec3 n=vec3(0.,0.,-1.), S=SUN/vec3(2.08,2.36,2.37)*2.26, b=linear(texture(plate,uv).rgb); b/=max(b.r,.2);
      o=vec4(film(.72*b*(vec3(.118,.112,.108)*fill*(1.-.45*exp(-dot(p.xy,p.xy)*9.))+S*max(dot(n,sun),0.)*reached(p,n))),1.);
      o.rgb=mix(vec3(.16,.19,.07),o.rgb,smoothstep(.2,.24,length(p.xy))); }`],          // a hole beside the disc shows the receptacle, not the sheet
  sunField: [`in vec3 pos; uniform mat4 VPM; uniform mat4x3 to, mid; out vec3 q, k; void main(){ q=to*vec4(pos,1.); k=mid*vec4(pos,1.); gl_Position=VPM*vec4(pos,1.); }`,
    `in vec3 q, k; uniform mediump sampler2DArray pic; uniform sampler2D lights; uniform float layer, map; uniform vec3 even; out vec4 o; ${LIGHTING}
    void main(){ vec3 a=texture(pic,vec3(q.xy/q.z,layer)).rgb; float m=smoothstep(.3,.7,(max(a.r,a.g)-a.b)/max(max(a.r,a.g),.05)); if(m<.04) discard;     // (no dark places here that could be mistaken for paper)
      vec2 p=k.xy/k.z; vec4 l=vec4(0.); for(int i=0;i<6;i++){ l=textureLod(lights,p,float(i)); if(l.a>.6) break; }     // just off the model: the light next to it
      l.rgb/=max(l.a,.01); o=vec4(film(linear(a)*even*l.rgb*l.rgb*map),m); }`],
  // ---- splats: colour and shadow for each one, then as in gpu.js
  sunSplat: [`in uint id; uniform highp usampler2D data; uniform mediump sampler2D look; uniform mat4 VM, P; uniform vec2 view; uniform vec3 eye; uniform float floor_; out vec2 q; out vec4 c;
    ${LIGHTING.replace("floor(gl_FragCoord.xy)", "vec2(float(id&255u),float(id>>8))")}
    vec4 at(int row, int k){ return texelFetch(look,ivec2(k&1023,(k>>10)*4+row),0); }
    void main(){ int i=int(id), k=i*2; uvec4 a=texelFetch(data,ivec2(k&2047,k>>11),0), b=texelFetch(data,ivec2((k+1)&2047,k>>11),0);
      vec3 x=uintBitsToFloat(a.xyz); vec4 p=VM*vec4(x,1.); vec2 u0=unpackHalf2x16(b.x), u1=unpackHalf2x16(b.y), u2=unpackHalf2x16(b.z);
      q=vec2(0.); c=vec4(0.); if(p.z>-.02||x.z>floor_){ gl_Position=vec4(2.,2.,2.,1.); return; }
      mat3 S=mat3(u0.x,u0.y,u1.x, u0.y,u1.y,u2.x, u1.x,u2.x,u2.y)*1e-4, R=mat3(VM); S=R*S*transpose(R);
      float fx=P[0][0]*view.x*0.5, fy=P[1][1]*view.y*0.5, z=-p.z;
      vec3 jx=vec3(fx/z,0.,fx*p.x/(z*z)), jy=vec3(0.,fy/z,fy*p.y/(z*z)); vec3 Sx=S*jx, Sy=S*jy;
      float A=dot(jx,Sx)+0.1, B=dot(jx,Sy), C=dot(jy,Sy)+0.1, m=0.5*(A+C), d=sqrt(max(0.25*(A-C)*(A-C)+B*B,1e-9));
      vec2 e=abs(B)>1e-6?normalize(vec2(B,m+d-A)):(A>=C?vec2(1.,0.):vec2(0.,1.)), s=min(sqrt(max(vec2(m+d,m-d),0.)),vec2(400.));
      vec4 N4=at(0,i), up=at(1,i), low=at(2,i), sky=at(3,i); vec3 N=normalize(N4.xyz*2.-1.); int kind=int(sky.b*255.+.5);
      bool away=dot(N,eye-x)<0.; if(away) N=-N; vec3 paint=linear(away?low.rgb:up.rgb), shade=SHADE; float w=away?sky.g:sky.r, open=kind==0?.4+.6*w/.84:.45+.75*w, l=dot(N,sun); if(kind==2) shade=vec3(.30,.28,.25)*fill;
      vec3 more=kind==0?through(l):kind==1?vec3(.16,.13,.05)*(.4+.6*open):vec3(.03);
      c=vec4(unlit>.5?srgb(paint):film(paint*(shade*open+SUN*reached(x,N)*(max(l,0.)+more))),up.a);
      q=(vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.)*2.8; vec4 g=P*p; g.xy+=(e*s.x*q.x+vec2(-e.y,e.x)*s.y*q.y)*2./view*g.w; gl_Position=g; }`,
    SHADERS.splat[1]],
  sunDepth: [`in vec4 pos; uniform mat4 toSun; uniform float reach; out float z; void main(){ z=pos.z*reach; gl_Position=toSun*vec4(pos.xyz*reach,1.); }`,
    `in float z; uniform float floor_; void main(){ if(z>floor_) discard; }`],
});

export class SunFlower {
  constructor(gpu, meta, raw, petals) {
    const gl = gpu.gl, n = meta.vertices;
    Object.assign(this, { gpu, meta, home: meta.sun, key: "", power: 1, fill: 1, colour: [1, 1, 1], unlit: false, shadowy: 1 });
    const attr = (i, data, size, type, norm) => { gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, size, type, norm, 0, 0); };
    const P = this.P = new Int16Array(raw, 0, 4 * n), index = new Uint32Array(raw, 20 * n, 3 * meta.triangles);
    this.array = gl.createVertexArray(); gl.bindVertexArray(this.array);
    attr(0, P, 4, gl.SHORT, true); attr(1, new Int8Array(raw, 8 * n, 4 * n), 4, gl.BYTE, true); attr(2, new Uint8Array(raw, 12 * n, 4 * n), 4, gl.UNSIGNED_BYTE, true); attr(3, new Uint16Array(raw, 16 * n, 2 * n), 2, gl.UNSIGNED_SHORT, true);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.hull = []; for (let i = 0; i < n; i += 37) this.hull.push([P[4 * i], P[4 * i + 1], P[4 * i + 2]].map(v => v / 32767 * meta.reach));
    this.petals = gpu.texture(gl.TEXTURE_2D, gl.LINEAR, gl.LINEAR_MIPMAP_LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, petals); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, 2);                 // further down, neighbouring petals would mix
    const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
    if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 4);
    this.depth = gpu.texture(gl.TEXTURE_2D, gl.LINEAR);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SIZE, SIZE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    this.frame = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.frame);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.depth, 0); gl.drawBuffers([gl.NONE]); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gpu.bytes += 20 * n + index.byteLength + petals.width * petals.height * 5.4 + SIZE * SIZE * 4;
  }
  floor(paper) { return paper ? this.meta.ground : 99; }
  /** Draws the shadow map if the sun (a direction in the room) has moved against the flower placed by M. Call before the eyes are drawn. */
  prepare(sun, M, paper) {
    const { gpu, meta } = this, gl = gpu.gl, k = Math.hypot(M[0], M[1], M[2]);
    const s = this.sun = [0, 1, 2].map(c => (M[4 * c] * sun[0] + M[4 * c + 1] * sun[1] + M[4 * c + 2] * sun[2]) / k), key = s.map(v => v.toFixed(4)).join() + paper;
    const lamp = [this.power, this.fill, this.colour].join();
    if (lamp !== this.lamp) { this.lamp = lamp; this.lightsDone = false; }
    if (key === this.key) return;
    this.key = key;
    const norm = v => { const l = Math.hypot(...v); return v.map(x => x / l); }, cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const x = norm(cross(Math.abs(s[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0], s)), y = cross(s, x), rows = [x, y, s.map(v => -v)], lo = [9, 9, 9], hi = [-9, -9, -9];
    for (const p of this.hull) if (p[2] < this.floor(paper) + 0.02) rows.forEach((r, i) => { const v = r[0] * p[0] + r[1] * p[1] + r[2] * p[2]; lo[i] = Math.min(lo[i], v); hi[i] = Math.max(hi[i], v); });
    const m = new Float32Array(16); m[15] = 1;
    let widest = 0;
    rows.forEach((r, i) => { const pad = 0.03, a = lo[i] - pad, b = hi[i] + (i === 2 ? 3 : pad); if (i < 2) widest = Math.max(widest, b - a); for (let c = 0; c < 3; c++) m[4 * c + i] = 2 * r[c] / (b - a); m[12 + i] = -(a + b) / (b - a); });
    this.toSun = m; this.soft = 0.16 * meta.unit / widest;                   // a sixth of a millimetre: about the sun's own blur
    const u = gpu.use("sunDepth");
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.frame); gl.viewport(0, 0, SIZE, SIZE); gl.enable(gl.DEPTH_TEST); gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(u.toSun, false, m); gl.uniform1f(u.reach, meta.reach); gl.uniform1f(u.floor_, this.floor(paper));
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 2);
    gl.bindVertexArray(this.array); gl.drawElements(gl.TRIANGLES, 3 * meta.triangles, gl.UNSIGNED_INT, 0); gl.bindVertexArray(null);
    gl.disable(gl.POLYGON_OFFSET_FILL); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.lightsDone = false;
  }
  /** The camera's exposure: 1 under the photographs' sun, 18 degrees above the paper, and less under a higher one. */
  exposure() { const lit = f => 0.214 + 2.36 * f; return lit(0.35) / lit(Math.max(0.35, Math.abs(this.sun[2]))); }
  light(u, VPM) {
    const { gpu, meta } = this, gl = gpu.gl;
    gl.uniformMatrix4fv(u.VPM, false, VPM); gl.uniformMatrix4fv(u.toSun, false, this.toSun); gl.uniform3fv(u.sun, this.sun); gl.uniform3fv(u.SUN, meta.SUN.map((v, i) => v * this.power * this.colour[i])); gl.uniform3fv(u.SHADE, meta.SHADE.map(v => v * this.fill));
    gl.uniform1f(u.mm, meta.unit); gl.uniform1f(u.exposure, this.exposure()); gl.uniform1f(u.soft, this.soft); gl.uniform1i(u.shadows, 1); gl.uniform1f(u.fill, this.fill); gl.uniform1f(u.unlit, +this.unlit); gl.uniform1f(u.shadowy, this.shadowy); gl.uniform1f(u.map, MAP);
    gpu.bind(1, gl.TEXTURE_2D, this.depth);
  }
  flower(VPM, eye, paper, map) {
    const { gpu, meta } = this, gl = gpu.gl, u = gpu.use("sunFlower");
    this.light(u, VPM); gl.uniform1f(u.map, map);
    gpu.bind(0, gl.TEXTURE_2D, this.petals); gl.uniform1i(u.petals, 0); gl.uniform3fv(u.PAINT, meta.PAINT); gl.uniform3fv(u.eye, eye); gl.uniform1f(u.reach, meta.reach); gl.uniform1f(u.floor_, this.floor(paper));
    gl.bindVertexArray(this.array);
    for (const [kind, a, b] of [[1, 0, meta.petals], [0, meta.petals, meta.florets], [-1, meta.florets, meta.triangles]]) { gl.uniform1f(u.petal, kind); gl.drawElements(gl.TRIANGLES, 3 * (b - a), gl.UNSIGNED_INT, 12 * a); }
    gl.bindVertexArray(null);
  }
  sheet(VPM) {
    const { gpu, meta } = this, gl = gpu.gl, u = gpu.use("sunPaper");
    this.light(u, VPM); gl.uniform4fv(u.sheet, meta.sheet); gl.uniform1f(u.Z, meta.ground); gl.bindVertexArray(gpu.empty); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.bindVertexArray(null);
  }
  /** The light on the flower as the middle photograph sees it (to: from a place to a point of that picture). After prepare(). */
  prepareField(to) {
    if (this.lightsDone) return;
    const { gpu } = this, gl = gpu.gl, W = 1152, H = 1536;
    if (!this.lights) {
      this.lights = gpu.texture(gl.TEXTURE_2D, gl.LINEAR, gl.LINEAR_MIPMAP_NEAREST); gl.texStorage2D(gl.TEXTURE_2D, 7, gl.RGBA8, W, H);
      const z = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, z); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, W, H);
      this.lightFrame = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.lightFrame);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.lights, 0); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, z);
    }
    // to = rows u, v, w (12 numbers, column by column): clip x = 2u - w, y = 2v - w, and depth grows with w, the distance
    const m = new Float32Array(16), w = c => to[3 * c + 2], far = Math.abs(w(3)), sign = Math.sign(w(3));
    for (let c = 0; c < 4; c++) { m[4 * c] = sign * (2 * to[3 * c] - w(c)); m[4 * c + 1] = sign * (2 * to[3 * c + 1] - w(c)); m[4 * c + 2] = sign * w(c) * 5 - (c === 3 ? 5 * far : 0); m[4 * c + 3] = sign * w(c); }
    const eye = solve3([0, 1, 2].map(r => [to[r], to[3 + r], to[6 + r]]), [-to[9], -to[10], -to[11]]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.lightFrame); gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.enable(gl.DEPTH_TEST); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    this.flower(m, eye, true, MAP);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gpu.bind(0, gl.TEXTURE_2D, this.lights); gl.generateMipmap(gl.TEXTURE_2D);
    this.mid = to; this.lightsDone = true;
  }
  /** Picture i of store s through the height of the flower, f: the clean light field of gpu.js. */
  drawField(f, s, i, VPM, to, paper) {
    const { gpu } = this, gl = gpu.gl;
    if (!this.lightsDone) return;
    let u;
    if (paper) {
      u = gpu.use("sunFieldSheet"); this.light(u, VPM);
      gl.uniform3fv(u.corner, f.corners); gpu.bind(0, gl.TEXTURE_2D, f.sheet); gl.uniform1i(u.plate, 0); gl.bindVertexArray(gpu.empty); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    u = gpu.use("sunField"); this.light(u, VPM);
    gl.uniformMatrix4x3fv(u.to, false, to); gl.uniformMatrix4x3fv(u.mid, false, this.mid); gl.uniform1f(u.layer, i); gl.uniform3fv(u.even, this.meta.even);
    gpu.bind(0, gl.TEXTURE_2D_ARRAY, s.tex); gl.uniform1i(u.pic, 0); gpu.bind(2, gl.TEXTURE_2D, this.lights); gl.uniform1i(u.lights, 2);
    gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE);
    gl.bindVertexArray(f.mesh); gl.drawElements(gl.TRIANGLES, f.count, gl.UNSIGNED_INT, 0); gl.disable(gl.BLEND); gl.bindVertexArray(null);
  }
  /** Splats: n, then places (float32), covariances (6 float16 x 1e4), and four rows of four bytes: normal; upper paint, opacity; lower paint; openness to both sides, kind. */
  loadSplats(raw) {
    const gl = this.gpu.gl, n = new Uint32Array(raw, 0, 1)[0], P = new Float32Array(raw, 4, 3 * n), C = new Uint16Array(raw, 4 + 12 * n, 6 * n), B = new Uint8Array(raw, 4 + 24 * n, 16 * n);
    const h = Math.ceil(2 * n / 2048), data = new Uint32Array(2048 * h * 4), f = new Float32Array(data.buffer), rows = Math.ceil(n / 1024), look = new Uint8Array(1024 * 4 * rows * 4);
    for (let i = 0; i < n; i++) {
      f.set(P.subarray(3 * i, 3 * i + 3), 8 * i); for (let k = 0; k < 3; k++) data[8 * i + 4 + k] = C[6 * i + 2 * k] | C[6 * i + 2 * k + 1] << 16;
      for (let r = 0; r < 4; r++) look.set(B.subarray(4 * n * r + 4 * i, 4 * n * r + 4 * i + 4), (((i >> 10) * 4 + r) * 1024 + (i & 1023)) * 4);
    }
    const sp = this.splat = { n, shown: 0, places: P.slice(), order: gl.createBuffer(), array: gl.createVertexArray() };
    sp.data = this.gpu.texture(gl.TEXTURE_2D, gl.NEAREST); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, 2048, h, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, data);
    sp.look = this.gpu.texture(gl.TEXTURE_2D, gl.NEAREST); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1024, 4 * rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, look);
    gl.bindVertexArray(sp.array); gl.bindBuffer(gl.ARRAY_BUFFER, sp.order); gl.enableVertexAttribArray(0); gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(0, 1); gl.bindVertexArray(null);
    this.gpu.bytes += data.byteLength + look.byteLength + 4 * n;
  }
  sorted(order) { const gl = this.gpu.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.splat.order); gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW); this.splat.shown = order.length; }
  drawSplats(P, V, M, view, paper) {
    const { gpu, splat: sp } = this, gl = gpu.gl;
    if (!this.toSun || !sp || !sp.shown) return;
    const VM = M4.mul(V, M), VPM = M4.mul(P, VM), eye = M4.apply(M4.rigidInverse(VM), [0, 0, 0]);
    paper = paper && eye[2] < this.meta.ground;
    if (paper) this.sheet(VPM);
    const u = gpu.use("sunSplat"); this.light(u, VPM);
    gl.uniformMatrix4fv(u.VM, false, VM); gl.uniformMatrix4fv(u.P, false, P); gl.uniform2f(u.view, ...view); gl.uniform3fv(u.eye, eye); gl.uniform1f(u.floor_, this.floor(paper));
    gpu.bind(0, gl.TEXTURE_2D, sp.data); gl.uniform1i(u.data, 0); gpu.bind(2, gl.TEXTURE_2D, sp.look); gl.uniform1i(u.look, 2);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    gl.bindVertexArray(sp.array); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, sp.shown);
    gl.disable(gl.BLEND); gl.depthMask(true); gl.bindVertexArray(null);
  }
  draw(P, V, M, paper) {
    if (!this.toSun) return;
    const { meta } = this, VM = M4.mul(V, M), VPM = M4.mul(P, VM), eye = M4.apply(M4.rigidInverse(VM), [0, 0, 0]);
    paper = paper && eye[2] < meta.ground;                                  // from below, the sheet would hide everything
    this.flower(VPM, eye, paper, 0);
    if (paper) this.sheet(VPM);
  }
}
