// The flower under a sun that can be moved, with the shadows it casts (relighting/yellow_flower/export_sun.py makes the data).
// Paint, fine relief and the strength of sun and shade were worked out from the photographs: under the photographs' own sun, a
// petal looks as it does in them. Everything is lit here, in every frame; nothing is baked but how open each place is to the sky.
import { M4, SHADERS, SRGB } from "./gpu.js";

const SIZE = 2048;                       // the shadow map's side
const LIGHTING = `uniform highp sampler2DShadow shadows; uniform mat4 toSun; uniform vec3 sun, SUN, SHADE; uniform float mm, exposure, soft;
  ${SRGB}
  float reached(vec3 p, vec3 n){ p+=(n*sign(dot(n,sun))*.14+sun*.16)*mm; vec3 q=(toSun*vec4(p,1.)).xyz*.5+.5; if(any(greaterThan(abs(q-.5),vec3(.5)))) return 1.;
    float a=6.2832*fract(52.9829*fract(dot(floor(gl_FragCoord.xy),vec2(.06711,.00584)))), s=0.; vec2 d=vec2(cos(a),sin(a))*soft;
    for(int i=0;i<8;i++){ s+=texture(shadows,vec3(q.xy+d*sqrt((float(i)+.5)/8.),q.z)); d=mat2(-.7374,.6755,-.6755,-.7374)*d; }
    return s/8.; }
  vec3 film(vec3 c){ c*=exposure; c=mix(c,1.-.2*exp((.8-c)/.2),step(.8,c)); return srgb(c); }`;       // each colour fills up by itself, as in the camera
Object.assign(SHADERS, {
  sunFlower: [`in vec4 pos; in vec4 nor, col; in vec2 uvs; uniform mat4 VPM; uniform float reach; out vec3 p; out vec4 n, c; out vec2 uv;
    void main(){ p=pos.xyz*reach; n=nor; c=col; uv=uvs; gl_Position=VPM*vec4(p,1.); }`,
    `in vec3 p; in vec4 n, c; in vec2 uv; uniform sampler2D petals; uniform vec3 PAINT, eye; uniform float petal, floor_; out vec4 o; ${LIGHTING}
    void main(){ if(p.z>floor_) discard; vec3 N, paint, shade=SHADE; float open=1., under=1.;
      if(petal>.5){ N=normalize(texture(petals,vec2(uv.x,uv.y*.5)).rgb*2.-1.); vec3 q=texture(petals,vec2(uv.x,.5+uv.y*.5)).rgb;
        paint=PAINT*exp((q.r*2.-1.)*vec3(.35,1.,1.6)); open=.4+.6*q.g/.84; under=.4+.6*q.b/.84; }
      else { N=normalize(n.xyz); paint=linear(c.rgb); open=.45+.75*clamp(n.w,0.,1.); under=open; if(petal<-.5) shade=vec3(.30,.28,.25); }
      bool away=dot(N,eye-p)<0.; if(away){ N=-N; open=under; }
      float l=dot(N,sun), v=reached(p,N);
      vec3 through=petal>.5?max(-l,0.)*.5*vec3(1.,.8,.3):petal>-.5?vec3(.16,.13,.05)*(.4+.6*open):vec3(.03);      // florets are full of scattered light
      o=vec4(film(paint*(shade*open+SUN*v*(max(l,0.)+through))),1.); }`],
  sunPaper: [`uniform mat4 VPM; uniform vec4 sheet; uniform float Z; out vec3 p; void main(){ p=vec3(mix(sheet.xz,sheet.yw,vec2(gl_VertexID&1,gl_VertexID>>1)),Z); gl_Position=VPM*vec4(p,1.); }`,
    `in vec3 p; uniform vec4 sheet; out vec4 o; ${LIGHTING}
    void main(){ vec3 n=vec3(0.,0.,-1.), S=vec3(dot(SUN,vec3(1./3.)))*vec3(1.02,1.,.97); float near=1.-.45*exp(-dot(p.xy,p.xy)*9.);           // under the head less of the sky is seen
      o=vec4(film(.72*(vec3(.118,.112,.108)*near+S*max(dot(n,sun),0.)*reached(p,n))),1.); }`],
  sunDepth: [`in vec4 pos; uniform mat4 toSun; uniform float reach; out float z; void main(){ z=pos.z*reach; gl_Position=toSun*vec4(pos.xyz*reach,1.); }`,
    `in float z; uniform float floor_; void main(){ if(z>floor_) discard; }`],
});

export class SunFlower {
  constructor(gpu, meta, raw, petals) {
    const gl = gpu.gl, n = meta.vertices;
    Object.assign(this, { gpu, meta, home: meta.sun, key: "" });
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
  }
  draw(P, V, M, paper) {
    if (!this.toSun) return;
    const { gpu, meta } = this, gl = gpu.gl, VM = M4.mul(V, M), VPM = M4.mul(P, VM), eye = M4.apply(M4.rigidInverse(VM), [0, 0, 0]);
    paper = paper && eye[2] < meta.ground;                                  // from below, the sheet would hide everything
    // The exposure follows the sun as a camera's would: under the photographs' sun, 18 degrees above the paper, it is 1.
    const lit = f => 0.214 + 2.36 * f, exposure = lit(0.35) / lit(Math.max(0.35, Math.abs(this.sun[2])));
    const light = u => {
      gl.uniformMatrix4fv(u.VPM, false, VPM); gl.uniformMatrix4fv(u.toSun, false, this.toSun); gl.uniform3fv(u.sun, this.sun); gl.uniform3fv(u.SUN, meta.SUN); gl.uniform3fv(u.SHADE, meta.SHADE);
      gl.uniform1f(u.mm, meta.unit); gl.uniform1f(u.exposure, exposure); gl.uniform1f(u.soft, this.soft); gl.uniform1i(u.shadows, 1);
    };
    gpu.bind(1, gl.TEXTURE_2D, this.depth); gpu.bind(0, gl.TEXTURE_2D, this.petals);
    let u = gpu.use("sunFlower"); light(u);
    gl.uniform1i(u.petals, 0); gl.uniform3fv(u.PAINT, meta.PAINT); gl.uniform3fv(u.eye, eye); gl.uniform1f(u.reach, meta.reach); gl.uniform1f(u.floor_, this.floor(paper));
    gl.bindVertexArray(this.array);
    for (const [kind, a, b] of [[1, 0, meta.petals], [0, meta.petals, meta.florets], [-1, meta.florets, meta.triangles]]) { gl.uniform1f(u.petal, kind); gl.drawElements(gl.TRIANGLES, 3 * (b - a), gl.UNSIGNED_INT, 12 * a); }
    if (paper) { u = gpu.use("sunPaper"); light(u); gl.uniform4fv(u.sheet, meta.sheet); gl.uniform1f(u.Z, meta.ground); gl.bindVertexArray(gpu.empty); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }
    gl.bindVertexArray(null);
  }
}
