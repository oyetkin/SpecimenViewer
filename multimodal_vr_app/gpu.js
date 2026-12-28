// Drawing: the pictures (GPU-compressed or as tiles) and the live flower (mesh, lines, points, splats), plain WebGL2.
// One frame of reference for all of them, the scan camera's: x right, y down, z away, the photograph 2 units tall and
// D units off. `room` places it: on the page in front of the scan camera itself, in VR as a thing in the room.

export const M4 = {                      // column-major 4x4
  mul(a, b) { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; },
  apply(m, p) { return [0, 1, 2].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]); },
  rigidInverse(m) {                      // of rotation x uniform scale + shift
    const s = m[0] * m[0] + m[1] * m[1] + m[2] * m[2], o = new Float32Array(16);
    for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) o[c * 4 + r] = m[r * 4 + c] / s; }
    for (let r = 0; r < 3; r++) o[12 + r] = -(o[r] * m[12] + o[4 + r] * m[13] + o[8 + r] * m[14]);
    o[15] = 1; return o;
  }
};
const RAD = Math.PI / 180;

/** The turning flower in the scan camera's frame: tilt * elevation * spin, then the axis' place. */
export function specimenMatrix(rig, spinDeg, elevDeg) {
  const a = rig.tilt_deg * RAD, e = (rig.elev_deg + elevDeg) * RAD, t = spinDeg * RAD;
  const ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e), ct = Math.cos(t), st = Math.sin(t);
  const X = [[ct, 0, st], [se * st, ce, -se * ct], [-ce * st, se, ce * ct]];          // Rx(e) Ry(t)
  const R = [0, 1, 2].map(c => [ca * X[0][c] - sa * X[1][c], sa * X[0][c] + ca * X[1][c], X[2][c]]);
  return new Float32Array([...R[0], 0, ...R[1], 0, ...R[2], 0, rig.axis_x, 0, 1 / Math.tan(rig.fov_deg * RAD / 2), 1]);
}

export const SRGB = `vec3 srgb(vec3 x){ x=clamp(x,0.,1.); return mix(12.92*x, 1.055*pow(max(x,1e-6),vec3(1./2.4))-0.055, step(0.0031308,x)); }
  vec3 linear(vec3 x){ return mix(x/12.92, pow((x+0.055)/1.055,vec3(2.4)), step(0.04045,x)); }`;

const FIELD = `float colourful(vec3 c){ return clamp((max(c.r,c.g)-c.b)*255./45.-55./45.,0.,1.); }
  uniform mediump sampler2DArray lamps; uniform float lamp; vec3 even(vec3 c, vec2 p){ return (c+4./255.)*exp2(2.-4.*texture(lamps,vec3(clamp(p,0.,1.),lamp)).rgb)-4./255.; }`;       // as in light_field/planar_geometry.py
export const SHADERS = {
  // ---- flat things: panels, labels, dots
  flat: [`in vec3 p; in vec2 t; uniform mat4 VP; out vec2 uv; void main(){ uv=t; gl_Position=VP*vec4(p,1.); }`,
    `in vec2 uv; uniform sampler2D tex; out vec4 o; void main(){ o=texture(tex,uv); if(o.a<.04) discard; }`],
  // ---- one picture on the plane z = Z, enlarged by `grow`; roll turns it upright on the high rings
  block: [`uniform mat4 VP; uniform float grow, Z, aspect; uniform vec2 roll; out vec2 uv;
    void main(){ vec2 c=vec2(gl_VertexID&1, gl_VertexID>>1); vec2 d=(c-0.5)*vec2(aspect,1.);
      gl_Position=VP*vec4(2.*d*grow,Z,1.); d=vec2(roll.x*d.x-roll.y*d.y, roll.y*d.x+roll.x*d.y); uv=d/vec2(aspect,1.)+0.5; }`,
    `in vec2 uv; uniform mediump sampler2DArray pic; uniform float layer; out vec4 o; void main(){ o=vec4(texture(pic,vec3(uv,layer)).rgb,1.); }`],
  // ---- a photograph laid on the plane of the paper, seen from anywhere: `to` takes a place to where the photo shows it
  sheet: [`uniform mat4 VPM; uniform vec2 corner[4]; uniform float Z; uniform mat4x3 to; out vec3 q;
    void main(){ vec4 p=vec4(corner[gl_VertexID],Z,1.); q=to*p; gl_Position=VPM*p; }`,
    `in vec3 q; uniform mediump sampler2DArray pic; uniform float layer; out vec4 o; void main(){ o=vec4(texture(pic,vec3(q.xy/q.z,layer)).rgb,1.); }`],
  // ---- the light field. First the sheet: from the photograph where it shows it, elsewhere from `plate`.
  // Each photograph's light is evened out by its lamp picture: the phone's own shadow travelled with it, and two eyes would see two shadows
  fieldSheet: [`uniform mat4 VPM; uniform vec3 corner[4]; uniform mat4x3 to; out vec3 q; out vec2 uv;
    void main(){ vec4 p=vec4(corner[gl_VertexID],1.); uv=vec2(gl_VertexID&1,gl_VertexID>>1); q=to*p; gl_Position=VPM*p; }`,
    `in vec3 q; in vec2 uv; uniform mediump sampler2DArray pic; uniform sampler2D plate; uniform float layer; out vec4 o; ${FIELD}
    void main(){ vec2 p=q.xy/q.z, e=min(p,1.-p)*vec2(textureSize(pic,0)); vec4 b=texture(plate,uv); float y=0.;
      for(int i=0;i<8;i++){ float t=float(i)*.7854; y=max(y,colourful(texture(pic,vec3(p+vec2(cos(t),sin(t))*3.5/vec2(textureSize(pic,0)),layer)).rgb)); }
      o=vec4(mix(b.rgb,even(texture(pic,vec3(p,layer)).rgb,p),b.a*clamp(min(e.x,e.y)/12.,0.,1.)*(1.-smoothstep(0.,.25,y))),1.); }`],
  // ---- then the flower on its depth; on the rim the photograph's colour says what belongs to it
  field: [`in vec3 pos; in float core; uniform mat4 VPM; uniform mat4x3 to; out vec3 q; out float c; void main(){ c=core; q=to*vec4(pos,1.); gl_Position=VPM*vec4(pos,1.); }`,
    `in vec3 q; in float c; uniform mediump sampler2DArray pic; uniform float layer; out vec4 o; ${FIELD}
    void main(){ vec2 p=q.xy/q.z; vec3 a=texture(pic,vec3(p,layer)).rgb; float m=max(smoothstep(.2,.9,colourful(a)),smoothstep(.3,.8,c)); if(m<.04) discard; o=vec4(even(a,p),m); }`],
  tiles: [null,                          // same corners as `block`
    `in vec2 uv; uniform highp usampler2D page; uniform sampler2D pal; uniform int first; uniform ivec2 size; out vec4 o;
    vec3 px(ivec2 p){
      if(any(lessThan(p,ivec2(0)))||any(greaterThanEqual(p,size))) return vec3(0.);
      int k=2*((p.y>>3)*((size.x+7)>>3)+(p.x>>3)); ivec2 q=ivec2(k&1023, first+(k>>10));
      int id=int(texelFetch(page,q,0).r)|int(texelFetch(page,q+ivec2(1,0),0).r)<<8;
      if(id==0) return vec3(0.);
      id--; ivec2 a=ivec2((id&127)*8, first+8+(id>>7)*8)+(p&7);
      return texelFetch(pal,ivec2(int(texelFetch(page,a,0).r),0),0).rgb; }
    void main(){ vec2 f=uv*vec2(size)-0.5; ivec2 i=ivec2(floor(f)); f-=vec2(i);
      o=vec4(mix(mix(px(i),px(i+ivec2(1,0)),f.x), mix(px(i+ivec2(0,1)),px(i+ivec2(1,1)),f.x), f.y),1.); }`],
  // ---- the mesh: paint per pixel, light per vertex and side, between two baked turntable angles
  mesh: [`in vec3 pos; in vec4 uvs; uniform mat4 VPM; out float low, deep; uniform highp sampler2DArray light; uniform vec3 turn; uniform float top;
    out vec4 uv; out vec3 outer, inner;
    vec3 at(int s){ ivec2 p=ivec2(gl_VertexID&1023, gl_VertexID>>10); int n=int(turn.z);
      vec3 a=texelFetch(light,ivec3(p,s*n+int(turn.x)),0).rgb, b=texelFetch(light,ivec3(p,s*n+(int(turn.x)+1)%n),0).rgb;
      return mix(a*a,b*b,turn.y)*top; }
    void main(){ uv=uvs; outer=at(0); inner=at(1); low=pos.y; deep=pos.z; gl_Position=VPM*vec4(pos,1.); }`,
    `in vec4 uv; in vec3 outer, inner; in float low, deep; uniform float cut, floor_; uniform vec3 gain; uniform sampler2D paint; out vec4 o; ${SRGB}
    void main(){ if(low>cut||deep>floor_) discard; vec2 dx=dFdx(uv.xy), dy=dFdy(uv.xy);      // both sides share their scale: no jump in detail at the edge
      vec3 c=textureGrad(paint, gl_FrontFacing?uv.xy:uv.zw, dx, dy).rgb;
      c*=gl_FrontFacing?outer:inner;
      if(gain.x>0.){ c*=gain; float t=max(c.r,max(c.g,c.b)); if(t>.6) c*=(1.-.4*exp((.6-t)/.4))/t; }      // brighter, and bright yellow stays yellow
      o=vec4(srgb(c),1.); }`],
  // ---- fills the depth only, so that lines and points behind a surface are hidden
  depth: [`in vec3 pos; uniform mat4 VPM; out float low; void main(){ low=pos.y; gl_Position=VPM*vec4(pos,1.); }`, `in float low; uniform float cut; out vec4 o; void main(){ if(low>cut) discard; o=vec4(0.); }`],
  lines: [`in vec3 a, b; in vec4 col; uniform mat4 VPM; uniform vec3 eye; uniform vec2 view; uniform float perUnit, width, cut, fade; out vec4 c; out float across, half_;
    void main(){ bool end=gl_VertexID>=2; float side=(gl_VertexID&1)==0?-1.:1.;
      vec4 A=VPM*vec4(a+normalize(eye-a)*0.008,1.), B=VPM*vec4(b+normalize(eye-b)*0.008,1.);
      vec2 d=(B.xy/B.w-A.xy/A.w)*view; float l=length(d); d=l>1e-4?d/l:vec2(1.,0.);
      vec4 q=end?B:A; float w=width*perUnit/q.w, h=max(w,1.0)*0.5; c=vec4(col.rgb,min(1.,0.35+0.65*w)*fade);
      vec2 off=(vec2(-d.y,d.x)*side*(h+0.75)+d*(end?0.4:-0.4)*h)*2./view; across=side*(h+0.75); half_=h;
      gl_Position=max(a.y,b.y)>cut?vec4(2.,2.,2.,1.):q+vec4(off*q.w,0.,0.); }`,
    `in vec4 c; in float across, half_; out vec4 o; void main(){ float k=clamp(half_+0.5-abs(across),0.,1.); if(k<=0.) discard; o=vec4(c.rgb,k*c.a); }`],
  points: [`in vec3 pos; in vec4 nor, col0, col1; uniform mat4 VPM; uniform vec3 eye; uniform float perUnit, width, cut, fade; out vec3 c; out float r;
    void main(){ vec3 v=normalize(eye-pos); bool front=dot(nor.xyz,v)>0.; c=front?col0.rgb:col1.rgb;
      gl_Position=VPM*vec4(pos+v*0.012,1.); if(pos.y>cut||(!front&&nor.w>0.5&&fade==1.)) gl_Position=vec4(2.,2.,2.,1.);
      r=max(1.2,width*perUnit/gl_Position.w); gl_PointSize=r+1.; }`,
    `in vec3 c; in float r; uniform float fade; out vec4 o; void main(){ float d=length(gl_PointCoord-0.5)*(r+1.); float k=clamp(r*0.5+0.5-d,0.,1.); if(k<=0.) discard; o=vec4(c,k*fade); }`],
  // ---- splats: each a soft ellipse, drawn far to near
  splat: [`in uint id; in vec4 col; uniform highp usampler2D data; uniform mat4 VM, P; uniform vec2 view; uniform float cut; out vec2 q; out vec4 c;
    void main(){ int k=int(id)*2; uvec4 a=texelFetch(data,ivec2(k&2047,k>>11),0), b=texelFetch(data,ivec2((k+1)&2047,k>>11),0);
      vec4 p=VM*vec4(uintBitsToFloat(a.xyz),1.); vec2 u0=unpackHalf2x16(b.x), u1=unpackHalf2x16(b.y), u2=unpackHalf2x16(b.z);
      mat3 S=mat3(u0.x,u0.y,u1.x, u0.y,u1.y,u2.x, u1.x,u2.x,u2.y)*1e-4, R=mat3(VM); S=R*S*transpose(R);
      float fx=P[0][0]*view.x*0.5, fy=P[1][1]*view.y*0.5, z=-p.z;
      vec3 jx=vec3(fx/z,0.,fx*p.x/(z*z)), jy=vec3(0.,fy/z,fy*p.y/(z*z)); vec3 Sx=S*jx, Sy=S*jy;
      float A=dot(jx,Sx)+0.1, B=dot(jx,Sy), C=dot(jy,Sy)+0.1, m=0.5*(A+C), d=sqrt(max(0.25*(A-C)*(A-C)+B*B,1e-9));
      vec2 e=abs(B)>1e-6?normalize(vec2(B,m+d-A)):(A>=C?vec2(1.,0.):vec2(0.,1.));
      vec2 s=min(sqrt(max(vec2(m+d,m-d),0.)),vec2(400.)); q=(vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.)*2.8;
      vec4 g=P*p; g.xy+=(e*s.x*q.x+vec2(-e.y,e.x)*s.y*q.y)*2./view*g.w; c=col; gl_Position=z>0.02&&uintBitsToFloat(a.y)<cut?g:vec4(2.,2.,2.,1.); }`,
    `in vec2 q; in vec4 c; out vec4 o; void main(){ float r=dot(q,q); if(r>7.84) discard; float a=c.a*exp(-0.5*r); o=vec4(c.rgb*a,a); }`],
};
SHADERS.tiles[0] = SHADERS.block[0];

const word = new Uint32Array(1), real = new Float32Array(word.buffer);
/** A number as a 16-bit float. */
function half(v) {
  real[0] = v;
  const x = word[0], s = x >>> 16 & 0x8000, e = (x >>> 23 & 255) - 112, m = x & 0x7fffff;
  if (e <= 0) return e < -10 ? s : s | (m | 0x800000) >> (14 - e);
  return e > 30 ? s | 0x7bff : s | e << 10 | m >> 13;
}

const PAGE = 2048, STRIPS = PAGE / 8;    // pages of 256 strips, 1024 pixels wide (see pictures.js)

export class Gpu {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false, xrCompatible: true, powerPreference: "high-performance" });
    if (!gl) throw new Error("This browser has no WebGL 2.");
    this.astc = gl.getExtension("WEBGL_compressed_texture_astc");
    this.bptc = gl.getExtension("EXT_texture_compression_bptc");
    this.programs = {};
    this.empty = gl.createVertexArray();
    this.quads = gl.createVertexArray(); this.quadBuffer = gl.createBuffer();
    gl.bindVertexArray(this.quads); gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer);
    for (const [i, n, at] of [[0, 3, 0], [1, 2, 12]]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 20, at); }
    gl.bindVertexArray(null);
    this.bytes = 0; this.fields = [];
  }
  /** Compiles on first use. Attribute places are fixed by their order in the vertex shader. */
  use(name) {
    const gl = this.gl;
    let p = this.programs[name];
    if (!p) {
      const [vs, fs] = SHADERS[name], prog = gl.createProgram();
      for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
        const s = gl.createShader(type);
        gl.shaderSource(s, "#version 300 es\nprecision highp float; precision highp int;\n" + src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(name + ": " + gl.getShaderInfoLog(s));
        gl.attachShader(prog, s);
      }
      let i = 0;
      for (const [, names] of vs.matchAll(/(?<=^|;)\s*in \w+ ([\w, ]+);/g)) for (const n of names.split(",")) gl.bindAttribLocation(prog, i++, n.trim());
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(name + ": " + gl.getProgramInfoLog(prog));
      p = this.programs[name] = { prog, u: new Proxy({}, { get: (t, k) => k in t ? t[k] : t[k] = gl.getUniformLocation(prog, k) }) };
    }
    gl.useProgram(p.prog);
    return p.u;
  }
  bind(unit, target, tex) { const gl = this.gl; gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(target, tex); }
  texture(target, filter, mip) {
    const gl = this.gl, t = gl.createTexture();
    this.bind(0, target, t);
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, mip || filter); gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  // ---- pictures: a store holds the pictures of one ring
  /** Which blocks this graphics chip reads, for KTX2 files with bx x by blocks: transcoder format number, GL format, bytes. */
  blockFormat(b, w, h) {
    if (this.astc) return { id: { 6: 31, 8: 36 }[b], gl: this.astc[`COMPRESSED_RGBA_ASTC_${b}x${b}_KHR`], bytes: Math.ceil(w / b) * Math.ceil(h / b) * 16 };
    if (this.bptc) return { id: 6, gl: this.bptc.COMPRESSED_RGBA_BPTC_UNORM_EXT, bytes: Math.ceil(w / 4) * Math.ceil(h / 4) * 16 };
    return { id: 13, gl: 0, bytes: w * h * 4 };                             // neither: unpacked
  }
  blockStore(fmt, w, h, n) {
    const gl = this.gl, tex = this.texture(gl.TEXTURE_2D_ARRAY, gl.LINEAR);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, fmt.gl || gl.RGBA8, w, h, n);
    const s = { kind: "block", tex, fmt, w, h, have: new Uint8Array(n), bytes: fmt.bytes * n };
    this.bytes += s.bytes;
    return s;
  }
  tileStore(palette, w, h, n) {
    if (Math.ceil(w / 8) * Math.ceil(h / 8) > 4096) throw new Error("pictures too large for a one-strip tile table");
    return { kind: "tiles", pages: [], used: STRIPS, at: new Int32Array(n), page: new Uint8Array(n), palette, w, h, have: new Uint8Array(n), bytes: 0 };
  }
  putPicture(s, i, data) {
    const gl = this.gl;
    if (s.kind === "block") {
      this.bind(0, gl.TEXTURE_2D_ARRAY, s.tex);
      if (s.fmt.gl) gl.compressedTexSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, s.w, s.h, 1, s.fmt.gl, data);
      else gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, s.w, s.h, 1, gl.RGBA, gl.UNSIGNED_BYTE, data);
    } else {
      const rows = data.length / 1024;
      if (s.used + rows / 8 > STRIPS) {
        const t = this.texture(gl.TEXTURE_2D, gl.NEAREST);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R8UI, 1024, PAGE);
        s.pages.push(t); s.used = 0; s.bytes += 1024 * PAGE; this.bytes += 1024 * PAGE;
      }
      s.page[i] = s.pages.length - 1; s.at[i] = s.used * 8; s.used += rows / 8;
      this.bind(0, gl.TEXTURE_2D, s.pages.at(-1));
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, s.at[i], 1024, rows, gl.RED_INTEGER, gl.UNSIGNED_BYTE, data);
    }
    s.have[i] = 1;
  }
  dropStore(s) {
    for (const t of s.tex ? [s.tex] : s.pages) this.gl.deleteTexture(t);
    this.bytes -= s.bytes;
  }
  paletteTexture(rgb) {
    const gl = this.gl, t = this.texture(gl.TEXTURE_2D, gl.NEAREST), px = new Uint8Array(1024).fill(255);
    for (let i = 0; i < 256; i++) px.set(rgb.slice(3 * i, 3 * i + 3), 4 * i);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return t;
  }
  drawPicture(s, i, VP, D, roll = 0, Z = D, grow = 1) {
    const gl = this.gl, u = this.use(s.kind);
    gl.uniformMatrix4fv(u.VP, false, VP);
    gl.uniform1f(u.grow, grow); gl.uniform1f(u.Z, Z); gl.uniform1f(u.aspect, s.w / s.h); gl.uniform2f(u.roll, Math.cos(roll), Math.sin(roll));
    if (s.kind === "block") { this.bind(0, gl.TEXTURE_2D_ARRAY, s.tex); gl.uniform1i(u.pic, 0); gl.uniform1f(u.layer, i); }
    else {
      this.bind(0, gl.TEXTURE_2D, s.pages[s.page[i]]); this.bind(1, gl.TEXTURE_2D, s.palette);
      gl.uniform1i(u.page, 0); gl.uniform1i(u.pal, 1); gl.uniform1i(u.first, s.at[i]); gl.uniform2i(u.size, s.w, s.h);
    }
    gl.bindVertexArray(this.empty);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  drawSheet(s, i, VPM, place, Z) {
    const gl = this.gl, u = this.use("sheet");
    gl.uniformMatrix4fv(u.VPM, false, VPM); gl.uniform2fv(u.corner, place.corners); gl.uniformMatrix4x3fv(u.to, false, place.to); gl.uniform1f(u.Z, Z);
    this.bind(0, gl.TEXTURE_2D_ARRAY, s.tex); gl.uniform1i(u.pic, 0); gl.uniform1f(u.layer, i);
    gl.bindVertexArray(this.empty); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  // ---- the light field: depth of the flower, the sheet behind it, the light of each photograph
  /** k: 0 the photographs, 1 the clean ones, which use the same depth and need no evening out. */
  loadField(k, { vertices, triangles, corners, lamp }, raw, sheet, lamps) {
    const gl = this.gl, f = this.fields[k] = { corners, count: 3 * triangles, mesh: raw ? gl.createVertexArray() : this.fields[0].mesh };
    if (raw) {
      this.fieldMeta = { vertices, triangles, corners, lamp };
      gl.bindVertexArray(f.mesh);
      [[0, 3, gl.FLOAT, false, new Float32Array(raw, 0, 3 * vertices)], [1, 1, gl.UNSIGNED_BYTE, true, new Uint8Array(raw, 12 * vertices + 12 * triangles, vertices)]].forEach(([i, n, type, norm, data]) => {
        gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, type, norm, 0, 0);
      });
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(raw, 12 * vertices, 3 * triangles), gl.STATIC_DRAW);
  gl.bindVertexArray(null);
    }
    f.sheet = this.texture(gl.TEXTURE_2D, gl.LINEAR, gl.LINEAR_MIPMAP_LINEAR);
    if (lamps) {                         // two pictures, one above the other: colour, and how much of it the photographs saw
      const w = sheet.width, h = sheet.height / 2, pen = new OffscreenCanvas(w, 2 * h).getContext("2d");
      pen.drawImage(sheet, 0, 0);
      const px = pen.getImageData(0, 0, w, h).data, seen = pen.getImageData(0, h, w, h).data;
      for (let i = 0; i < px.length; i += 4) px[i + 3] = seen[i];
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(px.buffer));
    } else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, sheet);
    gl.generateMipmap(gl.TEXTURE_2D);
    if (!lamps) {                        // neutral
      f.lamps = this.texture(gl.TEXTURE_2D_ARRAY, gl.LINEAR); f.even = true;
      gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([128, 128, 128, 255]));
      this.bytes += sheet.width * sheet.height * 5.4;
      return;
    }
    const [w, h] = lamp, n = lamps.height / h, pen = new OffscreenCanvas(w, lamps.height).getContext("2d");
    pen.drawImage(lamps, 0, 0);
    f.lamps = this.texture(gl.TEXTURE_2D_ARRAY, gl.LINEAR);
    gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, w, h, n, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(pen.getImageData(0, 0, w, h * n).data.buffer));
    this.bytes += raw.byteLength + sheet.width * sheet.height * 5.4 + w * h * n * 4;
  }
  /** Picture i of store s, the lamp-th photograph, which sees places as `to` says. */
  drawField(k, s, i, lamp, VPM, to, paper = true) {
    const gl = this.gl, f = this.fields[k];
    if (f.even) lamp = 0;
    this.bind(1, gl.TEXTURE_2D, f.sheet); this.bind(2, gl.TEXTURE_2D_ARRAY, f.lamps); this.bind(0, gl.TEXTURE_2D_ARRAY, s.tex);
    for (const name of paper ? ["fieldSheet", "field"] : ["field"]) {
      const u = this.use(name);
      gl.uniformMatrix4fv(u.VPM, false, VPM); gl.uniformMatrix4x3fv(u.to, false, to); gl.uniform1i(u.pic, 0); gl.uniform1f(u.layer, i);
      gl.uniform1i(u.lamps, 2); gl.uniform1f(u.lamp, lamp);
      if (name === "fieldSheet") {
        gl.uniform3fv(u.corner, f.corners); gl.uniform1i(u.plate, 1);
        gl.bindVertexArray(this.empty); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      } else {
        gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE);
        gl.bindVertexArray(f.mesh); gl.drawElements(gl.TRIANGLES, f.count, gl.UNSIGNED_INT, 0); gl.disable(gl.BLEND);
      }
    }
    gl.bindVertexArray(null);
  }

  // ---- the live flower
  loadLive(L, paint, backdrop, set = "live") {
    const gl = this.gl, A = L.arrays, n = A.position.length / 3;
    const buf = (data, target = gl.ARRAY_BUFFER) => { const b = gl.createBuffer(); gl.bindBuffer(target, b); gl.bufferData(target, data, gl.STATIC_DRAW); return b; };
    const attr = (i, b, size, type, norm, stride, at, each) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, size, type, norm, stride, at); if (each) gl.vertexAttribDivisor(i, 1); };
    const vao = make => { const v = gl.createVertexArray(); gl.bindVertexArray(v); make(); gl.bindVertexArray(null); return v; };
    const pos = buf(A.position), uv = buf(A.uv);
    const live = this[set] = { L, triangles: A.triangles.length, flower: L.flower_indices || A.triangles.length, lines: A.lines.length / 6, points: A.points.length / 3 };
    live.mesh = vao(() => { attr(0, pos, 3, gl.FLOAT, false, 0, 0); attr(1, uv, 4, gl.UNSIGNED_SHORT, true, 0, 0); buf(A.triangles, gl.ELEMENT_ARRAY_BUFFER); });
    const seg = buf(A.lines), segCol = buf(A.lines_colour);
    live.lineArray = vao(() => { attr(0, seg, 3, gl.FLOAT, false, 24, 0, 1); attr(1, seg, 3, gl.FLOAT, false, 24, 12, 1); attr(2, segCol, 4, gl.UNSIGNED_BYTE, true, 0, 0, 1); });
    const pt = buf(A.points), ptN = buf(A.points_normal), ptC = buf(A.points_colour);
    live.pointArray = vao(() => { attr(0, pt, 3, gl.FLOAT, false, 0, 0); attr(1, ptN, 4, gl.BYTE, true, 0, 0); attr(2, ptC, 4, gl.UNSIGNED_BYTE, true, 8, 0); attr(3, ptC, 4, gl.UNSIGNED_BYTE, true, 8, 4); });
    // light: 1024 wide, one array slice per side and turntable angle
    const rows = Math.ceil(n / 1024), slices = 2 * L.angles;
    live.light = this.texture(gl.TEXTURE_2D_ARRAY, gl.NEAREST);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, 1024, rows, slices);
    const rgba = new Uint8Array(1024 * rows * 4);
    for (let s = 0; s < slices; s++) {
      for (let i = 0, k = s * n * 3; i < n; i++, k += 3) { rgba[4 * i] = A.light[k]; rgba[4 * i + 1] = A.light[k + 1]; rgba[4 * i + 2] = A.light[k + 2]; }
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, s, 1024, rows, 1, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    }
    live.paint = this.texture(gl.TEXTURE_2D, gl.LINEAR, gl.LINEAR_MIPMAP_LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, paint);
    gl.generateMipmap(gl.TEXTURE_2D);
    const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
    if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 4);
    this.bytes += 1024 * rows * 4 * slices + paint.width * paint.height * 5.4 + A.position.byteLength + A.uv.byteLength + A.triangles.byteLength;
    if (!backdrop) return;               // (the yellow flower has neither a backdrop nor splats)
    const card = this.blockStore({ gl: 0, bytes: backdrop.width * backdrop.height * 4 }, backdrop.width, backdrop.height, 1);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, card.w, card.h, 1, gl.RGBA, gl.UNSIGNED_BYTE, backdrop);
    live.card = card;
    this.loadSplats(A.splat_position, A.splat);
  }
  loadSplats(P, S) {
    this.live.splat = this.splatArrays(P.length / 3, i => P.subarray(3 * i, 3 * i + 3), i => {
      const b = 56 * i, s = [0, 1, 2].map(k => Math.exp(2 * (S[b + k] / 255 * 8 - 9)) * 1e4);
      let q = [0, 1, 2, 3].map(k => (S[b + 3 + k] - 128) / 127); const l = Math.hypot(...q); q = q.map(v => v / l);
      const [r, x, y, z] = q;
      const R = [[1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y)], [2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x)],
                 [2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)]];
      const c = (a, d) => R[a][0] * R[d][0] * s[0] + R[a][1] * R[d][1] * s[1] + R[a][2] * R[d][2] * s[2];
      return [c(0, 0), c(0, 1), c(0, 2), c(1, 1), c(1, 2), c(2, 2)];
    });
  }
  /** Splats that come with their covariances, in the units of relighting/yellow_flower (H.app: the way from there to here). */
  loadLitSplats(H, raw) {
    const at = {}; let o = 4 + new DataView(raw).getUint32(0, true);
    for (const [k, type, size] of H.arrays) { at[k] = o; o += type === "uint8" ? size : 4 * size; }
    const n = H.n, p = new Float32Array(raw, at.pos, 3 * n), c = new Float32Array(raw, at.cov, 6 * n), s = H.app, k = s * s * 1e4;
    // app = s * (x, -z, y)
    this.clean.splat = this.splatArrays(n, i => [s * p[3 * i], -s * p[3 * i + 2], s * p[3 * i + 1]],
      i => { const [xx, xy, xz, yy, yz, zz] = c.subarray(6 * i, 6 * i + 6); return [xx * k, -xz * k, xy * k, zz * k, -yz * k, yy * k]; });
  }
  splatArrays(n, place, cov) {
    const gl = this.gl, h = Math.ceil(2 * n / 2048), data = new Uint32Array(2048 * h * 4), f32 = new Float32Array(data.buffer);
    for (let i = 0; i < n; i++) {
      const at = 8 * i, c = cov(i).map(half);
      f32.set(place(i), at);
      data[at + 4] = c[0] | c[1] << 16; data[at + 5] = c[2] | c[3] << 16; data[at + 6] = c[4] | c[5] << 16;
    }
    const sp = { n, shown: 0, tex: this.texture(gl.TEXTURE_2D, gl.NEAREST), order: gl.createBuffer(), colour: gl.createBuffer() };
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, 2048, h, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, data);
    sp.array = gl.createVertexArray(); gl.bindVertexArray(sp.array);
    gl.bindBuffer(gl.ARRAY_BUFFER, sp.order); gl.bufferData(gl.ARRAY_BUFFER, 4 * n, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(0, 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, sp.colour); gl.bufferData(gl.ARRAY_BUFFER, 4 * n, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 0, 0); gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);
    this.bytes += data.byteLength + 8 * n;
    return sp;
  }
  sortedSplats({ order, colour }, set = "live") {
    const gl = this.gl, sp = this[set].splat;
    gl.bindBuffer(gl.ARRAY_BUFFER, sp.order); gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, sp.colour); gl.bufferData(gl.ARRAY_BUFFER, colour, gl.DYNAMIC_DRAW);
    sp.shown = order.length;
  }
  /** what: 1 mesh, 2 wireframe, 3 points, 4 splats (numbered as the layers). V, P: eye and lens; M: the flower's place;
   *  spin: its turntable angle; view: the eye's picture size in pixels. room: where the scan camera stands. from: how far
   *  the viewer is from the axis, in rig units. cut: the putty ends this far below the axis. through: lines and points also
   *  show, fainter, where a surface hides them. */
  drawLive(what, P, V, M, spin, view, room, D, { from = D, cut = 99, through = false, set = "live", paper = true } = {}) {
    if (!this[set]) return;              // still on its way
    // The scan's own backdrop stands behind the two natural-looking ones, as in the pictures. The splat needs it: its
    // soft edges were trained against it and look like a pale halo on black.
    if (this[set].card && (what === 1 || what === 4)) this.drawPicture(this[set].card, 0, M4.mul(M4.mul(P, V), room), D, 0, D + 1.7, (from + 1.7) / from);
    const gl = this.gl, live = this[set], VM = M4.mul(V, M), VPM = M4.mul(P, VM);
    const unit = Math.hypot(M[0], M[1], M[2]), perUnit = unit * P[5] * view[1] / 2;      // pixels per rig unit at distance 1
    const eye = M4.apply(M4.rigidInverse(VM), [0, 0, 0]);
    if (what === 4) {
      const u = this.use("splat"), sp = live.splat;
      if (!sp || !sp.shown) return;
      gl.uniform1f(u.cut, cut); gl.uniformMatrix4fv(u.VM, false, VM); gl.uniformMatrix4fv(u.P, false, P); gl.uniform2f(u.view, ...view);
      this.bind(0, gl.TEXTURE_2D, sp.tex); gl.uniform1i(u.data, 0);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      gl.bindVertexArray(sp.array); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, sp.shown);
      gl.disable(gl.BLEND); gl.depthMask(true); gl.bindVertexArray(null);
      return;
    }
    if (what === 1) {
      const u = this.use("mesh"), n = live.L.angles, a = ((spin / 360 * n) % n + n) % n;
      gl.uniform1f(u.cut, cut); gl.uniformMatrix4fv(u.VPM, false, VPM); gl.uniform3f(u.turn, Math.floor(a) % n, a - Math.floor(a), n); gl.uniform1f(u.top, live.L.light_top); gl.uniform3f(u.gain, ...(live.L.gain || [0, 0, 0]));
      this.bind(0, gl.TEXTURE_2D, live.paint); gl.uniform1i(u.paint, 0);
      this.bind(1, gl.TEXTURE_2D_ARRAY, live.light); gl.uniform1i(u.light, 1);
      // Paper and block are there only for an eye above them, so that the flower can be seen from below, and the made-up
      // stem goes on below the paper only when the paper is gone.
      const ground = paper && live.flower < live.triangles && eye[2] < live.L.ground_z;
      gl.uniform1f(u.floor_, ground ? live.L.ground_z + 0.001 : 1e9);
      gl.bindVertexArray(live.mesh); gl.drawElements(gl.TRIANGLES, ground ? live.triangles : live.flower, gl.UNSIGNED_INT, 0);
      gl.bindVertexArray(null);
      return;
    }
    const marks = fade => {
      const u = this.use(what === 2 ? "lines" : "points");
      gl.uniform1f(u.cut, cut); gl.uniformMatrix4fv(u.VPM, false, VPM); gl.uniform3f(u.eye, ...eye); gl.uniform1f(u.perUnit, perUnit);
      gl.uniform2f(u.view, ...view); gl.uniform1f(u.fade, fade);
      gl.uniform1f(u.width, what === 2 ? 1.1 / 280 : 1.8 / 280);            // as wide as in the pictures, which have 280 pixels a unit
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      if (what === 2) { gl.bindVertexArray(live.lineArray); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, live.lines); }
      else { gl.bindVertexArray(live.pointArray); gl.drawArrays(gl.POINTS, 0, live.points); }
      gl.disable(gl.BLEND);
    };
    if (through) { gl.depthMask(false); marks(0.4); gl.depthMask(true); }    // everything faintly, then what is in front on top
    const u = this.use("depth");
    gl.uniform1f(u.cut, cut); gl.uniformMatrix4fv(u.VPM, false, VPM);
    gl.colorMask(false, false, false, false); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 4);
    gl.bindVertexArray(live.mesh); gl.drawElements(gl.TRIANGLES, live.flower, gl.UNSIGNED_INT, 0);
    gl.colorMask(true, true, true, true); gl.disable(gl.POLYGON_OFFSET_FILL);
    marks(1);
    gl.bindVertexArray(null);
  }

  // ---- flat things in the room: [{ c, u, v, w, h, tex }]
  canvasTexture(canvas, old) {
    const gl = this.gl, t = old || this.texture(gl.TEXTURE_2D, gl.LINEAR, gl.LINEAR_MIPMAP_LINEAR);
    this.bind(0, gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas); gl.generateMipmap(gl.TEXTURE_2D);
    return t;
  }
  colourTexture(rgb) {
    const gl = this.gl, t = this.texture(gl.TEXTURE_2D, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([...rgb, 255]));
    return t;
  }
  setQuads(list) {
    const gl = this.gl, a = new Float32Array(30 * list.length);
    let o = 0;
    for (const { c, u, v, w, h } of list) for (const [s, t] of [[0, 1], [1, 1], [1, 0], [0, 1], [1, 0], [0, 0]]) {
      for (let k = 0; k < 3; k++) a[o++] = c[k] + u[k] * (s - 0.5) * w + v[k] * (0.5 - t) * h;
      a[o++] = s; a[o++] = t;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STREAM_DRAW);
    this.quadList = list;
  }
  drawQuads(VP) {
    const gl = this.gl, u = this.use("flat"), list = this.quadList;
    gl.uniformMatrix4fv(u.VP, false, VP); gl.uniform1i(u.tex, 0); gl.bindVertexArray(this.quads);
    gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);      // soft edges: icons
    for (let i = 0; i < list.length;) {                                     // neighbours with one texture go in one call
      let j = i + 1;
      while (j < list.length && list[j].tex === list[i].tex) j++;
      this.bind(0, gl.TEXTURE_2D, list[i].tex); gl.drawArrays(gl.TRIANGLES, 6 * i, 6 * (j - i));
      i = j;
    }
    gl.disable(gl.BLEND); gl.bindVertexArray(null);
  }
}
