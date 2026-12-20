// Tile-based Gaussian splat compositing on the CPU (forward + backward), OpenMP over tiles.
// Same math as the reference CUDA rasterizer (Kerbl et al. 2023), with early termination.
// Inputs are already projected 2D Gaussians and a list of Gaussian ids sorted by tile then depth.
#include <torch/extension.h>
#include <vector>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

static const int TILE = 16;
static const float ALPHA_MIN = 1.0f / 255.0f;
static const float ALPHA_MAX = 0.99f;
static const float T_MIN = 1e-4f;

// means2d [N,2], conic [N,3] (A,B,C: power = -0.5(A dx^2 + C dy^2) - B dx dy), rgb [N,3], opac [N]
// gids [P] sorted, ranges [ntiles,2], bg [3,H,W]
std::vector<torch::Tensor> forward(torch::Tensor means2d, torch::Tensor conic, torch::Tensor rgb,
                                   torch::Tensor opac, torch::Tensor gids, torch::Tensor ranges,
                                   torch::Tensor bg, int64_t H, int64_t W) {
  auto img = torch::empty({3, H, W}, torch::kFloat32);
  auto Tfin = torch::empty({H, W}, torch::kFloat32);
  auto ncon = torch::empty({H, W}, torch::kInt32);
  const float* m = means2d.data_ptr<float>();
  const float* co = conic.data_ptr<float>();
  const float* c = rgb.data_ptr<float>();
  const float* o = opac.data_ptr<float>();
  const int64_t* gi = gids.data_ptr<int64_t>();
  const int64_t* rg = ranges.data_ptr<int64_t>();
  const float* b = bg.data_ptr<float>();
  float* out = img.data_ptr<float>();
  float* tf = Tfin.data_ptr<float>();
  int* nc = ncon.data_ptr<int>();
  const int tw = (W + TILE - 1) / TILE, th = (H + TILE - 1) / TILE;
  const int64_t HW = H * W;
#pragma omp parallel for schedule(dynamic, 1)
  for (int t = 0; t < tw * th; t++) {
    const int tx = t % tw, ty = t / tw;
    const int64_t s = rg[2 * t], e = rg[2 * t + 1];
    for (int ly = 0; ly < TILE; ly++) {
      const int y = ty * TILE + ly;
      if (y >= H) break;
      for (int lx = 0; lx < TILE; lx++) {
        const int x = tx * TILE + lx;
        if (x >= W) break;
        const float px = x + 0.5f, py = y + 0.5f;
        float T = 1.f, C0 = 0.f, C1 = 0.f, C2 = 0.f;
        int last = 0;
        for (int64_t j = s; j < e; j++) {
          const int64_t g = gi[j];
          const float dx = px - m[2 * g], dy = py - m[2 * g + 1];
          const float power = -0.5f * (co[3 * g] * dx * dx + co[3 * g + 2] * dy * dy) - co[3 * g + 1] * dx * dy;
          if (power > 0.f) continue;
          float a = std::min(ALPHA_MAX, o[g] * std::exp(power));
          if (a < ALPHA_MIN) continue;
          const float testT = T * (1.f - a);
          if (testT < T_MIN) break;
          const float w = a * T;
          C0 += w * c[3 * g]; C1 += w * c[3 * g + 1]; C2 += w * c[3 * g + 2];
          T = testT;
          last = (int)(j - s + 1);
        }
        const int64_t pix = (int64_t)y * W + x;
        out[pix] = C0 + T * b[pix];
        out[HW + pix] = C1 + T * b[HW + pix];
        out[2 * HW + pix] = C2 + T * b[2 * HW + pix];
        tf[pix] = T;
        nc[pix] = last;
      }
    }
  }
  return {img, Tfin, ncon};
}

// returns grads for means2d [N,2], conic [N,3], rgb [N,3], opac [N], bg [3,H,W]
std::vector<torch::Tensor> backward(torch::Tensor means2d, torch::Tensor conic, torch::Tensor rgb,
                                    torch::Tensor opac, torch::Tensor gids, torch::Tensor ranges,
                                    torch::Tensor bg, torch::Tensor Tfin, torch::Tensor ncon,
                                    torch::Tensor gimg, torch::Tensor gT, int64_t H, int64_t W) {
  const int64_t N = means2d.size(0);
#ifdef _OPENMP
  const int nth = omp_get_max_threads();
#else
  const int nth = 1;
#endif
  // per-thread accumulation buffers: 2 + 3 + 3 + 1 = 9 floats per Gaussian
  auto buf = torch::zeros({nth, N, 9}, torch::kFloat32);
  auto gbg = torch::empty({3, H, W}, torch::kFloat32);
  const float* m = means2d.data_ptr<float>();
  const float* co = conic.data_ptr<float>();
  const float* c = rgb.data_ptr<float>();
  const float* o = opac.data_ptr<float>();
  const int64_t* gi = gids.data_ptr<int64_t>();
  const int64_t* rg = ranges.data_ptr<int64_t>();
  const float* b = bg.data_ptr<float>();
  const float* tf = Tfin.data_ptr<float>();
  const int* nc = ncon.data_ptr<int>();
  const float* gI = gimg.data_ptr<float>();
  const float* gTp = gT.data_ptr<float>();
  float* gb = gbg.data_ptr<float>();
  float* B = buf.data_ptr<float>();
  const int tw = (W + TILE - 1) / TILE, th = (H + TILE - 1) / TILE;
  const int64_t HW = H * W;
#pragma omp parallel for schedule(dynamic, 1)
  for (int t = 0; t < tw * th; t++) {
#ifdef _OPENMP
    float* G = B + (int64_t)omp_get_thread_num() * N * 9;
#else
    float* G = B;
#endif
    const int tx = t % tw, ty = t / tw;
    const int64_t s = rg[2 * t];
    for (int ly = 0; ly < TILE; ly++) {
      const int y = ty * TILE + ly;
      if (y >= H) break;
      for (int lx = 0; lx < TILE; lx++) {
        const int x = tx * TILE + lx;
        if (x >= W) break;
        const int64_t pix = (int64_t)y * W + x;
        const float px = x + 0.5f, py = y + 0.5f;
        const float Tf = tf[pix];
        const float d0 = gI[pix], d1 = gI[HW + pix], d2 = gI[2 * HW + pix];
        gb[pix] = Tf * d0; gb[HW + pix] = Tf * d1; gb[2 * HW + pix] = Tf * d2;
        // dL/dT_final: through the background term and directly (e.g. an alpha penalty)
        const float bgdot = b[pix] * d0 + b[HW + pix] * d1 + b[2 * HW + pix] * d2 + gTp[pix];
        float T = Tf;
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;      // colour accumulated behind the current splat
        float last_a = 0.f, lc0 = 0.f, lc1 = 0.f, lc2 = 0.f;
        for (int64_t j = s + nc[pix] - 1; j >= s; j--) {
          const int64_t g = gi[j];
          const float dx = px - m[2 * g], dy = py - m[2 * g + 1];
          const float A = co[3 * g], Bc = co[3 * g + 1], Cc = co[3 * g + 2];
          const float power = -0.5f * (A * dx * dx + Cc * dy * dy) - Bc * dx * dy;
          if (power > 0.f) continue;
          const float Gv = std::exp(power);
          const float raw = o[g] * Gv;
          const float a = std::min(ALPHA_MAX, raw);
          if (a < ALPHA_MIN) continue;
          T = T / (1.f - a);
          const float w = a * T;
          float* Gg = G + g * 9;
          Gg[5] += w * d0; Gg[6] += w * d1; Gg[7] += w * d2;          // d rgb
          acc0 = last_a * lc0 + (1.f - last_a) * acc0;
          acc1 = last_a * lc1 + (1.f - last_a) * acc1;
          acc2 = last_a * lc2 + (1.f - last_a) * acc2;
          const float c0 = c[3 * g], c1 = c[3 * g + 1], c2 = c[3 * g + 2];
          lc0 = c0; lc1 = c1; lc2 = c2;
          float dL_da = ((c0 - acc0) * d0 + (c1 - acc1) * d1 + (c2 - acc2) * d2) * T;
          dL_da += (-Tf / (1.f - a)) * bgdot;
          last_a = a;
          if (raw > ALPHA_MAX) continue;                     // clamped: no gradient through alpha
          Gg[8] += Gv * dL_da;                                // d opacity
          const float dL_dp = dL_da * raw;                    // d power
          // power wrt mean: d/dmx = A dx + B dy, d/dmy = C dy + B dx
          Gg[0] += dL_dp * (A * dx + Bc * dy);
          Gg[1] += dL_dp * (Cc * dy + Bc * dx);
          Gg[2] += dL_dp * (-0.5f * dx * dx);
          Gg[3] += dL_dp * (-dx * dy);
          Gg[4] += dL_dp * (-0.5f * dy * dy);
        }
      }
    }
  }
  auto tot = buf.sum(0);
  return {tot.slice(1, 0, 2).contiguous(), tot.slice(1, 2, 5).contiguous(), tot.slice(1, 5, 8).contiguous(),
          tot.select(1, 8).contiguous(), gbg};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("forward", &forward, "splat compositing forward");
  mod.def("backward", &backward, "splat compositing backward");
}
