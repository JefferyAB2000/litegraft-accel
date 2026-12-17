// Randomised per-command C-simulation: lg_accel_top vs. ref_model.
// Covers DW k1/k3/k7, stride 1/2, multi-source concat, odd widths,
// CO not a multiple of 16/32, every epilogue mode, correlation, resize,
// disparity update. Exits non-zero on the first mismatch.
#include "../src/lg_accel.h"
#include "ref_model.h"
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <vector>

static uint32_t rs = 12345;
static int rnd(int lo, int hi) { rs = rs * 1664525u + 1013904223u; return lo + (int)((rs >> 8) % (uint32_t)(hi - lo + 1)); }

struct Mem {
  Bytes b;
  int alloc(int beats) { int base = (int)(b.size() / 32); b.resize(b.size() + (size_t)beats * 32, 0); return base; }
  void put8(int beat, int byte, int v) { b[(size_t)beat * 32 + byte] = (uint8_t)(int8_t)v; }
  void put16(int beat, int idx, int v) { int16_t t = (int16_t)v; std::memcpy(&b[(size_t)beat * 32 + idx * 2], &t, 2); }
  void put32(int beat, int idx, int v) { int32_t t = v; std::memcpy(&b[(size_t)beat * 32 + idx * 4], &t, 4); }
};

static int tensor(Mem &a, int H, int W, int CG, int nch, int lo = -127, int hi = 127) {
  const int BW = (W + 1) / 2, base = a.alloc(H * BW * CG);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      for (int ch = 0; ch < nch; ch++)
        a.put8(base + (y * BW + x / 2) * CG + ch / 16, (x & 1) * 16 + ch % 16, rnd(lo, hi));
  return base;
}

// P4 tensor (4 px x 8 ch per beat, W % 4 == 0)
static int tensor4(Mem &a, int H, int W, int lo = -127, int hi = 127) {
  const int base = a.alloc(H * (W / 4));
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      for (int ch = 0; ch < 8; ch++) a.put8(base + y * (W / 4) + x / 4, (x % 4) * 8 + ch, rnd(lo, hi));
  return base;
}

static std::vector<beat_t> to_beats(const Bytes &b) {
  std::vector<beat_t> v(b.size() / 32);
  for (size_t i = 0; i < v.size(); i++)
    for (int j = 0; j < 32; j++) v[i].range(j * 8 + 7, j * 8) = b[i * 32 + j];
  return v;
}
static Bytes to_bytes(const std::vector<beat_t> &v) {
  Bytes b(v.size() * 32);
  for (size_t i = 0; i < v.size(); i++)
    for (int j = 0; j < 32; j++) b[i * 32 + j] = (uint8_t)v[i].range(j * 8 + 7, j * 8);
  return b;
}

static int run_compare(const char *name, Mem &prm, Mem &arena, int ncmd) {
  Bytes ref = arena.b;
  ref_run(prm.b, ref, ncmd);
  std::vector<beat_t> p = to_beats(prm.b), a = to_beats(arena.b);
  int st = -1;
  lg_accel_top(p.data(), a.data(), a.data(), a.data(), a.data(), ncmd, &st);
  Bytes got = to_bytes(a);
  for (size_t i = 0; i < got.size(); i++)
    if (got[i] != ref[i]) {
      std::printf("FAIL %s: byte %zu (beat %zu lane %zu) hls=%d ref=%d\n", name, i, i / 32, i % 32,
                  (int8_t)got[i], (int8_t)ref[i]);
      return 1;
    }
  size_t changed = 0, sat = 0;
  for (size_t i = 0; i < got.size(); i++)
    if (got[i] != arena.b[i]) { changed++; if ((int8_t)got[i] == 127 || (int8_t)got[i] == -127) sat++; }
  std::printf("PASS %-58s (%zu beats, %zu bytes changed, %zu saturated)\n", name, got.size() / 32,
              changed, sat);
  return 0;
}

// Build one CONV command with random parameters. Returns 0 on pass.
static int test_conv(int H, int W, int k, int st, std::vector<int> scg, int co, int flags,
                     int aux_mult = 0) {
  Mem prm, ar;
  prm.alloc(8);  // command + END
  int cmd[LG_CMD_WORDS] = {0};
  int cgi = 0;
  for (int c : scg) cgi += c;
  const int cgo = (co + 15) / 16, co32 = (co + LG_OL - 1) / LG_OL;
  const int Ho = (H - 1) / st + 1, Wo = (W - 1) / st + 1;
  cmd[C_OP] = LG_OP_CONV; cmd[C_H] = H; cmd[C_W] = W; cmd[C_K] = k; cmd[C_STRIDE] = st;
  cmd[C_CGI] = cgi; cmd[C_NSRC] = (int)scg.size(); cmd[C_CO] = co;
  const bool p4i = flags & LG_F_P4I, p4o = flags & LG_F_P4O, p4 = p4i && p4o;
  for (size_t s = 0; s < scg.size(); s++) {
    cmd[C_SRC0 + s] = p4i ? tensor4(ar, H, W) : tensor(ar, H, W, scg[s], k == 7 ? 3 : scg[s] * 16);
    cmd[C_SRCCG0 + s] = scg[s];
  }
  const int gru = (flags >> LG_F_GRU_SHIFT) & 3;
  if ((flags & LG_F_AUX_ADD) || gru == LG_GRU_R)
    cmd[C_AUXA] = p4o ? tensor4(ar, Ho, Wo) : tensor(ar, Ho, Wo, cgo, cgo * 16);
  if (gru == LG_GRU_Q) {
    cmd[C_AUXA] = tensor(ar, Ho, Wo, cgo, cgo * 16, 0, 127);  // z
    cmd[C_AUXB] = tensor(ar, Ho, Wo, cgo, cgo * 16, -16, 16); // h
  }
  cmd[C_DST] = ar.alloc(p4o ? Ho * (Wo / 4) : Ho * ((Wo + 1) / 2) * cgo);
  if (gru == LG_GRU_Q && rnd(0, 1)) cmd[C_DST] = cmd[C_AUXB];  // in-place hidden update
  cmd[C_FLAGS] = flags; cmd[C_DWSHIFT] = 16; cmd[C_EPSHIFT] = 16; cmd[C_AUXMULT] = aux_mult;
  // params
  int nb = 0;
  if (k == 3) nb += cgi * 5;
  if (k == 7) nb += 7;
  if (k != 1) nb += cgi * 3;
  nb += co32 * cgi * LG_PW_WB + cgo * 3;
  const int pb = prm.alloc(nb);
  cmd[C_PRM] = pb;
  for (int i = 0; i < nb * 32; i++) prm.b[(size_t)pb * 32 + i] = (uint8_t)(int8_t)rnd(-127, 127);
  int p = pb + (k == 3 ? cgi * 5 : (k == 7 ? 7 : 0));
  if (k != 1) {
    for (int g = 0; g < cgi; g++)
      for (int l = 0; l < 16; l++) {
        prm.put16(p + g, l, rnd(-250, 250));
        prm.put32(p + cgi + 2 * g + l / 8, l % 8, rnd(-200000, 200000));
      }
    p += cgi * 3;
  }
  p += co32 * cgi * LG_PW_WB;
  const int act = (flags >> LG_F_ACT_SHIFT) & 3;
  int eps = (act == LG_ACT_HSIG || act == LG_ACT_HTANH) ? 24 : 16;
  if (aux_mult == 1) { eps = 8; cmd[C_AUXMULT] = 256; }   // exercise the shift-8 path
  cmd[C_EPSHIFT] = eps;
  for (int g = 0; g < cgo; g++)
    for (int l = 0; l < 16; l++) {
      prm.put16(p + g, l, eps == 24 ? rnd(-12800, 12800) : (eps == 16 ? rnd(-200, 200) : rnd(-1, 1)));
      prm.put32(p + cgo + 2 * g + l / 8, l % 8, rnd(-300000, 300000));
    }
  if (p4) {
    // full P4: lanes 8..15 carry pixels 1/3 of channels 0..7 -> duplicate
    // every per-channel parameter of lanes 0..7 (DW taps, DW and EP M/B,
    // PW input rows).
    auto cp8 = [&](int beat, int byte, int src_beat, int src_byte) {
      prm.b[(size_t)beat * 32 + byte] = prm.b[(size_t)src_beat * 32 + src_byte]; };
    int q = pb;
    if (k == 3) {
      for (int t = 0; t < 9; t++)
        for (int l = 8; l < 16; l++) { int bi = t * 16 + l; cp8(q + bi / 32, bi % 32, q + (bi - 8) / 32, (bi - 8) % 32); }
      q += 5;
    }
    if (k != 1) {
      for (int l = 8; l < 16; l++) {
        cp8(q, 2 * l, q, 2 * (l - 8)); cp8(q, 2 * l + 1, q, 2 * (l - 8) + 1);
        for (int j = 0; j < 4; j++) cp8(q + 1 + l / 8, (l % 8) * 4 + j, q + 1, ((l - 8) % 8) * 4 + j);
      }
      q += 3;
    }
    for (int o = 0; o < LG_OL; o++)
      for (int i = 8; i < 16; i++) {
        int bi = o * 16 + i, bs = o * 16 + i - 8;
        cp8(q + bi / 32, bi % 32, q + bs / 32, bs % 32);
      }
    q += LG_PW_WB;
    for (int l = 8; l < 16; l++) {
      cp8(q, 2 * l, q, 2 * (l - 8)); cp8(q, 2 * l + 1, q, 2 * (l - 8) + 1);
      for (int j = 0; j < 4; j++) cp8(q + 1 + l / 8, (l % 8) * 4 + j, q + 1, ((l - 8) % 8) * 4 + j);
    }
  }
  if (p4i && !p4o) {
    // P4 in, stride 2: PW input rows 8..15 must be zero (DW lanes 8..15 don't-care)
    int q = pb + (k == 3 ? 5 : 0) + (k != 1 ? 3 : 0);
    for (int og = 0; og < co32; og++)
      for (int o = 0; o < LG_OL; o++)
        for (int i = 8; i < 16; i++) {
          int bi = o * 16 + i;
          prm.b[(size_t)(q + og * LG_PW_WB + bi / 32) * 32 + bi % 32] = 0;
        }
  }
  std::memcpy(&prm.b[0], cmd, 128);
  char name[160];
  std::snprintf(name, sizeof name, "conv H%d W%d k%d s%d cgi%d(%zu src) co%d flags0x%x", H, W, k, st,
                cgi, scg.size(), co, flags);
  return run_compare(name, prm, ar, 2);
}

static int test_corr(int H, int W, int amp = 40, int cshift = -1) {
  Mem prm, ar;
  prm.alloc(8);
  int cmd[LG_CMD_WORDS] = {0};
  cmd[C_OP] = LG_OP_CORR; cmd[C_H] = H; cmd[C_W] = W;
  cmd[C_SRC0] = tensor(ar, H, W, 4, 64, -amp, amp);
  cmd[C_SRC0 + 1] = tensor(ar, H, W, 4, 64, -amp, amp);
  const int DB = (W + 7) / 8;
  cmd[C_AUXA] = ar.alloc(H * DB);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) ar.put32(cmd[C_AUXA] + y * DB + x / 8, x % 8, rnd(-W * 256 - 700, 700));
  const int BW = (W + 1) / 2;
  cmd[C_DST] = ar.alloc(H * BW * 2);
  cmd[C_X0] = ar.alloc(H * BW);
  cmd[C_X1] = cshift >= 0 ? cshift : 13; cmd[C_X2] = 6;
  std::memcpy(&prm.b[0], cmd, 128);
  char name[96];
  std::snprintf(name, sizeof name, "corr H%d W%d", H, W);
  return run_compare(name, prm, ar, 2);
}

static int test_resize(int ih, int iw, int oh, int ow, int cg) {
  Mem prm, ar;
  prm.alloc(8);
  int cmd[LG_CMD_WORDS] = {0};
  cmd[C_OP] = LG_OP_RESIZE; cmd[C_H] = ih; cmd[C_W] = iw; cmd[C_CGI] = cg;
  cmd[C_SRC0] = tensor(ar, ih, iw, cg, cg * 16);
  cmd[C_DST] = ar.alloc(oh * ((ow + 1) / 2) * cg);
  cmd[C_X0] = oh; cmd[C_X1] = ow;
  const int yd = oh > 1 ? oh - 1 : 1, xd = ow > 1 ? ow - 1 : 1;
  cmd[C_X2] = (ih - 1) * 256 / yd; cmd[C_X3] = (ih - 1) * 256 % yd;
  cmd[C_X4] = (iw - 1) * 256 / xd; cmd[C_X5] = (iw - 1) * 256 % xd;
  std::memcpy(&prm.b[0], cmd, 128);
  char name[96];
  std::snprintf(name, sizeof name, "resize %dx%d -> %dx%d cg%d", ih, iw, oh, ow, cg);
  return run_compare(name, prm, ar, 2);
}

static int test_disp(int H, int W) {
  Mem prm, ar;
  prm.alloc(8);
  int cmd[LG_CMD_WORDS] = {0};
  cmd[C_OP] = LG_OP_DISP; cmd[C_H] = H; cmd[C_W] = W;
  cmd[C_SRC0] = tensor(ar, H, W, 1, 1);
  const int DB = (W + 7) / 8;
  cmd[C_AUXA] = cmd[C_DST] = ar.alloc(H * DB);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) ar.put32(cmd[C_AUXA] + y * DB + x / 8, x % 8, rnd(-50000, 50000));
  cmd[C_X1] = 4;
  std::memcpy(&prm.b[0], cmd, 128);
  char name[96];
  std::snprintf(name, sizeof name, "disp H%d W%d", H, W);
  return run_compare(name, prm, ar, 2);
}

static int test_ups(int H, int W, double scale) {
  Mem prm, ar;
  prm.alloc(8);
  const int ex = prm.alloc(32);
  for (int k = 0; k < 256; k++) prm.put32(ex + k / 8, k % 8, (int)std::floor(std::exp(-k * scale) * 65536.0 + 0.5));
  int cmd[LG_CMD_WORDS] = {0};
  cmd[C_OP] = LG_OP_UPS; cmd[C_H] = H; cmd[C_W] = W; cmd[C_PRM] = ex;
  cmd[C_SRC0] = tensor(ar, H, W, 8, 128, -128, 127);
  cmd[C_SRC0 + 1] = tensor(ar, H, W, 1, 16, -128, 127);
  const int DB = (W + 7) / 8, BW = (W + 1) / 2, OB = (BW + 1) / 2;
  cmd[C_AUXA] = ar.alloc(H * DB);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) ar.put32(cmd[C_AUXA] + y * DB + x / 8, x % 8, rnd(-300000, 3000000));
  ar.put32(cmd[C_AUXA], 0, 2147483000);   // saturation path
  ar.put32(cmd[C_AUXA], 1, -2147483000);
  cmd[C_DST] = ar.alloc(4 * H * OB);
  std::memcpy(&prm.b[0], cmd, 128);
  char name[96];
  std::snprintf(name, sizeof name, "ups H%d W%d", H, W);
  return run_compare(name, prm, ar, 2);
}

int main() {
  int f = 0;
  const int RELU = LG_ACT_RELU << LG_F_ACT_SHIFT, HSIG = LG_ACT_HSIG << LG_F_ACT_SHIFT;
  const int HTANH = LG_ACT_HTANH << LG_F_ACT_SHIFT;
  const int GR = LG_GRU_R << LG_F_GRU_SHIFT, GQ = LG_GRU_Q << LG_F_GRU_SHIFT;
  // encoder-like
  f |= test_conv(9, 14, 3, 1, {1}, 8, RELU);
  f |= test_conv(9, 14, 3, 1, {2}, 24, RELU);
  f |= test_conv(10, 14, 3, 2, {2}, 32, RELU);
  f |= test_conv(7, 13, 3, 2, {3}, 48, 0);
  f |= test_conv(9, 14, 1, 2, {2}, 32, 0);
  f |= test_conv(8, 13, 1, 1, {2}, 64, 0);
  f |= test_conv(11, 16, 7, 1, {1}, 24, RELU);
  f |= test_conv(9, 15, 7, 1, {1}, 48, RELU);
  f |= test_conv(9, 14, 3, 1, {2}, 24, LG_F_RELU_PRE | LG_F_AUX_ADD | RELU, 300);
  f |= test_conv(7, 9, 3, 1, {3}, 40, HTANH);
  // GRU-like with concatenated sources
  f |= test_conv(6, 9, 3, 1, {3, 3, 3}, 40, HSIG);
  f |= test_conv(6, 9, 3, 1, {3, 3, 3}, 40, HSIG | GR);
  f |= test_conv(6, 9, 3, 1, {3, 3, 3}, 40, HTANH | GQ);
  f |= test_conv(5, 10, 3, 1, {3, 6, 1, 3, 3}, 40, HTANH | GQ);
  // motion / head
  f |= test_conv(6, 10, 1, 1, {2}, 48, RELU);
  f |= test_conv(6, 10, 3, 1, {6}, 94, RELU);
  f |= test_conv(6, 10, 3, 1, {3}, 96, RELU);
  f |= test_conv(6, 10, 3, 1, {6}, 2, 0);
  f |= test_conv(5, 9, 1, 1, {6}, 128, 0);       // 3 PW passes (48+48+32)
  f |= test_conv(5, 9, 3, 1, {3, 3, 3}, 112, RELU);
  // pooling-like stride 2 on odd width
  f |= test_conv(6, 9, 3, 2, {3}, 40, 0);
  f |= test_conv(7, 10, 3, 1, {2}, 24, LG_F_AUX_ADD, 1);
  // v3.3.5 4-pixel packing
  const int P4I = LG_F_P4I, P4O = LG_F_P4O;
  f |= test_conv(9, 16, 3, 1, {1}, 8, P4I | P4O | RELU);
  f |= test_conv(7, 12, 3, 1, {1}, 8, P4I | P4O | LG_F_RELU_PRE | LG_F_AUX_ADD | RELU, 300);
  f |= test_conv(6, 8, 3, 1, {1}, 5, P4I | P4O);
  f |= test_conv(5, 12, 1, 1, {1}, 8, P4I | P4O | RELU);
  f |= test_conv(9, 16, 3, 2, {1}, 16, P4I | RELU);
  f |= test_conv(8, 12, 3, 2, {1}, 16, P4I);
  f |= test_conv(9, 16, 1, 2, {1}, 16, P4I);
  f |= test_conv(11, 16, 7, 1, {1}, 8, P4O | RELU);
  f |= test_conv(7, 12, 3, 1, {2}, 8, P4O | RELU);
  f |= test_corr(3, 20);
  f |= test_corr(2, 14);
  f |= test_corr(3, 18, 127, 12);   // full INT8 range (dot products near 2^20)
  f |= test_corr(3, 18, 127, 18);
  f |= test_resize(3, 5, 6, 10, 3);
  f |= test_resize(4, 7, 7, 14, 3);
  f |= test_disp(3, 13);
  f |= test_ups(3, 13, 0.02);
  f |= test_ups(4, 16, 0.06);
  f |= test_ups(1, 3, 0.04);
  f |= test_ups(5, 22, 0.0);
  std::printf(f ? "SOME TESTS FAILED\n" : "ALL TESTS PASSED\n");
  return f;
}
