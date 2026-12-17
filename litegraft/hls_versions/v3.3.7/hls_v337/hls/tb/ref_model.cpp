#include "ref_model.h"
#include "../src/lg_accel.h"
#include <cstring>
#include <cstdlib>

namespace {
static int64_t s8(int64_t v) { return v > 127 ? 127 : (v < -127 ? -127 : v); }
static int64_t s16(int64_t v) { return v > 32767 ? 32767 : (v < -32767 ? -32767 : v); }
static int64_t asr(int64_t v, int s) { return v >> s; }  // arithmetic (floor)

struct Ctx {
  const Bytes &prm;
  Bytes &ar;
  int8_t act(int64_t beat, int byte) const { return (int8_t)ar[beat * 32 + byte]; }
  void set(int64_t beat, int byte, int8_t v) { ar[beat * 32 + byte] = (uint8_t)v; }
  int8_t pb(int64_t beat, int byte) const { return (int8_t)prm[beat * 32 + byte]; }
  int16_t p16(int64_t beat, int idx) const {
    int16_t v; std::memcpy(&v, &prm[beat * 32 + idx * 2], 2); return v; }
  int32_t p32(int64_t beat, int idx) const {  // idx 0..15 across 2 beats
    int32_t v; std::memcpy(&v, &prm[beat * 32 + idx * 4], 4); return v; }
  int32_t a32(int64_t beat, int idx) const {
    int32_t v; std::memcpy(&v, &ar[beat * 32 + idx * 4], 4); return v; }
  void s32(int64_t beat, int idx, int32_t v) { std::memcpy(&ar[beat * 32 + idx * 4], &v, 4); }
};

// pixel-major tensor accessor
static int8_t tget(const Ctx &c, int base, int W, int CG, int y, int x, int ch) {
  const int BW = (W + 1) / 2;
  return c.act((int64_t)base + ((int64_t)y * BW + x / 2) * CG + ch / 16, (x & 1) * 16 + ch % 16);
}
static void tset(Ctx &c, int base, int W, int CG, int y, int x, int ch, int8_t v) {
  const int BW = (W + 1) / 2;
  c.set((int64_t)base + ((int64_t)y * BW + x / 2) * CG + ch / 16, (x & 1) * 16 + ch % 16, v);
}

// P4 layout (v3.3.5): 4 px x 8 ch per beat, byte (x%4)*8 + ch, W/4 beats
// per row, one beat group. Channels >= 8 do not exist (read 0, write ignored).
static int8_t tgetL(const Ctx &c, int base, int W, int CG, int y, int x, int ch, bool p4) {
  if (!p4) return tget(c, base, W, CG, y, x, ch);
  if (ch >= 8) return 0;
  return c.act((int64_t)base + (int64_t)y * (W / 4) + x / 4, (x % 4) * 8 + ch);
}
static void tsetL(Ctx &c, int base, int W, int CG, int y, int x, int ch, int8_t v, bool p4) {
  if (!p4) { tset(c, base, W, CG, y, x, ch, v); return; }
  if (ch >= 8) return;
  c.set((int64_t)base + (int64_t)y * (W / 4) + x / 4, (x % 4) * 8 + ch, v);
}

static const int HS[97] = {
    0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20,
    21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41,
    42, 44, 45, 46, 48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62,
    64, 65, 66, 67, 69, 70, 71, 73, 74, 75, 77, 78, 79, 81, 82, 83,
    85, 86, 87, 89, 90, 91, 93, 94, 95, 97, 98, 99, 101, 102, 103, 105,
    106, 107, 108, 110, 111, 112, 114, 115, 116, 118, 119, 120, 122, 123, 124, 126,
    127};
static int64_t rdiv127(int64_t n) {  // round half away from zero
  int64_t m = n < 0 ? -n : n;
  int64_t q = (2 * m + 127) / 254;
  return n < 0 ? -q : q;
}

static void conv(Ctx &c, const int *cmd) {
  const int H = cmd[C_H], W = cmd[C_W], k = cmd[C_K], st = cmd[C_STRIDE];
  const int cgi = cmd[C_CGI], co = cmd[C_CO];
  const int cgo = (co + 15) / 16, co32 = (co + LG_OL - 1) / LG_OL;
  const int Ho = (H - 1) / st + 1, Wo = (W - 1) / st + 1, BWo = (Wo + 1) / 2;
  const int pad = k / 2;
  const int CI = cgi * 16;
  const int flags = cmd[C_FLAGS];
  const bool p4i = flags & LG_F_P4I, p4o = flags & LG_F_P4O;
  // P4 input: only channels 0..7 exist. At stride 2 (normal out) DW lanes
  // 8..15 carry don't-care data; the contract is zero PW rows 8..15.
  const int CIpw = p4i ? 8 : CI;
  // gather input (concatenated sources, channel = 16*group + lane)
  std::vector<int8_t> x((size_t)CI * H * W);
  {
    int gofs = 0;
    for (int s = 0; s < cmd[C_NSRC]; s++) {
      const int sc = cmd[C_SRCCG0 + s], sb = cmd[C_SRC0 + s];
      for (int ch = 0; ch < sc * 16; ch++)
        for (int y = 0; y < H; y++)
          for (int xx = 0; xx < W; xx++)
            x[((size_t)(gofs * 16 + ch) * H + y) * W + xx] = tgetL(c, sb, W, sc, y, xx, ch, p4i);
      gofs += sc;
    }
  }
  int p = cmd[C_PRM];
  // DW
  std::vector<int8_t> d((size_t)CI * Ho * Wo, 0);
  if (k == 1) {
    for (int ch = 0; ch < CI; ch++)
      for (int y = 0; y < Ho; y++)
        for (int xx = 0; xx < Wo; xx++)
          d[((size_t)ch * Ho + y) * Wo + xx] = x[((size_t)ch * H + y * st) * W + xx * st];
  } else {
    const int wbase = p;
    p += (k == 3) ? cgi * 5 : 7;
    const int mbase = p, bbase = p + cgi;
    p += cgi * 3;
    const int nch = (k == 7) ? LG_K7_LANES : CI;
    for (int ch = 0; ch < nch; ch++) {
      const int g = ch / 16, l = ch % 16;
      const int64_t M = c.p16(mbase + g, l), B = c.p32(bbase + 2 * g, l);
      for (int y = 0; y < Ho; y++)
        for (int xx = 0; xx < Wo; xx++) {
          int64_t acc = 0;
          for (int ky = 0; ky < k; ky++)
            for (int kx = 0; kx < k; kx++) {
              const int iy = y * st + ky - pad, ix = xx * st + kx - pad;
              if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
              const int t = ky * k + kx;
              int w;
              if (k == 3) { const int bi = t * 16 + l; w = c.pb(wbase + g * 5 + bi / 32, bi % 32); }
              else { const int bi = t * 4 + l; w = c.pb(wbase + bi / 32, bi % 32); }
              acc += (int64_t)x[((size_t)ch * H + iy) * W + ix] * w;
            }
          d[((size_t)ch * Ho + y) * Wo + xx] = (int8_t)s8(asr(acc * M + B, cmd[C_DWSHIFT]));
        }
    }
  }
  // PW
  const int pwbase = p;
  p += co32 * cgi * LG_PW_WB;
  const int embase = p, ebbase = p + cgo;
  const int act = (flags >> LG_F_ACT_SHIFT) & 3, gru = (flags >> LG_F_GRU_SHIFT) & 3;
  // second pass writes (aux may alias dst)
  std::vector<int8_t> res((size_t)cgo * 16 * Ho * BWo * 2, 0);
  for (int o = 0; o < cgo * 16; o++) {
    const int og = o / LG_OL, ol = o % LG_OL, g = o / 16, l = o % 16;
    const int64_t M = c.p16(embase + g, l), B = c.p32(ebbase + 2 * g, l);
    for (int y = 0; y < Ho; y++)
      for (int xx = 0; xx < Wo; xx++) {
        int64_t acc = 0;
        for (int ci = 0; ci < CIpw; ci++) {
          const int ig = ci / 16, il = ci % 16, bi = ol * 16 + il;
          acc += (int64_t)d[((size_t)ci * Ho + y) * Wo + xx] *
                 c.pb(pwbase + (og * cgi + ig) * LG_PW_WB + bi / 32, bi % 32);
        }
        int64_t v = s16(asr(acc * M + B, cmd[C_EPSHIFT]));
        if ((flags & LG_F_RELU_PRE) && v < 0) v = 0;
        const bool use_a = (flags & LG_F_AUX_ADD) || gru;
        const int64_t xa = use_a ? tgetL(c, cmd[C_AUXA], Wo, cgo, y, xx, o, p4o) : 0;
        if (flags & LG_F_AUX_ADD) v += asr(xa * cmd[C_AUXMULT] + 128, 8);
        int64_t yv = v;
        if (act == LG_ACT_RELU) yv = v < 0 ? 0 : v;
        else if (act == LG_ACT_HSIG) yv = HS[(v < -48 ? -48 : (v > 48 ? 48 : v)) + 48];
        else if (act == LG_ACT_HTANH) yv = v < -16 ? -16 : (v > 16 ? 16 : v);
        if (gru == LG_GRU_R) yv = rdiv127(yv * xa);
        else if (gru == LG_GRU_Q) {
          const int64_t h = tgetL(c, cmd[C_AUXB], Wo, cgo, y, xx, o, p4o);
          yv = rdiv127(127 * h + xa * (yv - h));
        }
        res[((size_t)o * Ho + y) * (BWo * 2) + xx] = (int8_t)s8(yv);
      }
  }
  for (int o = 0; o < cgo * 16; o++)
    for (int y = 0; y < Ho; y++)
      for (int xx = 0; xx < (p4o ? Wo : BWo * 2); xx++)
        tsetL(c, cmd[C_DST], p4o ? Wo : BWo * 2, cgo, y, xx, o, res[((size_t)o * Ho + y) * (BWo * 2) + xx], p4o);
}

static int64_t rpow2(int64_t v, int sh) {
  int64_t m = v < 0 ? -v : v;
  int64_t r = (m + (1LL << (sh - 1))) >> sh;
  return v < 0 ? -r : r;
}
static void corr(Ctx &c, const int *cmd) {
  const int H = cmd[C_H], W = cmd[C_W];
  const int fl = cmd[C_SRC0], fr = cmd[C_SRC0 + 1], disp = cmd[C_AUXA];
  const int DB = (W + 7) / 8, BW = (W + 1) / 2;
  const int cs = cmd[C_X1], fs = cmd[C_X2];
  for (int y = 0; y < H; y++)
    for (int x = 0; x < 2 * BW; x++) {
      int8_t out[18] = {0};
      int8_t flow = 0;
      if (x < W) {
        const int32_t d = c.a32(disp + y * DB + x / 8, x % 8);
        const int64_t center = (int64_t)x * 256 + d;
        auto dot = [&](int j) {
          int64_t s = 0;
          for (int ch = 0; ch < 64; ch++)
            s += (int64_t)tget(c, fl, W, 4, y, x, ch) * tget(c, fr, W, 4, y, j, ch);
          return s;
        };
        for (int level = 0; level < 2; level++) {
          const int limit = level ? W / 2 - 1 : W - 1;
          for (int t = 0; t < 9; t++) {
            const int64_t pos = center * (level ? 1 : 2) + 512 * (t - 4);
            int64_t lo = pos >= 0 ? pos / 512 : -((-pos + 511) / 512);
            int64_t fr_ = pos - lo * 512;
            if (lo < 0) { lo = 0; fr_ = 0; }
            if (lo >= limit) { lo = limit; fr_ = 0; }
            int64_t hi = lo + 1; if (hi > limit) hi = limit;
            int64_t a, b;
            if (level == 0) { a = dot((int)lo); b = dot((int)hi); }
            else { a = dot(2 * (int)lo) + dot(2 * (int)lo + 1); b = dot(2 * (int)hi) + dot(2 * (int)hi + 1); }
            const int64_t wv = a * (512 - fr_) + b * fr_;
            const int64_t v = level ? rpow2(wv, 2) : rpow2(wv, 1);
            out[level * 9 + t] = (int8_t)s8((int64_t)(int32_t)v >> cs);
          }
        }
        flow = (int8_t)s8((int64_t)d >> fs);
      }
      for (int ch = 0; ch < 32; ch++) tset(c, cmd[C_DST], 2 * BW, 2, y, x, ch, ch < 18 ? out[ch] : 0);
      for (int ch = 0; ch < 16; ch++) tset(c, cmd[C_X0], 2 * BW, 1, y, x, ch, ch == 0 ? flow : 0);
    }
}

static void resize(Ctx &c, const int *cmd) {
  const int ih = cmd[C_H], iw = cmd[C_W], cg = cmd[C_CGI];
  const int oh = cmd[C_X0], ow = cmd[C_X1];
  const int BWo = (ow + 1) / 2;
  for (int ch = 0; ch < cg * 16; ch++)
    for (int y = 0; y < oh; y++)
      for (int x = 0; x < 2 * BWo; x++) {
        int8_t o = 0;
        if (x < ow) {
          const int yq = (oh > 1) ? (int)(((int64_t)y * (ih - 1) * 256) / (oh - 1)) : 0;
          const int xq = (ow > 1) ? (int)(((int64_t)x * (iw - 1) * 256) / (ow - 1)) : 0;
          const int y0 = yq >> 8, x0 = xq >> 8, yf = yq & 255, xf = xq & 255;
          const int y1 = (y0 + 1 < ih) ? y0 + 1 : y0, x1 = (x0 + 1 < iw) ? x0 + 1 : x0;
          const int src = cmd[C_SRC0];
          const int64_t s = (int64_t)tget(c, src, iw, cg, y0, x0, ch) * (256 - yf) * (256 - xf) +
                            (int64_t)tget(c, src, iw, cg, y0, x1, ch) * (256 - yf) * xf +
                            (int64_t)tget(c, src, iw, cg, y1, x0, ch) * yf * (256 - xf) +
                            (int64_t)tget(c, src, iw, cg, y1, x1, ch) * yf * xf;
          o = (int8_t)s8((s + 32768) >> 16);
        }
        tset(c, cmd[C_DST], 2 * BWo, cg, y, x, ch, o);
      }
}

static void disp(Ctx &c, const int *cmd) {
  const int H = cmd[C_H], W = cmd[C_W], DB = (W + 7) / 8;
  for (int y = 0; y < H; y++)
    for (int x = 0; x < DB * 8; x++) {
      int64_t s = 0;
      if (x < W) {
        s = (int64_t)c.a32(cmd[C_AUXA] + y * DB + x / 8, x % 8) +
            ((int64_t)tget(c, cmd[C_SRC0], W, 1, y, x, 0) << cmd[C_X1]);
        if (s > 2147483647LL) s = 2147483647LL;
        if (s < -2147483647LL) s = -2147483647LL;
      }
      c.s32(cmd[C_AUXA] + y * DB + x / 8, x % 8, (int32_t)s);
    }
}
static int64_t q6(int64_t d) {
  int64_t r = d >= 0 ? (d + 2) >> 2 : -((-d + 2) >> 2);
  return s16(r);
}
static void ups(Ctx &c, const int *cmd) {
  const int H = cmd[C_H], W = cmd[C_W], BW = (W + 1) / 2, DB = (W + 7) / 8, OB = (BW + 1) / 2;
  auto dv = [&](int y, int x) -> int64_t {
    if (y < 0 || y >= H || x < 0 || x >= W) return 0;
    return q6(c.a32(cmd[C_AUXA] + (int64_t)y * DB + x / 8, x % 8));
  };
  for (int y = 0; y < H; y++)
    for (int dy = 0; dy < 4; dy++)
      for (int col = 0; col < OB * 16; col++) {
        const int x = col / 4, dx = col % 4, s = dy * 4 + dx;
        int64_t out = 0;
        if (x < W) {
          int m[9], mx = -128;
          for (int t = 0; t < 9; t++) {
            const int64_t b = t < 8 ? (int64_t)cmd[C_SRC0] + ((int64_t)y * BW + x / 2) * 8 + t
                                    : (int64_t)cmd[C_SRC0 + 1] + (int64_t)y * BW + x / 2;
            m[t] = c.act(b, (x & 1) * 16 + s);
            if (m[t] > mx) mx = m[t];
          }
          int64_t num = 0, den = 0;
          for (int t = 0; t < 9; t++) {
            const int k = mx - m[t];
            const int64_t e = c.p32(cmd[C_PRM] + k / 8, k % 8);
            num += e * dv(y + t / 3 - 1, x + t % 3 - 1);
            den += e;
          }
          const int64_t mag = ((num < 0 ? -num : num) + den / 2) / den;
          out = s16(num < 0 ? -mag : mag);
        }
        const int16_t v = (int16_t)out;
        std::memcpy(&c.ar[((int64_t)cmd[C_DST] + ((int64_t)y * 4 + dy) * OB + col / 16) * 32 + (col % 16) * 2], &v, 2);
      }
}
}  // namespace

int ref_run(const Bytes &prm, Bytes &arena, int n_cmd) {
  Ctx c{prm, arena};
  int done = 0;
  for (int i = 0; i < n_cmd; i++) {
    int cmd[LG_CMD_WORDS];
    std::memcpy(cmd, &prm[(size_t)i * 128], 128);
    if (cmd[C_OP] == LG_OP_END) break;
    switch (cmd[C_OP]) {
      case LG_OP_CONV: conv(c, cmd); break;
      case LG_OP_CORR: corr(c, cmd); break;
      case LG_OP_RESIZE: resize(c, cmd); break;
      case LG_OP_DISP: disp(c, cmd); break;
      case LG_OP_UPS: ups(c, cmd); break;
      default: break;
    }
    done = i + 1;
  }
  return done;
}
