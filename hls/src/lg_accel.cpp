// LiteGRAFT v2 shared-engine accelerator. See lg_accel.h for the contract.
//
// Structure (each function below has exactly ONE call site, so HLS builds
// exactly one hardware instance of it):
//
//   lg_accel_top ── command loop
//     ├─ load_conv_params   (prm port)          weights -> on-chip RAM
//     ├─ conv_engine  [DATAFLOW]
//     │     rd_input ─► dw_stage ─► pw_stage ─► ep_stage ─► wr_output
//     │     rd_aux(A) ───────────────────────────┘    ▲
//     │     rd_aux(B) ────────────────────────────────┘
//     ├─ corr_op     on-the-fly 18-tap correlation + flow tensor
//     ├─ resize_op   bilinear align_corners resize
//     ├─ disp_op     disparity update
//     └─ ups_op      convex 4x upsampling [DATAFLOW] (v3.3)
#include "lg_accel.h"
#include "ups_recip_rom.h"

typedef ap_uint<512> b512_t;
typedef ap_uint<LG_OL * 64> pwo_t;   // 2 px x LG_OL lanes x INT32 accumulators

// ------------------------------------------------------------------ helpers
static inline ap_int<8> byte_at(const beat_t &b, int idx) {
#pragma HLS INLINE
  return (ap_int<8>)b.range(idx * 8 + 7, idx * 8);
}
static inline ap_int<8> sat8(ap_int<48> v) {
#pragma HLS INLINE
  return (ap_int<8>)(v > 127 ? ap_int<48>(127) : (v < -127 ? ap_int<48>(-127) : v));
}
static inline ap_int<16> sat16(ap_int<48> v) {
#pragma HLS INLINE
  return (ap_int<16>)(v > 32767 ? ap_int<48>(32767) : (v < -32767 ? ap_int<48>(-32767) : v));
}
// Requantisation shift restricted to {8, 16, 24}: a 3:1 mux of hard-wired
// shifts instead of a 48-bit barrel shifter per lane (LUT saving ~5k).
static inline ap_int<48> fixshift(ap_int<48> v, int s) {
#pragma HLS INLINE
  return s == 8 ? (ap_int<48>)(v >> 8) : (s == 16 ? (ap_int<48>)(v >> 16) : (ap_int<48>)(v >> 24));
}
static inline int imax(int a, int b) {
#pragma HLS INLINE
  return a > b ? a : b;
}
// Two INT8 x INT8 products that share one operand, in ONE DSP48E2:
//   (hi * 2^19 + lo) * w  =  (hi*w) * 2^19 + lo*w
// Operands are symmetric INT8 (|x| <= 127) so the 27-bit A port and the 19-bit
// low field cannot overflow for sums of up to 16 products.
// v3.3.6: hi * 2^19 + lo without a 27-bit adder: the low 19 bits are lo
// sign-extended, the top 8 bits are hi - (lo < 0) (an 8-bit decrement;
// |hi| <= 127 so it cannot wrap). Saves one 27-bit fabric add per DSP pair.
static inline ap_int<27> pack2(ap_int<8> hi, ap_int<8> lo) {
#pragma HLS INLINE
  ap_int<27> r;
  r.range(18, 0) = ((ap_int<19>)lo).range(18, 0);
  r.range(26, 19) = (ap_int<8>)(hi - (ap_int<8>)(lo < 0 ? 1 : 0));
  return r;
}
// pack2 with the high operand already decremented (hd = hi - (lo < 0)):
// pure wiring, for windows that precompute the decrement once per column.
static inline ap_int<27> pack2d(ap_int<8> hd, ap_int<8> lo) {
#pragma HLS INLINE
  ap_int<27> r;
  r.range(18, 0) = ((ap_int<19>)lo).range(18, 0);
  r.range(26, 19) = hd;
  return r;
}
static inline void unpack2(ap_int<40> s, ap_int<24> &hi, ap_int<24> &lo) {
#pragma HLS INLINE
  ap_int<19> l = (ap_int<19>)s.range(18, 0);
  lo = l;
  hi = (ap_int<24>)((s - (ap_int<40>)l) >> 19);
}
// Exact round-to-nearest (ties away from zero) of n/127 for
// -65535 <= n <= 65476 (GRU blend: |n| <= 34290 by construction).
// 127 is odd, so n/127 never has a .5 fraction and the result is
// floor((n + 63) / 127). With the offset 127*516 the operand x is
// 60..131071 and floor(x/127) = (x * 132105) >> 24 exactly (checked for all
// x < 2^17): one DSP multiply instead of a sign/abs/compare chain (v3.3.7).
static ap_int<16> round_div127(ap_int<20> n) {
#pragma HLS INLINE
  const ap_uint<17> x = (ap_uint<17>)(n + 63 + 127 * 516);
  ap_uint<35> p = (ap_uint<35>)x * (ap_uint<18>)132105;
#pragma HLS BIND_OP variable=p op=mul impl=dsp
  return (ap_int<16>)((ap_int<16>)(p >> 24) - 516);
}
// Hard-sigmoid, Q4 preactivation -> Q7 gate (0..127). Bit-identical to the
// Stage-2 HS96 table (gru_optimized.cpp): HS96[k] = floor((127k + 48) / 96),
// k = clamp(x, -48, 48) + 48, evaluated as an exact multiply-shift so that
// 32 parallel lanes need no ROM ports.
static inline ap_uint<7> hsig_q4(ap_int<18> v) {
#pragma HLS INLINE
  const ap_int<18> c = v < -48 ? ap_int<18>(-48) : (v > 48 ? ap_int<18>(48) : v);
  const ap_uint<14> n = (ap_uint<14>)((ap_uint<7>)(c + 48) * 127 + 48);
  return (ap_uint<7>)(((ap_uint<28>)n * 10923) >> 20);
}

// ===================================================== parameter loading
static void load_conv_params(const beat_t *prm, int base, int k, int cgi,
                             int cgo, int co32, dww_t dww[LG_MAX_CGI], w7_t &w7,
                             beat_t dwm[LG_MAX_CGI], b512_t dwb[LG_MAX_CGI],
                             pwg_t pww[LG_OLG][LG_PWW_DEPTH], beat_t epm[LG_MAX_CGO],
                             b512_t epb[LG_MAX_CGO]) {
#pragma HLS INLINE off
  int p = base;
  if (k == 3) {
    ap_uint<1280> sr = 0;
    int j = 0, g = 0;
  LD_DW3:
    for (int i = 0; i < cgi * 5; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=80
      sr.range(1023, 0) = sr.range(1279, 256);
      sr.range(1279, 1024) = prm[p + i];
      if (++j == 5) {
        dww[g] = sr.range(1151, 0);
        j = 0;
        g++;
      }
    }
    p += cgi * 5;
  } else if (k == 7) {
    ap_uint<1792> sr = 0;
  LD_DW7:
    for (int i = 0; i < 7; i++) {
#pragma HLS PIPELINE II=1
      sr.range(1535, 0) = sr.range(1791, 256);
      sr.range(1791, 1536) = prm[p + i];
    }
    w7 = sr.range(1567, 0);
    p += 7;
  }
  if (k != 1) {
    beat_t lo = 0;
  LD_DWQ:
    for (int i = 0; i < cgi * 3; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=48
      beat_t v = prm[p + i];
      if (i < cgi) dwm[i] = v;
      else {
        const int r = i - cgi;
        if (r & 1) dwb[r >> 1] = (b512_t(v) << 256) | b512_t(lo);
        else lo = v;
      }
    }
    p += cgi * 3;
  }
  {
    // 8 beats = one 16-output slice; slice q of word wi -> pww[q][wi]
    pwg_t sr = 0;
    int j = 0, q = 0, wi = 0;
  LD_PW:
    for (int i = 0; i < co32 * cgi * LG_PW_WB; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=1536
      sr.range(1791, 0) = sr.range(2047, 256);
      sr.range(2047, 1792) = prm[p + i];
      if (++j == 8) {
        for (int g = 0; g < LG_OLG; g++)
#pragma HLS UNROLL
          if (g == q) pww[g][wi] = sr;
        j = 0;
        if (++q == LG_OLG) { q = 0; wi++; }
      }
    }
    p += co32 * cgi * LG_PW_WB;
  }
  beat_t elo = 0;
LD_EPQ:
  for (int i = 0; i < cgo * 3; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=24
    beat_t v = prm[p + i];
    if (i < cgo) epm[i] = v;
    else {
      const int r = i - cgo;
      if (r & 1) epb[r >> 1] = (b512_t(v) << 256) | b512_t(elo);
      else elo = v;
    }
  }
}

// ========================================================= conv: input read
// Reads every input row of every concatenated source as one contiguous
// burst per (row, source): rows of a pixel-major tensor are contiguous.
static void rd_input(const beat_t *act_in, hls::stream<beat_t> &out, int H,
                     int BW, int nsrc, int sb0, int sb1, int sb2, int sb3,
                     int sb4, int sc0, int sc1, int sc2, int sc3, int sc4) {
#pragma HLS INLINE off
  int sbase[5] = {sb0, sb1, sb2, sb3, sb4};
  int scg[5] = {sc0, sc1, sc2, sc3, sc4};
#pragma HLS ARRAY_PARTITION variable=sbase complete
#pragma HLS ARRAY_PARTITION variable=scg complete
RD_ROWS:
  for (int y = 0; y < H; y++) {
#pragma HLS LOOP_TRIPCOUNT max=224
  RD_SRC:
    for (int s = 0; s < nsrc; s++) {
#pragma HLS LOOP_TRIPCOUNT max=5
      const int n = BW * scg[s];
      const int base = sbase[s] + y * n;
    RD_BEATS:
      for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=784
        out.write(act_in[base + i]);
      }
    }
  }
}

// =========================================================== conv: DW stage
// 3x3 / 1x1 path. Four row slots (3 in use + 1 loading). Each row slot is
// split into three banks by beat index mod 3, so the three horizontally
// adjacent beats a 3x3 window needs are always in different banks: no
// history registers, any channel-group order, II=1.
static void dw3_rows(hls::stream<beat_t> &in, hls::stream<beat_t> &out,
                     const dww_t dww[LG_MAX_CGI], const beat_t dwm[LG_MAX_CGI],
                     const b512_t dwb[LG_MAX_CGI], int H, int W, int k, int st,
                     int cgi, int dw_shift, int nsrc, int sc0, int sc1,
                     int sc2, int sc3, int sc4, bool p4i, bool p4o) {
#pragma HLS INLINE off
#pragma HLS EXPRESSION_BALANCE off
  static beat_t lb[4][3][LG_LB_DEPTH];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1
#pragma HLS ARRAY_PARTITION variable=lb complete dim=2
#pragma HLS BIND_STORAGE variable=lb type=ram_s2p impl=bram
  int scg[5] = {sc0, sc1, sc2, sc3, sc4};
#pragma HLS ARRAY_PARTITION variable=scg complete

  const int pad = (k == 3) ? 1 : 0;
  const int lag = pad + 1;
  // P4 input: 4 px per beat; the window centre advances one beat per
  // output beat at stride 1 (P4 out) and at stride 2 (normal out).
  const bool p4s1 = p4i && st == 1;
  const int BW = p4i ? (W >> 2) : ((W + 1) >> 1);
  const int Ho = (st == 2) ? ((H + 1) >> 1) : H;
  const int Wo = (st == 2) ? ((W + 1) >> 1) : W;
  const int BWo = p4s1 ? (Wo >> 2) : ((Wo + 1) >> 1);
  const int cst = p4i ? 1 : st;
  const int steps = (Ho - 1) * st + lag + 1;
  const int nl = BW * cgi, nc = BWo * cgi;

DW3_STEPS:
  for (int s = 0; s < steps; s++) {
#pragma HLS LOOP_TRIPCOUNT max=226
    const bool do_load = s < H;
    const int rel = s - lag;
    const bool do_comp = rel >= 0 && (st == 1 || (rel & 1) == 0) &&
                         (st == 1 ? rel : (rel >> 1)) < Ho;
    const int oy = (st == 1) ? rel : (rel >> 1);
    const int r0 = oy * st;
    const int lslot = s & 3;
    const int n = imax(do_load ? nl : 0, do_comp ? nc : 0);
    // load-side counters
    int ls = 0, lgs = 0, lgofs = 0, lbx = 0, lbank = 0, lqb = 0;
    // compute-side counters (center beat c = cbx*st)
    int cg = 0, cbx = 0, c = 0, cr3 = 0, cq3b = 0;
  DW3_BEATS:
    for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=lb inter false
#pragma HLS DEPENDENCE variable=lb intra false
#pragma HLS LOOP_TRIPCOUNT max=784
      if (do_load && i < nl) {
        beat_t v = in.read();
        lb[lslot][lbank][lqb + lgofs + lgs] = v;
        if (++lgs == scg[ls]) {
          lgs = 0;
          lbx++;
          if (++lbank == 3) { lbank = 0; lqb += cgi; }
          if (lbx == BW) { lbx = 0; lbank = 0; lqb = 0; lgofs += scg[ls]; ls++; }
        }
      }
      if (do_comp && i < nc) {
        // ---- gather 3 rows x 3 beats (c-1, c, c+1)
        beat_t bank_rd[4][3];
#pragma HLS ARRAY_PARTITION variable=bank_rd complete dim=0
        for (int m = 0; m < 3; m++) {
#pragma HLS UNROLL
          // which offset d in {-1,0,1} lives in bank m
          const int d = (m == cr3) ? 0 : ((m == (cr3 == 2 ? 0 : cr3 + 1)) ? 1 : -1);
          int a = cq3b + cg;
          if (d == 1 && cr3 == 2) a += cgi;
          if (d == -1 && cr3 == 0) a -= cgi;
          if (a < 0) a = 0;
          for (int sl = 0; sl < 4; sl++) {
#pragma HLS UNROLL
            bank_rd[sl][m] = lb[sl][m][a];
          }
        }
        beat_t rb[3][3];  // [row ky][d+1]
#pragma HLS ARRAY_PARTITION variable=rb complete dim=0
        bool rv[3];
#pragma HLS ARRAY_PARTITION variable=rv complete
        for (int ky = 0; ky < 3; ky++) {
#pragma HLS UNROLL
          const int r = r0 - 1 + ky;
          rv[ky] = (r >= 0 && r < H);
          const int sl = r & 3;
          for (int d = 0; d < 3; d++) {
#pragma HLS UNROLL
            int bk = cr3 + d - 1;
            if (bk < 0) bk += 3;
            if (bk > 2) bk -= 3;
            rb[ky][d] = bank_rd[sl][bk];
          }
        }
        // ---- 6 columns (absolute 2c-2 .. 2c+3) per row, 16 lanes.
        // P4: pixel columns 4c-1 .. 4c+4 are routed so that the normal tap
        // equations below see, for lane l = 8q + ch, the window of pixel
        // 4c + 2q (+1) at stride 1, or of 4c (+2) at stride 2 (lanes 0..7).
        // v3.3.6: one P4 routing for both strides (stride 2 uses lanes 0..7;
        // lanes 8..15 then carry don't-care data, met by zero PW rows 8..15),
        // and a single validity mask after the 2:1 layout mux.
        ap_int<8> col[3][6][16];
#pragma HLS ARRAY_PARTITION variable=col complete dim=0
        bool pv[8];   // P4 column j1 = -1..6 valid (pixel 4c-1+j1 inside the row)
#pragma HLS ARRAY_PARTITION variable=pv complete
        for (int j = 0; j < 8; j++) {
#pragma HLS UNROLL
          const int pa = 4 * c - 2 + j;
          pv[j] = j >= 1 && j <= 6 && pa >= 0 && pa < W;
        }
        for (int ky = 0; ky < 3; ky++) {
#pragma HLS UNROLL
          for (int i6 = 0; i6 < 6; i6++) {
#pragma HLS UNROLL
            const int ca = 2 * c - 2 + i6;
            const bool vn = ca >= 0 && ca < W;
            for (int l = 0; l < 16; l++) {
#pragma HLS UNROLL
              const int q = l >> 3, ch = l & 7;
              const int j1 = 2 * q + i6 - 1;    // P4 source column (pixel 4c-1+j1)
              const int jc = j1 < 0 ? 0 : (j1 > 5 ? 5 : j1);
              const ap_int<8> bp = (jc == 0) ? byte_at(rb[ky][0], 24 + ch)
                                  : (jc == 5) ? byte_at(rb[ky][2], ch)
                                              : byte_at(rb[ky][1], (jc - 1) * 8 + ch);
              const ap_int<8> bn = byte_at(rb[ky][i6 >> 1], (i6 & 1) * 16 + l);
              const bool v = rv[ky] && (p4i ? pv[j1 + 1] : vn);
              col[ky][i6][l] = v ? (p4i ? bp : bn) : ap_int<8>(0);
            }
          }
        }
        beat_t res = 0;
        ap_int<8> ya[2][16];
#pragma HLS ARRAY_PARTITION variable=ya complete dim=0
        const dww_t wv = dww[cg];
        const beat_t mv = dwm[cg];
        const b512_t bv = dwb[cg];
        for (int l = 0; l < 16; l++) {
#pragma HLS UNROLL
          // p0 window starts at column 1, p1 at 2 (stride 1) or 3 (stride 2)
          ap_int<40> psum = 0;
          for (int ky = 0; ky < 3; ky++) {
#pragma HLS UNROLL
            for (int kx = 0; kx < 3; kx++) {
#pragma HLS UNROLL
              const ap_int<8> x0 = col[ky][1 + kx][l];
              const ap_int<8> x1 = (st == 1) ? col[ky][2 + kx][l] : col[ky][3 + kx][l];
              const ap_int<8> w = (ap_int<8>)wv.range((ky * 3 + kx) * 128 + l * 8 + 7,
                                                      (ky * 3 + kx) * 128 + l * 8);
              ap_int<35> prod = pack2(x1, x0) * w;
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
              psum += prod;
            }
          }
          ap_int<24> a1, a0;
          unpack2(psum, a1, a0);
          const ap_int<16> M = (ap_int<16>)mv.range(l * 16 + 15, l * 16);
          const ap_int<32> B = (ap_int<32>)bv.range(l * 32 + 31, l * 32);
          ap_int<8> y0, y1;
          if (k == 1) {
            y0 = col[1][2][l];
            y1 = (st == 1) ? col[1][3][l] : col[1][4][l];
          } else {
            ap_int<48> v0 = fixshift((ap_int<48>)a0 * M + B, dw_shift);
            ap_int<48> v1 = fixshift((ap_int<48>)a1 * M + B, dw_shift);
            y0 = sat8(v0);
            y1 = sat8(v1);
          }
          const bool px1ok = p4s1 || (2 * cbx + 1) < Wo;
          ya[0][l] = y0;
          ya[1][l] = px1ok ? y1 : ap_int<8>(0);
        }
        // normal: y0 -> byte l, y1 -> 16 + l. P4 stride 1, lane l = 8q + ch:
        // pixel 2q -> byte 16q + ch, pixel 2q+1 -> byte 16q + 8 + ch.
        for (int b = 0; b < 32; b++) {
#pragma HLS UNROLL
          const int bq = b >> 3, bc = b & 7;
          const ap_int<8> vn = (b < 16) ? ya[0][b & 15] : ya[1][b & 15];
          const ap_int<8> vp = ya[bq & 1][(bq >> 1) * 8 + bc];
          res.range(b * 8 + 7, b * 8) = (ap_uint<8>)(p4s1 ? vp : vn);
        }
        out.write(res);
        if (++cg == cgi) {
          cg = 0;
          cbx++;
          c += cst;
          cr3 += cst;
          if (cr3 >= 3) { cr3 -= 3; cq3b += cgi; }
        }
      }
    }
  }
}

// 7x7 path for the 3-channel stems and the 2-channel flow branch.
// One channel group (lanes 0..3), stride 1, pad 3. Eight 64-bit row slots
// (7 in use + 1 loading) and a 5-beat register window.
// explicit 8:1 mux (a variable index into a partitioned array can be
// lowered to a wide shift by HLS)
static inline ap_uint<64> mux8_64(const ap_uint<64> rd[8], int s) {
#pragma HLS INLINE
  ap_uint<64> r;
  switch (s & 7) {
    case 0: r = rd[0]; break; case 1: r = rd[1]; break;
    case 2: r = rd[2]; break; case 3: r = rd[3]; break;
    case 4: r = rd[4]; break; case 5: r = rd[5]; break;
    case 6: r = rd[6]; break; default: r = rd[7]; break;
  }
  return r;
}
static void dw7_rows(hls::stream<beat_t> &in, hls::stream<beat_t> &out,
                     const w7_t w7, const beat_t dwm[LG_MAX_CGI],
                     const b512_t dwb[LG_MAX_CGI], int H, int W, int dw_shift) {
#pragma HLS INLINE off
#pragma HLS EXPRESSION_BALANCE off
  static ap_uint<64> lb7[8][LG_MAX_BW];
#pragma HLS ARRAY_PARTITION variable=lb7 complete dim=1
  const int BW = (W + 1) >> 1;
  const int steps = H + 4;
  ap_int<8> wt[49][4];
#pragma HLS ARRAY_PARTITION variable=wt complete dim=0
  // Fully unrolled: constant slices of w7 (plain wiring). With the t loop
  // rolled, HLS built 1568-bit variable shifters here (~30K LUT in v3.2).
  for (int t = 0; t < 49; t++)
#pragma HLS UNROLL
    for (int l = 0; l < 4; l++)
#pragma HLS UNROLL
      wt[t][l] = (ap_int<8>)w7.range((t * 4 + l) * 8 + 7, (t * 4 + l) * 8);
  ap_int<16> M[4];
  ap_int<32> B[4];
  for (int l = 0; l < 4; l++) {
#pragma HLS UNROLL
    M[l] = (ap_int<16>)dwm[0].range(l * 16 + 15, l * 16);
    B[l] = (ap_int<32>)dwb[0].range(l * 32 + 31, l * 32);
  }
DW7_STEPS:
  for (int s = 0; s < steps; s++) {
#pragma HLS LOOP_TRIPCOUNT max=228
    const bool do_load = s < H;
    const int oy = s - 4;
    const bool do_comp = oy >= 0 && oy < H;
    const int n = imax(do_load ? BW : 0, do_comp ? BW + 2 : 0);
    ap_uint<64> win[7][5];
#pragma HLS ARRAY_PARTITION variable=win complete dim=0
    // v3.3.7: dwin = window columns minus (left neighbour < 0), computed once
    // when a beat enters (2 x 8-bit decrements per row and lane instead of 49)
    ap_uint<64> dwin[7][5];
#pragma HLS ARRAY_PARTITION variable=dwin complete dim=0
    for (int r = 0; r < 7; r++)
#pragma HLS UNROLL
      for (int j = 0; j < 5; j++) {
#pragma HLS UNROLL
        win[r][j] = 0;
        dwin[r][j] = 0;
      }
  DW7_BEATS:
    for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=lb7 inter false
#pragma HLS DEPENDENCE variable=lb7 intra false
#pragma HLS LOOP_TRIPCOUNT max=394
      if (do_load && i < BW) {
        beat_t v = in.read();
        ap_uint<64> pk;
        pk.range(31, 0) = v.range(31, 0);       // px0 lanes 0..3
        pk.range(63, 32) = v.range(159, 128);   // px1 lanes 0..3
        lb7[s & 7][i] = pk;
      }
      if (do_comp) {
        ap_uint<64> rd[8];
#pragma HLS ARRAY_PARTITION variable=rd complete
        const int ia = (i < BW) ? i : 0;
        for (int sl = 0; sl < 8; sl++)
#pragma HLS UNROLL
          rd[sl] = lb7[sl][ia];
        for (int r = 0; r < 7; r++) {
#pragma HLS UNROLL
          const int y = oy - 3 + r;
          const bool v = (y >= 0 && y < H && i < BW);
          const ap_uint<64> nb = v ? mux8_64(rd, y & 7) : ap_uint<64>(0);
          const ap_uint<64> pb = win[r][4];
          ap_uint<64> nd;
          for (int l = 0; l < 4; l++) {
#pragma HLS UNROLL
            const ap_int<8> p1 = (ap_int<8>)pb.range(32 + l * 8 + 7, 32 + l * 8);   // left of px0
            const ap_int<8> x0 = (ap_int<8>)nb.range(l * 8 + 7, l * 8);
            const ap_int<8> x1 = (ap_int<8>)nb.range(32 + l * 8 + 7, 32 + l * 8);
            nd.range(l * 8 + 7, l * 8) = (ap_uint<8>)(ap_int<8>)(x0 - (ap_int<8>)(p1 < 0 ? 1 : 0));
            nd.range(32 + l * 8 + 7, 32 + l * 8) = (ap_uint<8>)(ap_int<8>)(x1 - (ap_int<8>)(x0 < 0 ? 1 : 0));
          }
          for (int j = 0; j < 4; j++) {
#pragma HLS UNROLL
            win[r][j] = win[r][j + 1];
            dwin[r][j] = dwin[r][j + 1];
          }
          win[r][4] = nb;
          dwin[r][4] = nd;
        }
        if (i >= 2) {
          const int cb = i - 2;  // output beat; window = beats cb-2 .. cb+2
          beat_t res = 0;
          for (int l = 0; l < 4; l++) {
#pragma HLS UNROLL
            ap_int<24> acc0 = 0, acc1 = 0;
            for (int part = 0; part < 4; part++) {
#pragma HLS UNROLL
              ap_int<40> ps = 0;
              for (int tt = 0; tt < 16; tt++) {
#pragma HLS UNROLL
                const int t = part * 16 + tt;
                if (t < 49) {
                  const int ky = t / 7, kx = t % 7;
                  // columns: index i10 = 1+kx (px0) / 2+kx (px1), abs 2cb-4+i10
                  // Out-of-image columns are already zero in the window:
                  // beats before 0 come from the zeroed window, beats >= BW
                  // are inserted as 0, and the pad pixel of an odd row is 0
                  // by the tensor contract. So no per-tap edge masks.
                  const int i0 = 1 + kx, i1 = 2 + kx;
                  const ap_int<8> x0 =
                      (ap_int<8>)win[ky][i0 >> 1].range((i0 & 1) * 32 + l * 8 + 7, (i0 & 1) * 32 + l * 8);
                  const ap_int<8> x1d =
                      (ap_int<8>)dwin[ky][i1 >> 1].range((i1 & 1) * 32 + l * 8 + 7, (i1 & 1) * 32 + l * 8);
                  ap_int<35> prod = pack2d(x1d, x0) * wt[t][l];
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
                  ps += prod;
                }
              }
              ap_int<24> h, lo;
              unpack2(ps, h, lo);
              acc0 += lo;
              acc1 += h;
            }
            ap_int<8> y0 = sat8(fixshift((ap_int<48>)acc0 * M[l] + B[l], dw_shift));
            ap_int<8> y1 = sat8(fixshift((ap_int<48>)acc1 * M[l] + B[l], dw_shift));
            const bool px1ok = (2 * cb + 1) < W;
            res.range(l * 8 + 7, l * 8) = (ap_uint<8>)y0;
            res.range(128 + l * 8 + 7, 128 + l * 8) = px1ok ? (ap_uint<8>)y1 : ap_uint<8>(0);
          }
          out.write(res);
        }
      }
    }
  }
}

static void dw_stage(hls::stream<beat_t> &in, hls::stream<beat_t> &out,
                     const dww_t dww[LG_MAX_CGI], const w7_t w7,
                     const beat_t dwm[LG_MAX_CGI], const b512_t dwb[LG_MAX_CGI],
                     int H, int W, int k, int st, int cgi, int dw_shift,
                     int nsrc, int sc0, int sc1, int sc2, int sc3, int sc4,
                     bool p4i, bool p4o) {
#pragma HLS INLINE off
  if (k == 7) dw7_rows(in, out, w7, dwm, dwb, H, W, dw_shift);
  else dw3_rows(in, out, dww, dwm, dwb, H, W, k, st, cgi, dw_shift, nsrc, sc0,
                sc1, sc2, sc3, sc4, p4i, p4o);
}

// =========================================================== conv: PW stage
// 16 input x LG_OL (48) output channels x 2 pixels = 1536 MAC/cycle on 768 DSPs
// (the two pixels share each weight -> pack2). For every pixel beat the
// CGi input beats are consumed once (og==0) and replayed from a small local
// buffer for the remaining output blocks.
static void pw_stage(hls::stream<beat_t> &in, hls::stream<pwo_t> &out,
                     const pwg_t pww[LG_OLG][LG_PWW_DEPTH], int npb, int cgi, int co32,
                     bool p4) {
#pragma HLS INLINE off
#pragma HLS EXPRESSION_BALANCE off
  beat_t xb[LG_MAX_CGI];
#pragma HLS BIND_STORAGE variable=xb type=ram_2p impl=lutram
  // |acc| <= 256 ch x 127 x 128 < 2^22 (LG_MAX_CGI = 16): 24-bit accumulators (v3.3.7)
  ap_int<24> acc[2][LG_OL];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=0
  const int total = npb * co32 * cgi;
  int ig = 0, og = 0, wa = 0;
  beat_t xlast = 0;
PW_LOOP:
  for (int t = 0; t < total; t++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=175616
#pragma HLS DEPENDENCE variable=xb inter RAW distance=2 true
    beat_t x;
    if (og == 0) {
      x = in.read();
      xb[ig] = x;
      xlast = x;
    } else {
      x = (cgi == 1) ? xlast : xb[ig];
    }
    pwg_t wv[LG_OLG];
#pragma HLS ARRAY_PARTITION variable=wv complete
    for (int g = 0; g < LG_OLG; g++)
#pragma HLS UNROLL
      wv[g] = pww[g][wa];
    // P4 (4 px x 8 ch per beat): input i < 8 pairs pixels (2, 0), i >= 8
    // pixels (3, 1); the host duplicates weight rows 0..7 into 8..15. The
    // two 8-term half sums of outputs 0..7 are kept apart and land as
    // acc[p][o] = pixel 2p, acc[p][8+o] = pixel 2p+1 (= P4 byte order).
    ap_int<40> psh[8];
#pragma HLS ARRAY_PARTITION variable=psh complete
    for (int o = 0; o < LG_OL; o++) {
#pragma HLS UNROLL
      // v3.3.6: one unbroken 16-term chain per output (DSP cascade); outputs
      // 0..7 also tap the chain after 8 terms (pixels 0/2) and get the other
      // half (pixels 1/3) by one subtract.
      ap_int<40> ps = 0, pl = 0;
      for (int i = 0; i < 16; i++) {
#pragma HLS UNROLL
        const ap_int<8> w = (ap_int<8>)wv[o >> 4].range(((o & 15) * 16 + i) * 8 + 7, ((o & 15) * 16 + i) * 8);
        ap_int<35> prod = pack2(byte_at(x, 16 + i), byte_at(x, i)) * w;
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
        ps += prod;
        if (o < 8 && i == 7) pl = ps;
      }
      if (o < 8) psh[o] = ps - pl;
      if (p4 && o < 8) ps = pl;
      if (p4 && o >= 8 && o < 16) ps = psh[o < 8 ? 0 : (o - 8) & 7];
      ap_int<24> h, l;
      unpack2(ps, h, l);
      acc[0][o] = (ig == 0 ? ap_int<24>(0) : acc[0][o]) + l;
      acc[1][o] = (ig == 0 ? ap_int<24>(0) : acc[1][o]) + h;
    }
    if (ig == cgi - 1) {
      pwo_t r;
      for (int p = 0; p < 2; p++)
#pragma HLS UNROLL
        for (int o = 0; o < LG_OL; o++)
#pragma HLS UNROLL
          r.range((p * LG_OL + o) * 32 + 31, (p * LG_OL + o) * 32) = (ap_uint<32>)(ap_int<32>)acc[p][o];
      out.write(r);
    }
    // counters
    wa++;
    if (++ig == cgi) {
      ig = 0;
      if (++og == co32) { og = 0; wa = 0; }
    }
  }
}

// ======================================================= conv: epilogue
// One output channel group (16 ch x 2 px) per cycle. Per lane: one DSP for
// the BN-folded requantisation, one for the residual scale, one for the
// GRU update (r*h, or z*(q-h) -- the GRU blend 127h + z(q-h) needs a single
// multiplier per lane).
static void ep_stage(hls::stream<pwo_t> &in, hls::stream<beat_t> &auxa,
                     hls::stream<beat_t> &auxb, hls::stream<beat_t> &out,
                     const beat_t epm[LG_MAX_CGO], const b512_t epb[LG_MAX_CGO],
                     int npb, int BWo, int Wo, int cgo, int flags, int ep_shift,
                     int aux_mult, bool p4) {
#pragma HLS INLINE off
  const bool relu_pre = flags & LG_F_RELU_PRE;
  const bool aux_add = flags & LG_F_AUX_ADD;
  const int act = (flags >> LG_F_ACT_SHIFT) & 3;
  const int gru = (flags >> LG_F_GRU_SHIFT) & 3;
  const bool use_a = aux_add || gru != LG_GRU_NONE;
  const bool use_b = gru == LG_GRU_Q;
  const int total = npb * cgo;
  int g = 0, bx = 0, gs = 0;   // gs: channel group within the current PW pass
  pwo_t cur = 0;
EP_LOOP:
  for (int t = 0; t < total; t++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=175616
    if (gs == 0) cur = in.read();
    const beat_t av = use_a ? auxa.read() : beat_t(0);
    const beat_t bv = use_b ? auxb.read() : beat_t(0);
    const beat_t mv = epm[g];
    const b512_t biv = epb[g];
    const bool px1ok = p4 || (2 * bx + 1) < Wo;   // P4: W % 4 == 0
    beat_t res = 0;
    for (int p = 0; p < 2; p++) {
#pragma HLS UNROLL
      // LG_OLG:1 mux of 16-lane chunks at constant bit ranges (a variable
      // .range() on the wide word would synthesise a barrel shifter per lane)
      ap_uint<512> chalf = (ap_uint<512>)cur.range(p * LG_OL * 32 + 511, p * LG_OL * 32);
      for (int q = 1; q < LG_OLG; q++)
#pragma HLS UNROLL
        if (q == gs)
          chalf = (ap_uint<512>)cur.range(p * LG_OL * 32 + q * 512 + 511, p * LG_OL * 32 + q * 512);
      for (int l = 0; l < 16; l++) {
#pragma HLS UNROLL
        // |acc| <= 256 ch x 127 x 128 < 2^22: the low 24 bits are the value,
        // so a*M+B fits one DSP48E2 multiply-add (v3.3.7; was 32x16 + LUT add)
        const ap_int<24> a = (ap_int<24>)chalf.range(l * 32 + 23, l * 32);
        const ap_int<16> M = (ap_int<16>)mv.range(l * 16 + 15, l * 16);
        const ap_int<32> B = (ap_int<32>)biv.range(l * 32 + 31, l * 32);
        ap_int<48> v48 = fixshift((ap_int<48>)a * M + B, ep_shift);
        ap_int<18> v = sat16(v48);
        if (relu_pre && v < 0) v = 0;
        const ap_int<8> xa = byte_at(av, p * 16 + l);
        const ap_int<8> xb = byte_at(bv, p * 16 + l);
        if (aux_add) {
          ap_int<26> sc = (ap_int<26>)xa * (ap_int<17>)aux_mult;
          v = v + (ap_int<18>)((sc + 128) >> 8);
        }
        ap_int<18> y;
        if (act == LG_ACT_RELU) y = v < 0 ? ap_int<18>(0) : v;
        else if (act == LG_ACT_HSIG) y = hsig_q4(v); else if (act == LG_ACT_HTANH) y = v < -16 ? ap_int<18>(-16) : (v > 16 ? ap_int<18>(16) : v);
        else y = v;
        ap_int<48> o8 = y;
        if (gru != LG_GRU_NONE) {
          // R: y = r (0..127), h = auxA ; Q: y = q (+-16), z = auxA, h = auxB
          const ap_int<9> m1 = (gru == LG_GRU_R) ? (ap_int<9>)y : (ap_int<9>)xa;
          const ap_int<10> m2 = (gru == LG_GRU_R) ? (ap_int<10>)xa : (ap_int<10>)(y - xb);
          ap_int<19> prod = m1 * m2;
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
          ap_int<20> n = (gru == LG_GRU_R) ? (ap_int<20>)prod : (ap_int<20>)(prod + (ap_int<20>)xb * 127);
          o8 = round_div127(n);
        }
        ap_int<8> r8 = sat8(o8);
        if (p == 1 && !px1ok) r8 = 0;
        res.range((p * 16 + l) * 8 + 7, (p * 16 + l) * 8) = (ap_uint<8>)r8;
      }
    }
    out.write(res);
    if (++g == cgo) {
      g = 0;
      gs = 0;
      if (++bx == BWo) bx = 0;
    } else {
      gs = (gs == LG_OLG - 1) ? 0 : gs + 1;
    }
  }
}

static void rd_aux(const beat_t *src, hls::stream<beat_t> &out, int base, int n) {
#pragma HLS INLINE off
RD_AUX:
  for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=175616
    out.write(src[base + i]);
  }
}
static void rd_aux_b(const beat_t *src, hls::stream<beat_t> &out, int base, int n) {
#pragma HLS INLINE off
RD_AUXB:
  for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=175616
    out.write(src[base + i]);
  }
}
// rp (P4O without P4I): two normal beats (pixels 4c..4c+1, 4c+2..4c+3, one
// channel group) become one P4 beat (channels 0..7 of each pixel). n counts
// input beats; II=2 matches the one-beat-per-cycle producer.
static void wr_output(beat_t *dst, hls::stream<beat_t> &in, int base, int n, bool rp) {
#pragma HLS INLINE off
  if (!rp) {
  WR_OUT:
    for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=175616
      dst[base + i] = in.read();
    }
  } else {
  WR_REPACK:
    for (int i = 0; i < (n >> 1); i++) {
#pragma HLS PIPELINE II=2
#pragma HLS LOOP_TRIPCOUNT max=87808
      const beat_t a = in.read();
      const beat_t b = in.read();
      beat_t r;
      r.range(63, 0) = a.range(63, 0);
      r.range(127, 64) = a.range(191, 128);
      r.range(191, 128) = b.range(63, 0);
      r.range(255, 192) = b.range(191, 128);
      dst[base + i] = r;
    }
  }
}

static void conv_engine(const beat_t *act_in, const beat_t *act_a,
                        const beat_t *act_b, beat_t *act_out,
                        const dww_t dww[LG_MAX_CGI], const w7_t w7,
                        const beat_t dwm[LG_MAX_CGI], const b512_t dwb[LG_MAX_CGI],
                        const pwg_t pww[LG_OLG][LG_PWW_DEPTH], const beat_t epm[LG_MAX_CGO],
                        const b512_t epb[LG_MAX_CGO], int H, int W, int BW,
                        int k, int st, int cgi, int nsrc, int sb0, int sb1,
                        int sb2, int sb3, int sb4, int sc0, int sc1, int sc2,
                        int sc3, int sc4, int npb, int BWo, int Wo, int co32,
                        int cgo, int dst, int auxa, int na, int auxb, int nb,
                        int nout, int flags, int dw_shift, int ep_shift,
                        int aux_mult) {
  const bool p4i = flags & LG_F_P4I, p4o = flags & LG_F_P4O;
  const bool p4 = p4i && p4o;          // DW/PW/epilogue on 4 px per beat
#pragma HLS INLINE off
#pragma HLS DATAFLOW
#pragma HLS STABLE variable=dww
#pragma HLS STABLE variable=w7
#pragma HLS STABLE variable=dwm
#pragma HLS STABLE variable=dwb
#pragma HLS STABLE variable=pww
#pragma HLS STABLE variable=epm
#pragma HLS STABLE variable=epb
  hls::stream<beat_t> s_in("s_in");
  hls::stream<beat_t> s_dw("s_dw");
  hls::stream<pwo_t> s_pw("s_pw");
  hls::stream<beat_t> s_a("s_auxa");
  hls::stream<beat_t> s_b("s_auxb");
  hls::stream<beat_t> s_out("s_out");
#pragma HLS STREAM variable=s_in depth=64
#pragma HLS STREAM variable=s_dw depth=32
#pragma HLS STREAM variable=s_pw depth=4
#pragma HLS STREAM variable=s_a depth=128
#pragma HLS STREAM variable=s_b depth=128
#pragma HLS STREAM variable=s_out depth=64
  rd_input(act_in, s_in, H, BW, nsrc, sb0, sb1, sb2, sb3, sb4, sc0, sc1, sc2, sc3, sc4);
  dw_stage(s_in, s_dw, dww, w7, dwm, dwb, H, W, k, st, cgi, dw_shift, nsrc, sc0,
           sc1, sc2, sc3, sc4, p4i, p4o);
  pw_stage(s_dw, s_pw, pww, npb, cgi, co32, p4);
  rd_aux(act_a, s_a, auxa, na);
  rd_aux_b(act_b, s_b, auxb, nb);
  ep_stage(s_pw, s_a, s_b, s_out, epm, epb, npb, BWo, Wo, cgo, flags, ep_shift,
           aux_mult, p4);
  wr_output(act_out, s_out, dst, nout, p4o && !p4i);
}

// ======================================================= correlation lookup
// For every left pixel: 10 level-0 and 10 level-1 (= 20 level-0 pairs) right
// positions around the current disparity -> 30 dot products of 64 channels,
// 4 per cycle (two DSP-packed pairs sharing the left feature) -> 8 cycles
// per pixel. Bilinear sampling with border clamping as grid_sample(
// align_corners=True, padding_mode='border'); same fixed-point rounding as
// the Stage-2 corr_cached contract. No cost volume is stored in DDR.
// Round half away from zero of v / 2^sh (sh >= 1):
//   v >= 0: floor((v + h) / 2^sh),  v < 0: -floor((-v + h) / 2^sh)
//   = floor((v + h - 1) / 2^sh)   with h = 2^(sh-1).
// One add with a sign carry-in instead of abs/negate/select (v3.3.7).
static ap_int<32> rdiv_pow2(ap_int<36> v, int sh) {
#pragma HLS INLINE
  const ap_int<36> h = (ap_int<36>)1 << (sh - 1);
  return (ap_int<32>)((v + h - (v < 0 ? 1 : 0)) >> sh);
}
static inline ap_int<8> sat8_32(ap_int<32> v) {
#pragma HLS INLINE
  return (ap_int<8>)(v > 127 ? ap_int<32>(127) : (v < -127 ? ap_int<32>(-127) : v));
}
static void corr_op(const beat_t *act_in, const beat_t *act_a, beat_t *act_out,
                    int H, int W, int fl, int fr, int disp, int dst, int flow_dst,
                    int corr_shift, int flow_shift) {
#pragma HLS INLINE off
#pragma HLS EXPRESSION_BALANCE off
  b512_t rfa[LG_CORR_MAXW], rfb[LG_CORR_MAXW], lf[LG_CORR_MAXW];
// true dual port: the loads write 2 words per cycle, CORR_PIX reads 2 per cycle
#pragma HLS BIND_STORAGE variable=rfa type=ram_t2p impl=bram
#pragma HLS BIND_STORAGE variable=rfb type=ram_t2p impl=bram
#pragma HLS BIND_STORAGE variable=lf type=ram_t2p impl=bram
  ap_int<32> dr[LG_CORR_MAXW + 8];
#pragma HLS ARRAY_PARTITION variable=dr cyclic factor=8
  beat_t crow[2 * (LG_CORR_MAXW / 2)], frow[LG_CORR_MAXW / 2];
#pragma HLS BIND_STORAGE variable=crow type=ram_t2p impl=bram
  const int BW = (W + 1) >> 1;
  const int DB = (W + 7) >> 3;   // disparity beats per row
  const int lim1 = W / 2 - 1;
CORR_ROWS:
  for (int y = 0; y < H; y++) {
#pragma HLS LOOP_TRIPCOUNT max=56
    // ---- load feature rows (4 groups) and disparity row
    b512_t t0 = 0, t1 = 0;
  CORR_LD:
    for (int i = 0; i < BW * 4; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=rfa inter false
#pragma HLS DEPENDENCE variable=rfb inter false
#pragma HLS LOOP_TRIPCOUNT max=392
      const int bx = i >> 2, g = i & 3;
      const beat_t r = act_in[fr + y * BW * 4 + i];
      // shift-register assembly of the 4 groups -> one write per pixel
      t0.range(383, 0) = t0.range(511, 128);
      t0.range(511, 384) = r.range(127, 0);
      t1.range(383, 0) = t1.range(511, 128);
      t1.range(511, 384) = r.range(255, 128);
      if (g == 3) {
        // the two stores go to 2bx and 2bx+1; every address is written once
        // per row and not read in this loop, so there is no real dependence
        rfa[2 * bx] = t0; rfb[2 * bx] = t0;
        rfa[2 * bx + 1] = t1; rfb[2 * bx + 1] = t1;
      }
    }
  CORR_LDL:
    for (int i = 0; i < BW * 4; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=lf inter false
#pragma HLS LOOP_TRIPCOUNT max=392
      const int bx = i >> 2, g = i & 3;
      const beat_t r = act_in[fl + y * BW * 4 + i];
      t0.range(383, 0) = t0.range(511, 128);
      t0.range(511, 384) = r.range(127, 0);
      t1.range(383, 0) = t1.range(511, 128);
      t1.range(511, 384) = r.range(255, 128);
      if (g == 3) { lf[2 * bx] = t0; lf[2 * bx + 1] = t1; }
    }
  CORR_LDD:
    for (int i = 0; i < DB; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=32
      const beat_t r = act_a[disp + y * DB + i];
      for (int j = 0; j < 8; j++)
#pragma HLS UNROLL
        dr[i * 8 + j] = (ap_int<32>)r.range(j * 32 + 31, j * 32);
    }
    // ---- per pixel: 8 cycles of 4 dot products
    // v3.3.7->8: dot products |d| <= 64 x 127 x 127 < 2^21. D is a shift
    // register (4 new values per cycle at the top), so no slot-indexed write
    // muxes; after slot 7, D[j] holds job j.
    ap_int<22> D[32];
#pragma HLS ARRAY_PARTITION variable=D complete
    const ap_uint<5> csh = corr_shift, fsh = flow_shift;   // unsigned: no left-shift path
    ap_int<8> keep[18];
#pragma HLS ARRAY_PARTITION variable=keep complete
    int x = 0, slot = 0;
    const int total = 2 * BW * 8;
  CORR_PIX:
    for (int t = 0; t < total; t++) {
#pragma HLS PIPELINE II=1
// crow is only written here (2 words, 2x and 2x+1, once per pixel pair) and
// read in CORR_WR after the loop: the reported store-store dependence is false
#pragma HLS DEPENDENCE variable=crow inter false
#pragma HLS LOOP_TRIPCOUNT max=1568
      const ap_int<32> d = (x < W) ? dr[x] : ap_int<32>(0);
      const ap_int<32> center = (ap_int<32>)(x * 256) + d;     // Q8
      const ap_int<33> c2 = (ap_int<33>)center * 2;              // Q9, level 0
      const int base0 = (int)(c2 >> 9), base1 = (int)(center >> 9);
      const int frac0 = (int)(c2 & 511), frac1 = (int)(center & 511);
      // four right-pixel indices for this slot (jobs 0..9 L0, 10..29 L1 pairs)
      int ridx[4];
#pragma HLS ARRAY_PARTITION variable=ridx complete
      for (int u = 0; u < 4; u++) {
#pragma HLS UNROLL
        const int j = slot * 4 + u;
        int idx;
        if (j < 10) {
          idx = base0 - 4 + j;
          idx = idx < 0 ? 0 : (idx > W - 1 ? W - 1 : idx);
        } else {
          const int m = (j - 10) >> 1;
          int jj = base1 - 4 + m;
          jj = jj < 0 ? 0 : (jj > lim1 ? lim1 : jj);
          idx = 2 * jj + ((j - 10) & 1);
          if (j >= 30) idx = 0;
        }
        ridx[u] = idx;
      }
      const b512_t L = lf[x < W ? x : 0];
      const b512_t R0 = rfa[ridx[0]], R1 = rfa[ridx[1]];
      const b512_t R2 = rfb[ridx[2]], R3 = rfb[ridx[3]];
      ap_int<22> dot[4];
#pragma HLS ARRAY_PARTITION variable=dot complete
      for (int pr = 0; pr < 2; pr++) {
#pragma HLS UNROLL
        const b512_t Ra = pr ? R2 : R0, Rb = pr ? R3 : R1;
        ap_int<22> sa = 0, sb = 0;   // |dot| < 2^21
        for (int q = 0; q < 4; q++) {
#pragma HLS UNROLL
          ap_int<40> ps = 0;
          for (int c = 0; c < 16; c++) {
#pragma HLS UNROLL
            const int ch = q * 16 + c;
            const ap_int<8> lv = (ap_int<8>)L.range(ch * 8 + 7, ch * 8);
            const ap_int<8> av = (ap_int<8>)Ra.range(ch * 8 + 7, ch * 8);
            const ap_int<8> bv = (ap_int<8>)Rb.range(ch * 8 + 7, ch * 8);
            ap_int<35> prod = pack2(av, bv) * lv;
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
            ps += prod;
          }
          ap_int<24> h, l;
          unpack2(ps, h, l);
          sa += h;
          sb += l;
        }
        dot[pr * 2] = sa;
        dot[pr * 2 + 1] = sb;
      }
      for (int j = 0; j < 28; j++)
#pragma HLS UNROLL
        D[j] = D[j + 4];
      for (int u = 0; u < 4; u++)
#pragma HLS UNROLL
        D[28 + u] = dot[u];
      if (slot == 7) {
        ap_int<8> res[18];
#pragma HLS ARRAY_PARTITION variable=res complete
        for (int tp = 0; tp < 9; tp++) {
#pragma HLS UNROLL
          // level 0
          const int lo0 = base0 - 4 + tp;
          const int f0 = (lo0 < 0 || lo0 >= W - 1) ? 0 : frac0;
          const ap_int<22> a0 = D[tp], b0 = D[tp + 1];
          ap_int<36> w0 = (ap_int<36>)a0 * 512 + (ap_int<36>)((ap_int<23>)(b0 - a0) * (ap_uint<9>)f0);
          ap_int<32> v0 = rdiv_pow2(w0, 1);
          res[tp] = sat8_32(v0 >> csh);
          // level 1: pooled pair sums
          const int lo1 = base1 - 4 + tp;
          const int f1 = (lo1 < 0 || lo1 >= lim1) ? 0 : frac1;
          const ap_int<23> a1 = D[10 + 2 * tp] + D[11 + 2 * tp];
          const ap_int<23> b1 = D[12 + 2 * tp] + D[13 + 2 * tp];
          ap_int<36> w1 = (ap_int<36>)a1 * 512 + (ap_int<36>)((ap_int<24>)(b1 - a1) * (ap_uint<9>)f1);
          ap_int<32> v1 = rdiv_pow2(w1, 2);
          res[9 + tp] = sat8_32(v1 >> csh);
        }
        if (x & 1) {
          beat_t g0 = 0, g1 = 0, fb = 0;
          for (int ch = 0; ch < 16; ch++) {
#pragma HLS UNROLL
            g0.range(ch * 8 + 7, ch * 8) = (ap_uint<8>)keep[ch];
            g0.range(128 + ch * 8 + 7, 128 + ch * 8) = (x < W) ? (ap_uint<8>)res[ch] : ap_uint<8>(0);
          }
          for (int ch = 0; ch < 2; ch++) {
#pragma HLS UNROLL
            g1.range(ch * 8 + 7, ch * 8) = (ap_uint<8>)keep[16 + ch];
            g1.range(128 + ch * 8 + 7, 128 + ch * 8) = (x < W) ? (ap_uint<8>)res[16 + ch] : ap_uint<8>(0);
          }
          const ap_int<32> dp = dr[x - 1];
          const ap_int<32> dc = (x < W) ? dr[x] : ap_int<32>(0);
          fb.range(7, 0) = (ap_uint<8>)sat8_32(dp >> fsh);
          fb.range(135, 128) = (x < W) ? (ap_uint<8>)sat8_32(dc >> fsh) : ap_uint<8>(0);
          crow[(x >> 1) * 2] = g0;
          crow[(x >> 1) * 2 + 1] = g1;
          frow[x >> 1] = fb;
        } else {
          for (int ch = 0; ch < 18; ch++)
#pragma HLS UNROLL
            keep[ch] = res[ch];
        }
      }
      if (++slot == 8) { slot = 0; x++; }
    }
  CORR_WR:
    for (int i = 0; i < BW * 2; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=196
      act_out[dst + y * BW * 2 + i] = crow[i];
    }
  CORR_WRF:
    for (int i = 0; i < BW; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=98
      act_out[flow_dst + y * BW + i] = frow[i];
    }
  }
}

// ===================================================== bilinear resize
// align_corners=True, exact floor(o*(in-1)*256/(out-1)) positions (Bresenham
// style incremental division), 4-tap Q8 x Q8 blend with +2^15 >> 16 rounding:
// bit-identical to the previous interp8() fixed-point formula.
static void resize_op(const beat_t *act_in, beat_t *act_out, int ih, int iw,
                      int cg, int src, int dst, int oh, int ow, int yq_q,
                      int yq_r, int xq_q, int xq_r) {
#pragma HLS INLINE off
  beat_t ra[LG_RS_MAXBEATS], rb[LG_RS_MAXBEATS];
#pragma HLS BIND_STORAGE variable=ra type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=rb type=ram_2p impl=bram
  ap_uint<128> orow0[LG_RS_MAXBEATS], orow1[LG_RS_MAXBEATS];
#pragma HLS BIND_STORAGE variable=orow0 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=orow1 type=ram_2p impl=bram
  const int BWi = (iw + 1) >> 1, BWo = (ow + 1) >> 1;
  const int yden = oh > 1 ? oh - 1 : 1, xden = ow > 1 ? ow - 1 : 1;
  int yq = 0, yr = 0;
RS_ROWS:
  for (int oy = 0; oy < oh; oy++) {
#pragma HLS LOOP_TRIPCOUNT max=56
    const int y0 = yq >> 8, yf = yq & 255;
    const int y1 = (y0 + 1 < ih) ? y0 + 1 : y0;
  RS_LD:
    for (int i = 0; i < BWi * cg; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=294
      ra[i] = act_in[src + y0 * BWi * cg + i];
    }
  RS_LD1:
    for (int i = 0; i < BWi * cg; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=294
      rb[i] = act_in[src + y1 * BWi * cg + i];
    }
    // One output pixel per cycle. Each result is a 16-lane half beat written
    // to orow0/orow1 (px0/px1); a separate loop bursts the row out. Nothing
    // is read-modify-written across iterations, and the source half of each
    // beat is picked with a 2:1 mux (constant byte offsets).
    int xq0 = 0, xr0 = 0;
    // two-pixel step: 2*(xq_q + xq_r/xden) = xq_q2 + xq_r2/xden, xq_r2 < xden
    const int xq_r2 = (2 * xq_r >= xden) ? 2 * xq_r - xden : 2 * xq_r;
    const int xq_q2 = 2 * xq_q + ((2 * xq_r >= xden) ? 1 : 0);
    // px1 of a beat sits one step after px0: xq0 + q + carry, no state needed
    const int xq_thr = xden - xq_r;   // xr0 + xq_r >= xden  <=>  xr0 >= xq_thr
    // px0 position of the NEXT beat, prepared one beat ahead so the update
    // inside the pipeline is a register copy, not an add/compare chain
    int nq0 = xq_q2, nr0 = xq_r2;
    const int xq_r2m = xq_r2 - xden;  // remainder step that wraps (negative)
    int g = 0, p = 0, wi = 0, obx = 0;
  RS_PIX:
    for (int t = 0; t < BWo * cg * 2; t++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=1176
      const int xq = (p == 0) ? xq0 : xq0 + xq_q + ((xr0 >= xq_thr) ? 1 : 0);
      const bool xvalid = (p == 0) || (2 * obx + 1) < ow;
      const int x0 = xq >> 8, xf = xq & 255;
      const int x1 = (x0 + 1 < iw) ? x0 + 1 : x0;
      const beat_t a00 = ra[(x0 >> 1) * cg + g], a01 = ra[(x1 >> 1) * cg + g];
      const beat_t a10 = rb[(x0 >> 1) * cg + g], a11 = rb[(x1 >> 1) * cg + g];
      const ap_uint<128> h00 = (x0 & 1) ? (ap_uint<128>)a00.range(255, 128) : (ap_uint<128>)a00.range(127, 0);
      const ap_uint<128> h01 = (x1 & 1) ? (ap_uint<128>)a01.range(255, 128) : (ap_uint<128>)a01.range(127, 0);
      const ap_uint<128> h10 = (x0 & 1) ? (ap_uint<128>)a10.range(255, 128) : (ap_uint<128>)a10.range(127, 0);
      const ap_uint<128> h11 = (x1 & 1) ? (ap_uint<128>)a11.range(255, 128) : (ap_uint<128>)a11.range(127, 0);
      // separable blend, no intermediate rounding: sum v*wy*wx is unchanged,
      // multipliers shrink to 8x10 and 18x10 bits (idea from the user's v3.1)
      const ap_int<10> xw0 = 256 - xf, xw1 = xf, yw0 = 256 - yf, yw1 = yf;
      const bool valid = xvalid;
      ap_uint<128> r = 0;
      for (int l = 0; l < 16; l++) {
#pragma HLS UNROLL
        const ap_int<8> v00 = (ap_int<8>)h00.range(l * 8 + 7, l * 8), v01 = (ap_int<8>)h01.range(l * 8 + 7, l * 8);
        const ap_int<8> v10 = (ap_int<8>)h10.range(l * 8 + 7, l * 8), v11 = (ap_int<8>)h11.range(l * 8 + 7, l * 8);
        const ap_int<18> yl = (ap_int<18>)v00 * yw0 + (ap_int<18>)v10 * yw1;
        const ap_int<18> yr2 = (ap_int<18>)v01 * yw0 + (ap_int<18>)v11 * yw1;
        const ap_int<28> s = (ap_int<28>)yl * xw0 + (ap_int<28>)yr2 * xw1;
        ap_int<8> o = sat8((ap_int<48>)((s + 32768) >> 16));
        r.range(l * 8 + 7, l * 8) = valid ? (ap_uint<8>)o : ap_uint<8>(0);
      }
      if (p == 0) orow0[wi] = r; else orow1[wi] = r;
      // advance: p0 -> p1 of same beat/group, then next group, then next beat
      if (p == 0) {
        p = 1;
      } else {
        p = 0;
        wi++;
        if (++g == cg) {
          g = 0;
          obx++;
          // advance px0 by 2 steps; nq0/nr0 = the position after that is
          // computed from registers here and used next beat (cg >= 1 cycles
          // later), so no add-compare-subtract chain closes in one cycle
          xq0 = nq0; xr0 = nr0;
          // both candidates in parallel, pick by sign: one adder deep
          const int sa = nr0 + xq_r2, sb = nr0 + xq_r2m;
          const bool c = sb >= 0;
          nr0 = c ? sb : sa;
          nq0 = c ? nq0 + xq_q2 + 1 : nq0 + xq_q2;
        }
      }
    }
  RS_WR:
    for (int i = 0; i < BWo * cg; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=294
      beat_t v;
      v.range(127, 0) = orow0[i];
      v.range(255, 128) = orow1[i];
      act_out[dst + oy * BWo * cg + i] = v;
    }
    yq += yq_q; yr += yq_r; if (yr >= yden) { yr -= yden; yq++; }
  }
}

// ======================================================= disparity update
static void disp_op(const beat_t *act_in, const beat_t *act_a, beat_t *act_out,
                    int H, int W, int delta, int disp, int shift) {
#pragma HLS INLINE off
  const int BW = (W + 1) >> 1, DB = (W + 7) >> 3;
  const ap_int<25> pw = (ap_int<25>)1 << shift;   // delta << shift as a DSP multiply
  ap_int<8> dl[LG_CORR_MAXW + 8];
#pragma HLS ARRAY_PARTITION variable=dl cyclic factor=8
DISP_ROWS:
  for (int y = 0; y < H; y++) {
#pragma HLS LOOP_TRIPCOUNT max=56
  DISP_LD:
    for (int i = 0; i < DB * 4; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=100
      const beat_t v = (i < BW) ? act_in[delta + y * BW + i] : beat_t(0);
      dl[2 * i] = byte_at(v, 0);
      dl[2 * i + 1] = byte_at(v, 16);
    }
  DISP_UPD:
    for (int i = 0; i < DB; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=25
      beat_t v = act_a[disp + y * DB + i];
      beat_t r;
      for (int j = 0; j < 8; j++) {
#pragma HLS UNROLL
        const int x = i * 8 + j;
        ap_int<33> dsh = dl[x] * pw;
#pragma HLS BIND_OP variable=dsh op=mul impl=dsp
        ap_int<48> s = (ap_int<48>)(ap_int<32>)v.range(j * 32 + 31, j * 32) + dsh;
        if (x >= W) s = 0;
        s = s > 2147483647 ? ap_int<48>(2147483647) : (s < -2147483647 ? ap_int<48>(-2147483647) : s);
        r.range(j * 32 + 31, j * 32) = (ap_uint<32>)(ap_int<32>)s;
      }
      act_out[disp + y * DB + i] = r;
    }
  }
}

// ===================================================================== UPS
// Convex 4x upsampling, run once after the last iteration. Dataflow, II=1:
//   ups_rd_a (taps 0..7) ─┐
//   ups_rd_b (tap 8)     ─┼─► ups_front ─► ups_lanes ─► ups_div ─► ups_asm ─► ups_wr
//   ups_rd_d (disparity) ─┘    window,      max, exp,    16-stage    output     row
//                              logits       9-tap MAC    divider     beats      bursts
// Mask beats arrive 9 per pixel pair (one per tap, 2 px x 16 subpixels);
// UPS_L subpixels per cycle, 32/UPS_L steps per pair (max(9, 32/UPS_L)
// cycles). Mask beats sit in per-tap LUTRAM ping-pong buffers and logits are
// picked by small word muxes (no variable shifts of wide words); the divider
// is explicitly staged long division on a 22-bit partial remainder.
typedef ap_uint<17> ex_t;
#define UPS_NT (LG_UPS_LANES * 9)

static void ups_load_ex(const beat_t *prm, int base, ex_t ex[UPS_NT][256]) {
#pragma HLS INLINE off
  beat_t b = 0;
UPS_EX:
  for (int e = 0; e < 256; e++) {
#pragma HLS PIPELINE II=1
    if ((e & 7) == 0) b = prm[base + (e >> 3)];
    const ex_t v = (ex_t)b.range(16, 0);
    for (int i = 0; i < UPS_NT; i++) {
#pragma HLS UNROLL
      ex[i][e] = v;
    }
    b >>= 32;
  }
}

static void ups_rd_a(const beat_t *src, hls::stream<beat_t> &out, int base, int n) {
#pragma HLS INLINE off
UPS_RDA:
  for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=87808
    out.write(src[base + i]);
  }
}
static void ups_rd_b(const beat_t *src, hls::stream<beat_t> &out, int base, int n) {
#pragma HLS INLINE off
UPS_RDB:
  for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=10976
    out.write(src[base + i]);
  }
}
static void ups_rd_d(const beat_t *src, hls::stream<beat_t> &out, int base, int n) {
#pragma HLS INLINE off
UPS_RDD:
  for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=1400
    out.write(src[base + i]);
  }
}

static inline ap_int<16> ups_q6(ap_int<32> d) {
  // round_away(d / 4), saturated to +-32767
  const ap_int<33> a = d < 0 ? (ap_int<33>)(-(ap_int<33>)d) : (ap_int<33>)d;
  const ap_int<33> r = (a + 2) >> 2;
  const ap_int<33> s = r > 32767 ? ap_int<33>(32767) : r;
  return (ap_int<16>)(d < 0 ? (ap_int<33>)(-s) : s);
}

#define UPS_L LG_UPS_LANES
#define UPS_S (32 / UPS_L)                 // compute steps per pixel pair
#define UPS_PER (UPS_S > 12 ? UPS_S : 12)  // cycles per pixel pair (>= 9 reads + slack)
typedef ap_uint<8 * UPS_L> ups_w_t;        // UPS_L logits of one tap

struct ups_f_t {                 // front -> lanes: one step
  ap_uint<72 * UPS_L> m;         // logits, lane l tap t at byte l*9+t
  ap_uint<144> d;                // Q6 window, tap t at bits 16t
  bool pad;
};
struct ups_n_t {                 // lanes -> divider
  ap_uint<38 * UPS_L> num;       // signed numerators
  ap_uint<21 * UPS_L> den;
  bool pad;
};

// Stage 1: stream mask beats and disparity rows, form the window and the
// logits of UPS_L subpixels per step. Only small word muxes, no wide shifts.
static void ups_front(hls::stream<beat_t> &sa, hls::stream<beat_t> &sb,
                      hls::stream<beat_t> &sd, hls::stream<ups_f_t> &sf, int H, int W) {
#pragma HLS INLINE off
  const int BW = (W + 1) >> 1, DB = (W + 7) >> 3;
  ap_uint<32> dq[3][LG_UPS_MAXBW + 4];
#pragma HLS ARRAY_PARTITION variable=dq complete dim=1
#pragma HLS ARRAY_PARTITION variable=dq cyclic factor=4 dim=2
  // Mask beats, one small LUTRAM per tap, triple-buffered by pixel pair:
  // pair bx is written (slot ws) while pair bx-1 is read (slot rs). Tap 8 of
  // a pair is written >= 3 cycles before its first read, and a slot is
  // rewritten a full pair period after its last read, so the false
  // dependences below are safe for any pipeline depth < 3.
  beat_t pb[9][3];
#pragma HLS ARRAY_PARTITION variable=pb complete dim=1
#pragma HLS BIND_STORAGE variable=pb type=ram_s2p impl=lutram
  int ls = 0, sc = 0;
UPS_ROWS:
  for (int y = 0; y < H; y++) {
#pragma HLS LOOP_TRIPCOUNT max=56
    const int r0 = (y == 0) ? 0 : y + 1;
  UPS_LDR:
    for (int r = r0; r <= y + 1; r++) {
#pragma HLS LOOP_TRIPCOUNT max=2
      if (r < H) {
      UPS_LDB:
        for (int i = 0; i < DB; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=32
          const beat_t v = sd.read();
          for (int j = 0; j < 4; j++) {
#pragma HLS UNROLL
            const int x0 = i * 8 + 2 * j;
            ap_int<16> lo = ups_q6((ap_int<32>)v.range(64 * j + 31, 64 * j));
            ap_int<16> hi = ups_q6((ap_int<32>)v.range(64 * j + 63, 64 * j + 32));
            if (x0 >= W) lo = 0;
            if (x0 + 1 >= W) hi = 0;
            ap_uint<32> pr;
            pr.range(15, 0) = (ap_uint<16>)lo;
            pr.range(31, 16) = (ap_uint<16>)hi;
            for (int s = 0; s < 3; s++)
#pragma HLS UNROLL
              if (s == ls) dq[s][i * 4 + j] = pr;
          }
        }
        ls = ls == 2 ? 0 : ls + 1;
      }
    }
    const int sm = sc == 0 ? 2 : sc - 1, sp = sc == 2 ? 0 : sc + 1;
    const bool vm = y > 0, vp = y + 1 < H;
    ap_uint<32> wp[3], wc[3], wn[3], rv0[3];
#pragma HLS ARRAY_PARTITION variable=wp complete
#pragma HLS ARRAY_PARTITION variable=wc complete
#pragma HLS ARRAY_PARTITION variable=wn complete
#pragma HLS ARRAY_PARTITION variable=rv0 complete
    for (int s = 0; s < 3; s++)
#pragma HLS UNROLL
      rv0[s] = dq[s][0];
    for (int r = 0; r < 3; r++) {
#pragma HLS UNROLL
      wp[r] = 0; wc[r] = 0;
      const int sl = r == 0 ? sm : (r == 1 ? sc : sp);
      const bool ok = r == 0 ? vm : (r == 2 ? vp : true);
      wn[r] = ok ? rv0[sl] : ap_uint<32>(0);
    }
    int bx = 0, k = 0, ws = 0, rs = 0;
  UPS_PIX:
    for (int it = 0; it < (BW + 1) * UPS_PER; it++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=1584
#pragma HLS DEPENDENCE variable=pb inter false
#pragma HLS DEPENDENCE variable=pb intra false
      if (bx < BW && k < 9) {
        const beat_t v = (k < 8) ? sa.read() : sb.read();
        for (int t = 0; t < 9; t++)
#pragma HLS UNROLL
          if (t == k) pb[t][ws] = v;
      }
      const int cp = bx - 1;
      if (bx > 0 && k < UPS_S) {
        const int p = k >= UPS_S / 2 ? 1 : 0;
        ups_f_t f;
        for (int r = 0; r < 3; r++) {
#pragma HLS UNROLL
          const ap_uint<16> c0 = p ? wc[r].range(15, 0) : wp[r].range(31, 16);
          const ap_uint<16> c1 = p ? wc[r].range(31, 16) : wc[r].range(15, 0);
          const ap_uint<16> c2 = p ? wn[r].range(15, 0) : wc[r].range(31, 16);
          f.d.range(r * 48 + 15, r * 48) = c0;
          f.d.range(r * 48 + 31, r * 48 + 16) = c1;
          f.d.range(r * 48 + 47, r * 48 + 32) = c2;
        }
        for (int t = 0; t < 9; t++) {
#pragma HLS UNROLL
          const beat_t bt = pb[t][rs];
          ups_w_t wd[UPS_S];
#pragma HLS ARRAY_PARTITION variable=wd complete
          for (int q = 0; q < UPS_S; q++)
#pragma HLS UNROLL
            wd[q] = bt.range(q * 8 * UPS_L + 8 * UPS_L - 1, q * 8 * UPS_L);
          const ups_w_t w = wd[k];
          for (int l = 0; l < UPS_L; l++)
#pragma HLS UNROLL
            f.m.range((l * 9 + t) * 8 + 7, (l * 9 + t) * 8) = w.range(l * 8 + 7, l * 8);
        }
        f.pad = 2 * cp + p >= W;
        sf.write(f);
      }
      if (k == UPS_PER - 1) {
        rs = ws;
        ws = ws == 2 ? 0 : ws + 1;
        const int ni = bx + 1;
        ap_uint<32> rv[3];
#pragma HLS ARRAY_PARTITION variable=rv complete
        for (int s = 0; s < 3; s++)
#pragma HLS UNROLL
          rv[s] = dq[s][ni];
        for (int r = 0; r < 3; r++) {
#pragma HLS UNROLL
          const int sl = r == 0 ? sm : (r == 1 ? sc : sp);
          const bool ok = (r == 0 ? vm : (r == 2 ? vp : true)) && ni < BW;
          wp[r] = wc[r];
          wc[r] = wn[r];
          wn[r] = ok ? rv[sl] : ap_uint<32>(0);
        }
        k = 0;
        bx++;
      } else {
        k++;
      }
    }
    sc = sc == 2 ? 0 : sc + 1;
  }
}

// Stage 2: per lane max, exp LUT and the 9-tap MAC (DSP). Feed-forward.
static void ups_lanes(hls::stream<ups_f_t> &sf, hls::stream<ups_n_t> &sn,
                      const ex_t ex[UPS_NT][256], int n) {
#pragma HLS INLINE off
UPS_LANE:
  for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=175616
    const ups_f_t f = sf.read();
    ups_n_t o;
    o.pad = f.pad;
    for (int l = 0; l < UPS_L; l++) {
#pragma HLS UNROLL
      ap_int<8> m[9];
      ap_int<16> d[9];
#pragma HLS ARRAY_PARTITION variable=m complete
#pragma HLS ARRAY_PARTITION variable=d complete
      for (int t = 0; t < 9; t++) {
#pragma HLS UNROLL
        m[t] = (ap_int<8>)f.m.range((l * 9 + t) * 8 + 7, (l * 9 + t) * 8);
        d[t] = (ap_int<16>)f.d.range(t * 16 + 15, t * 16);
      }
      const ap_int<8> m01 = m[0] > m[1] ? m[0] : m[1];
      const ap_int<8> m23 = m[2] > m[3] ? m[2] : m[3];
      const ap_int<8> m45 = m[4] > m[5] ? m[4] : m[5];
      const ap_int<8> m67 = m[6] > m[7] ? m[6] : m[7];
      const ap_int<8> ma = m01 > m23 ? m01 : m23;
      const ap_int<8> mb = m45 > m67 ? m45 : m67;
      const ap_int<8> mc = ma > mb ? ma : mb;
      const ap_int<8> mx = mc > m[8] ? mc : m[8];
      ap_int<38> num = 0;
      ap_uint<21> den = 0;
      for (int t = 0; t < 9; t++) {
#pragma HLS UNROLL
        const ap_uint<8> kk = (ap_uint<8>)(ap_int<9>)(mx - m[t]);
        const ex_t e = ex[l * 9 + t][kk];
        const ap_int<34> pr = (ap_int<18>)e * d[t];
#pragma HLS BIND_OP variable=pr op=mul impl=dsp latency=3
        num += pr;
        den += e;
      }
      o.num.range(l * 38 + 37, l * 38) = (ap_uint<38>)num;
      o.den.range(l * 21 + 20, l * 21) = den;
    }
    sn.write(o);
  }
}

// Stage 3: exact round-half-away divide on DSPs. A = |num| + den/2 and
// q = floor(A / den) < 2^16. The denominator lies in [2^16, 9 * 2^16], so it
// is normalised by a 0..3 bit shift; a piecewise-linear reciprocal ROM
// (ups_recip_rom.h) plus one multiply gives q0 within +-1 of q, and one
// multiply-back step (remainder sign / compare) makes it exact. Feed-forward.
static void ups_div(hls::stream<ups_n_t> &sn, hls::stream<ap_uint<16 * UPS_L> > &sc, int n) {
#pragma HLS INLINE off
  static const ap_uint<33> rom_a[1024] = UPS_RECIP_INIT;
  static const ap_uint<33> rom_b[1024] = UPS_RECIP_INIT;
#pragma HLS BIND_STORAGE variable=rom_a type=rom_2p impl=bram
#pragma HLS BIND_STORAGE variable=rom_b type=rom_2p impl=bram
UPS_DIV:
  for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=175616
    const ups_n_t v = sn.read();
    ap_uint<16 * UPS_L> ch = 0;
    for (int l = 0; l < UPS_L; l++) {
#pragma HLS UNROLL
      const ap_int<38> num = (ap_int<38>)v.num.range(l * 38 + 37, l * 38);
      const ap_uint<21> den = v.den.range(l * 21 + 20, l * 21);
      const ap_uint<37> a = (num < 0 ? (ap_uint<37>)(-num) : (ap_uint<37>)num) + (den >> 1);
      const int sh = den < (1 << 17) ? 3 : (den < (1 << 18) ? 2 : (den < (1 << 19) ? 1 : 0));
      ap_uint<20> dn;
      switch (sh) {
        case 3: dn = den << 3; break;
        case 2: dn = den << 2; break;
        case 1: dn = den << 1; break;
        default: dn = den; break;
      }
      const ap_uint<10> ix = dn.range(18, 9);
      const ap_uint<9> fr = dn.range(8, 0);
      const ap_uint<33> e = (l & 1) ? rom_b[ix] : rom_a[ix];
      const ap_uint<22> c0 = e.range(32, 11);
      const ap_uint<11> sl = e.range(10, 0);
      ap_uint<20> cf = sl * fr;
#pragma HLS BIND_OP variable=cf op=mul impl=dsp
      const ap_uint<22> R = c0 - (cf >> 9);
      ap_uint<59> p = a * R;
#pragma HLS BIND_OP variable=p op=mul impl=dsp
      ap_uint<18> q0;
      switch (sh) {
        case 3: q0 = p.range(54, 37); break;
        case 2: q0 = p.range(55, 38); break;
        case 1: q0 = p.range(56, 39); break;
        default: q0 = p.range(57, 40); break;
      }
      ap_uint<39> qd = q0 * den;
#pragma HLS BIND_OP variable=qd op=mul impl=dsp
      const ap_int<40> r = (ap_int<40>)a - (ap_int<40>)qd;
      ap_uint<18> q = q0;
      if (r < 0) q = q0 - 1;
      else if (r >= (ap_int<40>)den) q = q0 + 1;
      const ap_uint<16> qq = q > 32767 ? ap_uint<16>(32767) : (ap_uint<16>)q;
      ap_int<16> o = num < 0 ? (ap_int<16>)(-(ap_int<17>)qq) : (ap_int<16>)qq;
      if (v.pad) o = 0;
      ch.range(l * 16 + 15, l * 16) = (ap_uint<16>)o;
    }
    sc.write(ch);
  }
}

// Stage 4: build the 4 output-row beats of each pair of pairs. Outputs of a
// row arrive in increasing x, so each row register shifts UPS_L values in
// from the top (constant shift); a half-filled last beat is shifted down.
static void ups_asm(hls::stream<ap_uint<16 * UPS_L> > &sc, hls::stream<beat_t> &so, int H, int W) {
#pragma HLS INLINE off
  const int BW = (W + 1) >> 1;
  beat_t ob[4];
#pragma HLS ARRAY_PARTITION variable=ob complete
  for (int a = 0; a < 4; a++)
#pragma HLS UNROLL
    ob[a] = 0;
  int cp = 0, j = 0;
UPS_ASM:
  for (int i = 0; i < H * BW * UPS_S; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=175616
    const ap_uint<16 * UPS_L> ch = sc.read();
    const int p = j >= UPS_S / 2 ? 1 : 0;
    const int sub = (j - p * (UPS_S / 2)) * UPS_L;   // dy*4 + dx0
    const int dy = sub >> 2, dx0 = sub & 3;
    const bool rowend = p == 1 && dx0 + UPS_L == 4;
    const bool full = rowend && (cp & 1) == 1;
    const bool half = rowend && (cp & 1) == 0 && cp == BW - 1;
    beat_t w = ob[0];
    for (int a = 1; a < 4; a++)
#pragma HLS UNROLL
      if (a == dy) w = ob[a];
    w = (w >> (16 * UPS_L)) | ((beat_t)ch << (256 - 16 * UPS_L));
    if (full || half) so.write(half ? (beat_t)(w >> 128) : w);   // one write site
    for (int a = 0; a < 4; a++)
#pragma HLS UNROLL
      if (a == dy) ob[a] = (full || half) ? beat_t(0) : w;
    if (j == UPS_S - 1) {
      j = 0;
      cp = cp == BW - 1 ? 0 : cp + 1;
    } else {
      j++;
    }
  }
}

static void ups_wr(hls::stream<beat_t> &so, beat_t *dst, int base, int H, int W) {
#pragma HLS INLINE off
  const int BW = (W + 1) >> 1, OB = (BW + 1) >> 1;
  beat_t obuf[4][(LG_UPS_MAXBW + 1) / 2];
#pragma HLS ARRAY_PARTITION variable=obuf complete dim=1
UPS_WROWS:
  for (int y = 0; y < H; y++) {
#pragma HLS LOOP_TRIPCOUNT max=56
    int dy = 0, ob = 0;
  UPS_FILL:
    for (int i = 0; i < OB * 4; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=196
      const beat_t v = so.read();
      for (int q = 0; q < 4; q++)
#pragma HLS UNROLL
        if (q == dy) obuf[q][ob] = v;
      if (dy == 3) { dy = 0; ob++; } else dy++;
    }
    const int rb = base + y * 4 * OB;
    dy = 0; ob = 0;
  UPS_WRB:
    for (int i = 0; i < OB * 4; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT max=196
      beat_t v = 0;
      for (int q = 0; q < 4; q++)
#pragma HLS UNROLL
        if (q == dy) v = obuf[q][ob];
      dst[rb + i] = v;
      if (ob == OB - 1) { ob = 0; dy++; } else ob++;
    }
  }
}

static void ups_op(const beat_t *act_in, const beat_t *act_a, const beat_t *act_b,
                   beat_t *act_out, const ex_t ex[UPS_NT][256], int H, int W,
                   int mask_a, int mask_b, int disp, int dst) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
  hls::stream<beat_t> sa("ups_sa"), sb("ups_sb"), sd("ups_sd"), so("ups_so");
  hls::stream<ups_f_t> sf("ups_sf");
  hls::stream<ups_n_t> sn("ups_sn");
  hls::stream<ap_uint<16 * UPS_L> > sc("ups_sc");
#pragma HLS STREAM variable=sa depth=16
#pragma HLS STREAM variable=sb depth=4
#pragma HLS STREAM variable=sd depth=16
#pragma HLS STREAM variable=sf depth=4
#pragma HLS STREAM variable=sn depth=4
#pragma HLS STREAM variable=sc depth=4
#pragma HLS STREAM variable=so depth=8
  const int BW = (W + 1) >> 1, DB = (W + 7) >> 3;
  const int n = H * BW * UPS_S;
  ups_rd_a(act_in, sa, mask_a, H * BW * 8);
  ups_rd_b(act_b, sb, mask_b, H * BW);
  ups_rd_d(act_a, sd, disp, H * DB);
  ups_front(sa, sb, sd, sf, H, W);
  ups_lanes(sf, sn, ex, n);
  ups_div(sn, sc, n);
  ups_asm(sc, so, H, W);
  ups_wr(so, act_out, dst, H, W);
}


// ==================================================================== top
extern "C" void lg_accel_top(const beat_t *prm, const beat_t *act_in,
                             const beat_t *act_a, const beat_t *act_b,
                             beat_t *act_out, int n_cmd, int *status) {
#pragma HLS INTERFACE m_axi port=prm offset=slave bundle=gprm depth=65536 max_read_burst_length=64 num_read_outstanding=8
// depth only sizes the cosim memory model; it does not change the RTL.
#ifdef LG_COSIM
#pragma HLS INTERFACE m_axi port=act_in offset=slave bundle=gin depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=act_a offset=slave bundle=ga depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=act_b offset=slave bundle=gb depth=65536 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=act_out offset=slave bundle=gout depth=65536 max_write_burst_length=64 num_write_outstanding=16
#else
#pragma HLS INTERFACE m_axi port=act_in offset=slave bundle=gin depth=4194304 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=act_a offset=slave bundle=ga depth=4194304 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=act_b offset=slave bundle=gb depth=4194304 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=act_out offset=slave bundle=gout depth=4194304 max_write_burst_length=64 num_write_outstanding=16
#endif
#pragma HLS INTERFACE s_axilite port=n_cmd bundle=control
#pragma HLS INTERFACE s_axilite port=status bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

  static dww_t dww[LG_MAX_CGI];
  static w7_t w7;
  static beat_t dwm[LG_MAX_CGI];
  static b512_t dwb[LG_MAX_CGI];
  static pwg_t pww[LG_OLG][LG_PWW_DEPTH];
#pragma HLS ARRAY_PARTITION variable=pww complete dim=1
  static beat_t epm[LG_MAX_CGO];
  static b512_t epb[LG_MAX_CGO];
#pragma HLS BIND_STORAGE variable=dww type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=pww type=ram_2p impl=bram
  static ex_t upsx[UPS_NT][256];
#pragma HLS ARRAY_PARTITION variable=upsx complete dim=1
#pragma HLS BIND_STORAGE variable=upsx type=ram_1p impl=bram

  int done = 0;
CMD_LOOP:
  for (int ci = 0; ci < n_cmd; ci++) {
#pragma HLS LOOP_TRIPCOUNT max=160
    int c[LG_CMD_WORDS];
#pragma HLS ARRAY_PARTITION variable=c complete
    for (int j = 0; j < 4; j++) {
#pragma HLS PIPELINE II=1
      beat_t b = prm[ci * 4 + j];
      for (int q = 0; q < 8; q++)
#pragma HLS UNROLL
        c[j * 8 + q] = (int)(ap_int<32>)b.range(q * 32 + 31, q * 32);
    }
    const int op = c[C_OP];
    if (op == LG_OP_END) break;
    const int H = c[C_H], W = c[C_W];
    if (op == LG_OP_CONV) {
      const int k = c[C_K], st = c[C_STRIDE], cgi = c[C_CGI], co = c[C_CO];
      const int cgo = (co + 15) >> 4, co32 = (co + LG_OL - 1) / LG_OL;   // co32: PW passes
      const int flags = c[C_FLAGS];
      const bool p4i = flags & LG_F_P4I, p4o = flags & LG_F_P4O;
      const int BW = p4i ? (W >> 2) : ((W + 1) >> 1);
      const int Ho = (st == 2) ? ((H + 1) >> 1) : H;
      const int Wo = (st == 2) ? ((W + 1) >> 1) : W;
      const int BWo = (p4i && p4o) ? (Wo >> 2) : ((Wo + 1) >> 1);   // DW/PW/epilogue beats per row
      const int npb = Ho * BWo;
      const int gru = (flags >> LG_F_GRU_SHIFT) & 3;
      const bool use_a = (flags & LG_F_AUX_ADD) || gru != LG_GRU_NONE;
      const bool use_b = gru == LG_GRU_Q;
      load_conv_params(prm, c[C_PRM], k, cgi, cgo, co32, dww, w7, dwm, dwb, pww,
                       epm, epb);
      conv_engine(act_in, act_a, act_b, act_out, dww, w7, dwm, dwb, pww, epm, epb,
                  H, W, BW, k, st, cgi, c[C_NSRC], c[C_SRC0], c[C_SRC0 + 1],
                  c[C_SRC0 + 2], c[C_SRC0 + 3], c[C_SRC0 + 4], c[C_SRCCG0],
                  c[C_SRCCG0 + 1], c[C_SRCCG0 + 2], c[C_SRCCG0 + 3],
                  c[C_SRCCG0 + 4], npb, BWo, Wo, co32, cgo, c[C_DST], c[C_AUXA],
                  use_a ? npb * cgo : 0, c[C_AUXB], use_b ? npb * cgo : 0,
                  npb * cgo, flags, c[C_DWSHIFT], c[C_EPSHIFT], c[C_AUXMULT]);
    } else if (op == LG_OP_CORR) {
      corr_op(act_in, act_a, act_out, H, W, c[C_SRC0], c[C_SRC0 + 1], c[C_AUXA],
              c[C_DST], c[C_X0], c[C_X1], c[C_X2]);
    } else if (op == LG_OP_RESIZE) {
      resize_op(act_in, act_out, H, W, c[C_CGI], c[C_SRC0], c[C_DST], c[C_X0],
                c[C_X1], c[C_X2], c[C_X3], c[C_X4], c[C_X5]);
    } else if (op == LG_OP_DISP) {
      disp_op(act_in, act_a, act_out, H, W, c[C_SRC0], c[C_AUXA], c[C_X1]);
    } else if (op == LG_OP_UPS) {
      ups_load_ex(prm, c[C_PRM], upsx);
      ups_op(act_in, act_a, act_b, act_out, upsx, H, W, c[C_SRC0], c[C_SRC0 + 1],
             c[C_AUXA], c[C_DST]);
    }
    done = ci + 1;
  }
  *status = done;
}
