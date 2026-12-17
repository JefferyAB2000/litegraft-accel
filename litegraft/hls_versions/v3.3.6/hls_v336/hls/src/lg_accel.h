// LiteGRAFT v2 -- shared-engine HLS accelerator (v3 restructure)
// Target: Vitis HLS 2020.2, ZCU102 (xczu9eg-ffvb1156-2-e), 200 MHz.
//
// ONE fused separable-convolution engine (DW k1/3/7 -> PW 16x32 -> epilogue)
// executes every learned convolution of the model, driven by a command list
// stored in DDR: matching encoder (left+right), context encoder, ConvGRU
// z/r/q gates (with the context projections folded in), motion encoder and
// flow head. Three small auxiliary units implement the non-convolution ops:
// on-the-fly 1-D correlation lookup, bilinear (align_corners) resize, and the
// disparity update.
//
// Activation tensors live in DDR in a pixel-major packed layout:
//     beat index = base + (y * BW + bx) * CG + g          (BW = ceil(W/2))
// one 256-bit beat = 2 horizontally adjacent pixels x 16 channels (INT8).
//     byte (p*16 + c) of a beat = pixel (2*bx+p), channel (16*g+c)
// The pad pixel of an odd-width row and pad channels are always zero.
//
// Integer contract (all symmetric, saturating to [-127, 127]):
//   DW  : y = sat8(((sum_k x*w) * Mdw[c] + Bdw[c]) >> dw_shift)
//   PW  : acc = sum_ci y*w                      (INT32)
//   EPI : v = sat16((acc * Mep[c] + Bep[c]) >> ep_shift)   (BN folded)
//         if RELU_PRE v = max(v,0)
//         if AUX_ADD  v = v + ((auxA * aux_mult + 128) >> 8)
//         act: NONE | RELU | HSIG (Q4 -> Q7 0..127) | HTANH (Q4 clamp +-16)
//         gru R : out = round(r * h / 127)                 (h = auxA)
//         gru Q : out = round((127*h + z*(q - h)) / 127)  (z = auxA, h = auxB)
//         out = sat8(...)
#pragma once
#include <stdint.h>
// Wide packed words (PW weight tile is 4096 bits) need a larger ap_int limit.
#ifndef AP_INT_MAX_W
#define AP_INT_MAX_W 4096
#endif
#include <ap_int.h>
#include <hls_stream.h>

// ------------------------------------------------------------ configuration
#define LG_PX        2      // pixels per beat
#define LG_CL        16     // channels per beat (one channel group)
#define LG_OL        48     // PW output lanes per cycle (3 channel groups; v3.3.5, was 32)
#define LG_OLG       (LG_OL / 16)   // channel groups per PW pass
#define LG_PW_WB     (LG_OL / 2)    // beats per PW weight word (LG_OL x 16 x INT8)
#define LG_MAX_W     784    // widest feature row (full resolution)
#define LG_MAX_BW    (LG_MAX_W / LG_PX)
#define LG_MAX_CGI   16     // max input channel groups (256 channels)
#define LG_MAX_CGO   8      // max output channel groups (128 channels)
#define LG_MAX_CO32  (LG_MAX_CGO / 2)
#define LG_LB_DEPTH  576    // per line-buffer bank: ceil(BW/3)*CGi must fit
#define LG_PWW_DEPTH 64     // ceil(CO/LG_OL) * CGi must fit
#define LG_K7_LANES  4      // 7x7 depthwise path: channels 0..3 of group 0
#define LG_CORR_MAXW 256    // correlation feature width (56x196 -> 196)
#define LG_RS_MAXBEATS 1024 // resize input row: BWi * CG must fit
#define LG_CMD_WORDS 32     // int32 words per command (4 beats)
#define LG_UPS_MAXBW 128    // UPS: low-res pairs per row (W <= 256)
#ifndef LG_UPS_LANES
#define LG_UPS_LANES 2      // UPS: subpixels per cycle (2 or 4)
#endif

typedef ap_uint<256> beat_t;
// One PW weight word (LG_OL out x 16 in INT8) is stored as LG_OLG slices of
// 16 outputs (2048 bits each): Vitis HLS 2020.2 rejects ap_uint member
// functions above 4096 bits (HLS 214-125), so no type may be wider.
typedef ap_uint<2048> pwg_t;
typedef ap_uint<1152> dww_t;   // 9 taps x 16 lanes INT8
typedef ap_uint<1568> w7_t;    // 49 taps x 4 lanes INT8

// ------------------------------------------------------------------ opcodes
enum LgOp {
  LG_OP_END = 0,
  LG_OP_CONV = 1,     // fused DW -> PW -> epilogue
  LG_OP_CORR = 2,     // correlation lookup (18 taps) + flow tensor
  LG_OP_RESIZE = 3,   // bilinear align_corners resize
  LG_OP_DISP = 4,     // disparity += delta << shift
  LG_OP_UPS = 5       // convex 4x upsampling of the disparity (once, after the last iteration)
};
enum LgAct { LG_ACT_NONE = 0, LG_ACT_RELU = 1, LG_ACT_HSIG = 2, LG_ACT_HTANH = 3 };
enum LgGru { LG_GRU_NONE = 0, LG_GRU_R = 1, LG_GRU_Q = 2 };
#define LG_F_RELU_PRE   (1 << 0)
#define LG_F_AUX_ADD    (1 << 1)
#define LG_F_ACT_SHIFT  2      // 2 bits
#define LG_F_GRU_SHIFT  4      // 2 bits
// v3.3.5 4-pixel packing ("P4") for tensors with <= 8 channels: one beat holds
// 4 px x 8 ch, byte p*8 + c, BW = W/4 beats per row (W % 4 == 0, CG = 1).
//   P4I + P4O, stride 1, k 1/3 : P4 in, P4 out (DW/PW/epilogue on 4 px/beat).
//   P4I, stride 2, k 1/3       : P4 in, normal out (one output beat per input beat).
//   P4O alone (any k, CO <= 8) : normal in, output repacked to P4 at the write.
// Aux tensors use the output layout. The host duplicates the per-channel
// parameters of channels 0..7 into lanes 8..15 (DW taps, DW and epilogue
// multiplier/bias, PW input rows 8..15 = rows 0..7).
#define LG_F_P4I        (1 << 6)
#define LG_F_P4O        (1 << 7)

// ------------------------------------------------------- command word index
// Common
#define C_OP        0
#define C_H         1   // input height
#define C_W         2   // input width
#define C_K         3   // DW kernel: 1 (bypass), 3, 7
#define C_STRIDE    4   // 1 or 2 (k=7: 1 only)
#define C_CGI       5   // total input channel groups (sum of src_cg)
#define C_NSRC      6   // 1..5 concatenated input tensors
#define C_SRC0      7   // 7..11  source base (beat index)
#define C_SRCCG0    12  // 12..16 source channel groups
#define C_CO        17  // output channels
#define C_DST       18
#define C_AUXA      19
#define C_AUXB      20
#define C_FLAGS     21
#define C_DWSHIFT   22  // must be 8, 16 or 24 (hard-wired shift mux)
#define C_EPSHIFT   23  // must be 8, 16 or 24
#define C_AUXMULT   24
#define C_PRM       25  // parameter blob base (beat index into prm)
#define C_X0        26  // op specific 26..31
#define C_X1        27
#define C_X2        28
#define C_X3        29
#define C_X4        30
#define C_X5        31
// CORR : SRC0 = left features (4 groups), SRC0+1 = right features,
//        AUXA = disparity (int32 Q8, [H][ceil(W/8)] beats), DST = corr tensor
//        (2 groups: ch 0..8 level0, 9..17 level1), X0 = flow tensor dst
//        (1 group: ch0 = sat8(disp >> flow_shift)), X1 = corr_shift,
//        X2 = flow_shift.
// RESIZE: SRC0 input (H,W,CGI), DST output (X0=OH, X1=OW). Exact
//        floor(o*(in-1)*256/(out-1)) positions via incremental division:
//        X2 = (ih-1)*256 / (oh-1) quotient, X3 = remainder,
//        X4 = (iw-1)*256 / (ow-1) quotient, X5 = remainder.
// DISP : SRC0 = delta tensor (1 group, ch0), AUXA = DST = disparity, X1 = shift (0..23)
// UPS  : convex 4x upsampling. H, W = low-res size. SRC0 = mask taps 0..7
//        (8 groups: group t = tap t, channel = dy*4+dx), SRC1 = mask tap 8
//        (1 group), AUXA = disparity (int32 Q8), PRM = exp table (256 x int32,
//        32 beats, entry k = round(exp(-k*mask_scale) * 2^16)), DST = full-res
//        disparity, int16 Q4, row-major [4H][OB] beats of 16 px, OB = ceil(BW/2).
//        Per output: d = sat16(round_away(dq8 / 4)) (Q6) over the zero-padded
//        3x3 window, e_t = EXP[max(m) - m_t], out = sat16(round_away(
//        sum e_t*d_t / sum e_t)). Pixels x >= W give 0.

// Parameter blob layout of one CONV command, starting at C_PRM (beats):
//   k=3 : CGI * 5 beats   DW weights (bytes tap*16 + lane)
//   k=7 : 7 beats         DW weights (bytes tap*4 + lane), group 0 only
//   k=1 : none
//   k!=1: CGI * 1 beat    DW multiplier (16 x int16)
//         CGI * 2 beats   DW bias       (16 x int32)
//   COP * CGI * LG_PW_WB beats PW weights, COP = ceil(CO/LG_OL),
//                         word (og, ig) bytes [o*16 + i], o < LG_OL
//   CGO * 1 beat          EPI multiplier (16 x int16)
//   CGO * 2 beats         EPI bias       (16 x int32)

extern "C" void lg_accel_top(const beat_t *prm, const beat_t *act_in,
                             const beat_t *act_a, const beat_t *act_b,
                             beat_t *act_out, int n_cmd, int *status);
