// Full-size UPS check against the Python golden model (lgq_ups/ups_int.py).
// Reads <dir>/d_q8.bin (int32 [H][W]), mask.bin (int8 [144][H][W]),
// exp.bin (int32 [256]); runs lg_accel_top (HLS) and ref_run on one UPS
// command and writes <dir>/hls_out.bin and ref_out.bin (int16 [4H][4W]).
#include "../src/lg_accel.h"
#include "ref_model.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static std::vector<char> rd(const std::string &f) {
  FILE *fp = std::fopen(f.c_str(), "rb");
  if (!fp) { std::perror(f.c_str()); std::exit(2); }
  std::fseek(fp, 0, SEEK_END); long n = std::ftell(fp); std::fseek(fp, 0, SEEK_SET);
  std::vector<char> v(n); if (std::fread(v.data(), 1, n, fp) != (size_t)n) std::exit(2); std::fclose(fp);
  return v;
}
int main(int argc, char **argv) {
  if (argc < 4) { std::printf("usage: tb_ups_golden dir H W\n"); return 2; }
  std::string d = argv[1];
  const int H = std::atoi(argv[2]), W = std::atoi(argv[3]);
  const int BW = (W + 1) / 2, DB = (W + 7) / 8, OB = (BW + 1) / 2;
  auto dq = rd(d + "/d_q8.bin"), mk = rd(d + "/mask.bin"), ex = rd(d + "/exp.bin");
  const int ma = 0, mb = ma + H * BW * 8, dp = mb + H * BW, dst = dp + H * DB, end = dst + 4 * H * OB;
  Bytes ar((size_t)end * 32, 0), prm(36 * 32, 0);
  for (int c = 0; c < 144; c++)
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        const int t = c / 16, s = c % 16;
        const size_t beat = t < 8 ? ma + ((size_t)y * BW + x / 2) * 8 + t : mb + (size_t)y * BW + x / 2;
        ar[beat * 32 + (x & 1) * 16 + s] = (uint8_t)mk[((size_t)c * H + y) * W + x];
      }
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      std::memcpy(&ar[((size_t)dp + y * DB + x / 8) * 32 + (x % 8) * 4], &dq[((size_t)y * W + x) * 4], 4);
  std::memcpy(&prm[4 * 32], ex.data(), 1024);
  int cmd[LG_CMD_WORDS] = {0};
  cmd[C_OP] = LG_OP_UPS; cmd[C_H] = H; cmd[C_W] = W; cmd[C_PRM] = 4;
  cmd[C_SRC0] = ma; cmd[C_SRC0 + 1] = mb; cmd[C_AUXA] = dp; cmd[C_DST] = dst;
  std::memcpy(&prm[0], cmd, 128);
  Bytes ref = ar;
  ref_run(prm, ref, 2);
  std::vector<beat_t> pb(prm.size() / 32), ab(ar.size() / 32);
  for (size_t i = 0; i < pb.size(); i++) for (int j = 0; j < 32; j++) pb[i].range(j * 8 + 7, j * 8) = prm[i * 32 + j];
  for (size_t i = 0; i < ab.size(); i++) for (int j = 0; j < 32; j++) ab[i].range(j * 8 + 7, j * 8) = ar[i * 32 + j];
  int st = -1;
  lg_accel_top(pb.data(), ab.data(), ab.data(), ab.data(), ab.data(), 2, &st);
  std::vector<int16_t> oh((size_t)16 * H * W), orf((size_t)16 * H * W);
  for (int r = 0; r < 4 * H; r++)
    for (int c = 0; c < 4 * W; c++) {
      const size_t beat = dst + (size_t)r * OB + c / 16;
      const int lo = (c % 16) * 16;
      oh[(size_t)r * 4 * W + c] = (int16_t)(uint16_t)ab[beat].range(lo + 15, lo);
      int16_t v; std::memcpy(&v, &ref[beat * 32 + (c % 16) * 2], 2);
      orf[(size_t)r * 4 * W + c] = v;
    }
  FILE *f1 = std::fopen((d + "/hls_out.bin").c_str(), "wb"); std::fwrite(oh.data(), 2, oh.size(), f1); std::fclose(f1);
  FILE *f2 = std::fopen((d + "/ref_out.bin").c_str(), "wb"); std::fwrite(orf.data(), 2, orf.size(), f2); std::fclose(f2);
  std::printf("status %d\n", st);
  return 0;
}
