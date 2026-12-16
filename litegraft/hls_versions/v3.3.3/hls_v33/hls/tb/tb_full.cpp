// End-to-end C-simulation of a complete LiteGRAFT program produced by
// tools/lg_program.py: runs lg_accel_top and the reference model on the
// same arena and compares every byte (all intermediate tensors and the
// final disparity). Usage: tb_full <generated_dir> [--hls-only|--ref-only]
#include "../src/lg_accel.h"
#include "ref_model.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

static Bytes load(const std::string &p) {
  FILE *f = std::fopen(p.c_str(), "rb");
  if (!f) { std::perror(p.c_str()); std::exit(2); }
  std::fseek(f, 0, SEEK_END);
  long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  Bytes b(n);
  if (std::fread(b.data(), 1, n, f) != (size_t)n) { std::perror("read"); std::exit(2); }
  std::fclose(f);
  return b;
}

int main(int argc, char **argv) {
  if (argc < 2) { std::printf("usage: tb_full <generated_dir>\n"); return 2; }
  std::string d = argv[1];
  Bytes prm = load(d + "/prm.bin"), arena = load(d + "/arena_init.bin");
  int ncmd = 0;
  while (true) {
    int op;
    std::memcpy(&op, &prm[(size_t)ncmd * 128], 4);
    ncmd++;
    if (op == LG_OP_END) break;
  }
  std::printf("program: %d commands (incl. END), prm %zu beats, arena %zu beats\n", ncmd,
              prm.size() / 32, arena.size() / 32);
  auto t0 = std::chrono::steady_clock::now();
  Bytes ref = arena;
  int nref = ref_run(prm, ref, ncmd);
  auto t1 = std::chrono::steady_clock::now();
  std::vector<beat_t> p(prm.size() / 32), a(arena.size() / 32);
  for (size_t i = 0; i < p.size(); i++)
    for (int j = 0; j < 32; j++) p[i].range(j * 8 + 7, j * 8) = prm[i * 32 + j];
  for (size_t i = 0; i < a.size(); i++)
    for (int j = 0; j < 32; j++) a[i].range(j * 8 + 7, j * 8) = arena[i * 32 + j];
  int status = -1;
#ifdef LG_COSIM
  // RTL cosim gives every m_axi port its own memory model, so a write through
  // gout is not seen by gin/ga/gb within the same call. Run the program one
  // command per call (command i in slot 0, END in slot 1; parameter offsets
  // are absolute so the blob is unchanged); the shared arena is copied back
  // after each call. Sizes must fit the LG_COSIM interface depths.
  if (p.size() > 65536 || a.size() > 65536) {
    std::printf("cosim: program too large for LG_COSIM depths (use 32x96)\n");
    return 2;
  }
  p.resize(65536, beat_t(0));
  a.resize(65536, beat_t(0));
  {
    std::vector<beat_t> pc = p;
    int tot = 0;
    for (int ci = 0; ci + 1 < ncmd; ci++) {
      for (int j = 0; j < 4; j++) { pc[j] = p[ci * 4 + j]; pc[4 + j] = beat_t(0); }
      int st = -1;
      lg_accel_top(pc.data(), a.data(), a.data(), a.data(), a.data(), 2, &st);
      tot += st;
    }
    status = tot;
  }
#else
  lg_accel_top(p.data(), a.data(), a.data(), a.data(), a.data(), ncmd, &status);
#endif
  auto t2 = std::chrono::steady_clock::now();
  std::printf("ref: %d cmds in %.1fs, hls: status=%d in %.1fs\n", nref,
              std::chrono::duration<double>(t1 - t0).count(), status,
              std::chrono::duration<double>(t2 - t1).count());
  size_t bad = 0, first = 0;
  for (size_t i = 0; i < arena.size() / 32; i++)
    for (int j = 0; j < 32; j++)
      if ((uint8_t)a[i].range(j * 8 + 7, j * 8) != ref[i * 32 + j]) {
        if (!bad) first = i * 32 + j;
        bad++;
      }
  {
    FILE *f = std::fopen((d + "/arena_out.bin").c_str(), "wb");
    if (f) { std::fwrite(ref.data(), 1, ref.size(), f); std::fclose(f); }
  }
  // checksum of whole arena (reference)
  uint64_t cs = 1469598103934665603ULL;
  for (uint8_t v : ref) cs = (cs ^ v) * 1099511628211ULL;
  if (bad) {
    std::printf("FAIL: %zu mismatching bytes, first at byte %zu (beat %zu)\n", bad, first, first / 32);
    return 1;
  }
  std::printf("PASS: HLS top == reference on all %zu arena bytes, FNV64 %016llx\n", ref.size(),
              (unsigned long long)cs);
  return 0;
}
