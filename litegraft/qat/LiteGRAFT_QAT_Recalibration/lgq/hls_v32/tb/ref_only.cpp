// Runs only the C++ reference model (fast; full 224x784 in seconds) and
// writes arena_out.bin. Usage: ref_only <generated_dir>
#include "../src/lg_accel.h"
#include "ref_model.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
static Bytes load(const std::string &p) {
  FILE *f = std::fopen(p.c_str(), "rb");
  if (!f) { std::perror(p.c_str()); std::exit(2); }
  std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
  Bytes b(n);
  if (std::fread(b.data(), 1, n, f) != (size_t)n) { std::perror("read"); std::exit(2); }
  std::fclose(f); return b;
}
int main(int argc, char **argv) {
  if (argc < 2) return 2;
  std::string d = argv[1];
  Bytes prm = load(d + "/prm.bin"), arena = load(d + "/arena_init.bin");
  int ncmd = 0;
  while (true) { int op; std::memcpy(&op, &prm[(size_t)ncmd * 128], 4); ncmd++; if (op == LG_OP_END) break; }
  int n = ref_run(prm, arena, ncmd);
  FILE *f = std::fopen((d + "/arena_out.bin").c_str(), "wb");
  std::fwrite(arena.data(), 1, arena.size(), f); std::fclose(f);
  std::printf("PASS: reference ran %d commands\n", n);
  return 0;
}
