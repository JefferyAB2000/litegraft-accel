// Minimal host-only stand-in for Vitis <hls_stream.h>, used ONLY for g++
// C-simulation outside Vitis (scripts/run_csim_host.sh). Vitis uses its own.
#pragma once
#include <deque>
#include <cstdio>
#include <cstdlib>
namespace hls {
template <typename T> class stream {
  std::deque<T> q;
  const char *nm;
 public:
  stream() : nm("stream") {}
  explicit stream(const char *n) : nm(n) {}
  ~stream() {
    if (!q.empty()) std::fprintf(stderr, "WARNING: stream %s has %zu leftover items\n", nm, q.size());
  }
  void write(const T &v) { q.push_back(v); }
  T read() {
    if (q.empty()) { std::fprintf(stderr, "ERROR: read from empty stream %s\n", nm); std::exit(3); }
    T v = q.front(); q.pop_front(); return v;
  }
  bool empty() const { return q.empty(); }
  size_t size() const { return q.size(); }
};
}  // namespace hls
