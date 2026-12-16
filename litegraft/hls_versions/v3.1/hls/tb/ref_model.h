// Plain C++ reference model of the lg_accel command semantics.
// Deliberately written as straightforward loops over (channel, y, x) on
// unpacked tensors -- independent of the HLS engine's streaming structure --
// so that the testbench checks the engine against the specification.
#pragma once
#include <stdint.h>
#include <vector>

typedef std::vector<uint8_t> Bytes;  // 32 bytes per beat

// Execute command list (4 beats per command) from prm on arena (in place).
// Returns number of commands executed.
int ref_run(const Bytes &prm, Bytes &arena, int n_cmd);
