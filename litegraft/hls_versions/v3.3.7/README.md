# LiteGRAFT v3.3 UPS: integer convex 4x upsampler

Step 1 (this folder now): golden integer model + EPE check.

- `lgq_ups/ups_int.py`: the exact arithmetic the HLS UPS opcode will implement
  (Q8 disparity -> Q6 int16, 17-bit exp LUT, exact rounded divide, Q4 int16 output).
  `python lgq_ups/ups_int.py` runs a self-test against the float formula (max 0.07 px).
- `evaluate_epe_ups.py`: final-iteration EPE for FP32, integer net + float host
  upsample, and integer net + integer UPS (exp bits 16 and 20).

Run next to LiteGRAFT_QAT_Recalibration with the same checkpoint/ranges/cfg/samples
as lgq/evaluate_epe.py (see the docstring).
