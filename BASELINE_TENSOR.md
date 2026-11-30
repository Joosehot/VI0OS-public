# Tensor Core baseline: cuBLASLt INT8

This is the cuBLAS Tensor Core baseline for the next phase (bit-exact Tensor Cores). It was measured
the way GOLDEN was (`RESULTS.md`): 8192 x 8192 x 8192, the same card, no clock lock, the 200 W power
limit unchanged, fan settings unchanged.

Only one mode was measured: **cuBLASLt INT8 with an int32 accumulate** (owner's choice,
2026-11-30). FP16, BF16 and TF32 were not run, so this file has no numbers for them.

## The result

2 x 8192^3 = 1.0995e12 operations a launch.

| measure | cuBLASLt INT8 | GOLDEN FP32 (RESULTS.md) |
|---|---|---|
| **sustained one minute**, A and B all 1, 13740 launches back to back | **250.6825 TOPS** (60264.6 ms of GPU events summed, mean 4.3861 ms; median 4.3899 ms = 250.4646) | 26.0178 TFLOPS (1430 launches, 60431.9 ms) |
| its clock and power | 2850 MHz median (mean 2854, min 2850, max 2865), 189.1 W (sd 1.0), reason 0x4 (power cap), 76 C max; plateau 440 samples | 2647 MHz, 182.9 W |
| its energy | 0.829 J a matmul | 7.730 J |
| sustained, 1430 launches (6.2 s) | **251.8451 TOPS** (6243.1 ms of GPU events summed, mean 4.3658 ms; median 4.3510 ms = 252.7046) | 26.0178 TFLOPS (60431.9 ms) |
| sustained clock and power | 2880 MHz through the plateau (mean, median, min and max all 2880), 187.0 W (sd 0.9), clock event reason 0x4 (power cap), 67 C max | 2647 MHz, 182.9 W |
| energy | 0.817 J a matmul (plateau W x mean launch time) | 7.730 J |
| **Nsight Compute peak**, one launch at the card's own clock, the golden inputs | **237.53 TOPS** (4.628896 ms, 2.67 GHz, 12.45 M cycles) | 22.690 TFLOPS (48.46 ms, 2.31 GHz) |
| largest error vs GOLDEN's FP32 output, all 67108864 words | 4.0038 (word 40462221, row 4939, col 1933: INT8 -19.024614, GOLDEN -15.020796; 4.865e-4 of that word's sum \|a b\|; largest \|GOLDEN\| 707.862) | 0 (GOLDEN is the reference) |

What the numbers do not show:

- The 1430-launch run took only 6.2 s. The one-minute run (13740 launches, 60.3 s) is the one
  comparable with GOLDEN's one minute.
- The 1430-launch run's power plateau stands on 45 samples (`power.draw.instant` every 100 ms; 55 samples above
  100 W, first and last 10 % left out).

## What ran

- The kernel: `cutlass_80_tensorop_i16832gemm_s8_256x128_64x3_tn_align16`.
  - It was cuBLASLt's first heuristic choice: workspace 0 bytes, 44.5 waves.
  - It is one kernel a call, with 222 registers and a grid of 512 x 4 blocks of 256 threads.
  - ncu profiled only that kernel.
- The call is `cublasLtMatmul` with A and B `CUDA_R_8I`, C and D `CUDA_R_32I`,
  `CUBLAS_COMPUTE_32I` and scale type `CUDA_R_32I`.
- A is transposed (TN, column-major), the int8 layout cuBLASLt documents.
  - A is the row-major A as it is.
  - B is written transposed.
  - D[i + j M] = C[i][j].
- The enum values and signatures come from the CUDA 12.4 headers.

## How the error was measured

- INT8 cannot take the golden FP32 inputs (values in -2 .. 2) as they are. Each one was quantized
  to q = round(63.5 v) (range -127 .. 127). The int32 result was divided by 63.5^2.
- That dequantized result was compared, word for word, with GOLDEN's FP32 output.
  - The output is `bench/ffma_loop/golden_c_8192.f32` in Nuome.
  - Its SHA-256 is `654d34ed...2efa`; it was checked before the run.
- The int32 sums themselves are exact. The whole difference comes from rounding the inputs to 8
  bits: the scale 63.5 is my choice, and another scale gives another error.
- With A and B all 1, all 67108864 words of the first launch were 8192 before the timed launches.

## Setup

The same as `RESULTS.md`:

- GPU: RTX 4070 (AD104, 46 SMs), VBIOS 95.04.3e.48.bf, power limit 200 W.
- Driver 591.86.
- CUDA 12.4 (cuBLAS / cuBLASLt 12.4).
- Nsight Compute 2024.1.0.

## Reproduce

```
cd tools/tensorhost && cargo build --release && cd ../..
scripts/run_stable_int8_minute.ps1   # the one-minute run (13740 launches), writes logs/stable_int8_minute
scripts/run_stable_int8_ones.ps1     # the 1430-launch run, writes logs/stable_int8_ones
scripts/run_ncu_int8.ps1             # as administrator: ncu --set full --clock-control none
                                     #   --profile-from-start off, the golden inputs and the error
```

`tools/tensorhost` is a new measurement host. No existing code was changed: GOLDEN, ncuhost and
cublashost are as tagged in `fp32-final-26tflops`. It also has fp16, bf16 and tf32 modes, which
were not run.

## Raw logs

- `results/raw/stable_int8_minute`: the one-minute run, tensorhost.txt and smi.csv.
- `results/raw/stable_int8_ones`: the 1430-launch run, tensorhost.txt and smi.csv.
- `results/raw/ncu-int8-20261130-235207`: the ncu report, details, raw csv and the error line.
