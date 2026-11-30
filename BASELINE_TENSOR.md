# Tensor Core baseline: cuBLASLt INT8

This is the cuBLAS Tensor Core baseline for the next phase (bit-exact Tensor Cores). It was measured
the way GOLDEN was (`RESULTS.md`): 8192 x 8192 x 8192, the same card, no clock lock, the 200 W power
limit unchanged, fan settings unchanged.

Two modes were measured (the owner's choices, 2026-11-30 and 2026-12-01): **cuBLASLt INT8 with an
int32 accumulate** and **cuBLAS FP16 inputs with an FP32 accumulate** (below). BF16 and TF32 were
not run, so this file has no numbers for them.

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

## cuBLAS FP16 inputs, FP32 accumulate

`cublasGemmEx`: A and B `CUDA_R_16F`, C `CUDA_R_32F`, `CUBLAS_COMPUTE_32F`, `CUBLAS_GEMM_DEFAULT`,
default math mode.

| measure | cuBLAS FP16 -> FP32 | GOLDEN FP32 (RESULTS.md) |
|---|---|---|
| **sustained one minute**, A and B all 1, back to back until 60 s of GPU events | **66.6205 TFLOPS** (3976 launches in 65620.3 ms of GPU events summed, mean 16.5041 ms; median 16.5171 ms = 66.5680) | 26.0178 TFLOPS |
| its clock and power | 2895 MHz median (mean 2899, min 2895, max 2910), 183.8 W (sd 1.5), 77 C max; clock event reasons 0x0 and 0x1 only, so **not at the power cap**; plateau 481 samples | 2647 MHz, 182.9 W, at the power cap |
| its energy | 3.033 J a matmul | 7.730 J |
| **Nsight Compute peak**, one launch at the card's own clock, the golden inputs | **64.256 TFLOPS** (17.11152 ms, 2.79 GHz, 47.93 M cycles) | 22.690 TFLOPS |
| largest error vs GOLDEN's FP32 output, all 67108864 words | 0.18022 (word 21079955, row 2573, col 1939: FP16 -14.812813, GOLDEN -14.632591; 2.195e-5 of that word's sum \|a b\|) | 0 |

- The run took 65.6 s, not 60 s. The stop test reads the newest finished GPU event, and the
  launches already queued behind it ran too and are counted.
- The first try of this run looped and was stopped by hand: its stop test waited on an event a
  fixed 16 launches back, and the GPU never got there. Nothing from it is used.
- The kernel was `ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn` (grid 64 x 64 x 5, 128
  threads, 234 registers), one kernel a call.
- The error comes from rounding the golden FP32 inputs to FP16 (round to nearest even) and from
  cuBLAS's own summation. These measurements do not separate the two.
- With A and B all 1, all 67108864 words were 8192 before the timed launches.
- Commands: `scripts/run_stable_fp16_minute.ps1` (`tensorhost --mode fp16 --fill ones --seconds 60`)
  and `scripts/run_ncu_fp16.ps1` (as administrator).
- Raw logs: `results/raw/stable_fp16_minute`, `results/raw/ncu-fp16-20261201-000644`.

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
cublashost are as tagged in `fp32-final-26tflops`. It also has bf16 and tf32 modes, which were not
run, and `--seconds S` (launch until S seconds of GPU events are done).

## Raw logs

- `results/raw/stable_int8_minute`: the one-minute run, tensorhost.txt and smi.csv.
- `results/raw/stable_int8_ones`: the 1430-launch run, tensorhost.txt and smi.csv.
- `results/raw/ncu-int8-20261130-235207`: the ncu report, details, raw csv and the error line.

## The exact 8-remainder product (first version, 2026-12-01)

`tensorhost --mode exact8`: Nuome's construction (Nuome `src/golden_tensor.rs`, S5). The whole way
runs on the card, from FP32 A and B to FP32 C:

1. Our kernel computes each input's 8 int8 remainders mod 256, 255, 253, 251, 247, 241, 239 and 233.
2. 8 cuBLASLt INT8 products follow.
3. Our kernel rebuilds the sum (Garner, u64) and rounds it once (`__ll2float_rn`, then x 2^-46).

Our kernels are compiled with NVRTC.

- **Exact:**
  - 4096 of 4096 checked words are the exact sum rounded once (the CPU's i128 sums), bit for bit.
  - A second product differs in 0 of 67108864 words.
- **Against GOLDEN** (its own fma order, so not expected to be equal): 1250757 of 67108864 words
  equal, largest difference 2.716e-3.
- **One minute back to back**, golden inputs: **11.7934 TFLOPS**.
  - 729 products in 67965.3 ms of GPU events, mean 93.2308 ms; median 93.1461 ms = 11.8042.
  - 2655 MHz median (2385 .. 2820), 171.1 W (sd 7.2), at the power cap (0x4), 76 C max; 15.954 J a
    product.
- **One product split** (GPU events):

  | stage | time |
  |---|---|
  | remainders | 32.88 ms |
  | 8 INT8 products | 36.61 ms |
  | rebuild | 18.63 ms |

  The two own kernels take 58 % of the time. They use 64-bit integer division (`%` on int64 and
  u64), and that was not optimized.
- No Nsight Compute run was made of it.
- Command: `scripts/run_stable_exact8_minute.ps1`. Raw log: `results/raw/stable_exact8_minute`.

## cuBLASLt INT8 on the same data as our kernel (2026-12-01)

`tensorhost --mode int8 --fill res256`: A and B are the golden inputs' remainders mod 256, the
same int8 data as `tools/tcprobe tcgemm`. The bits toggle as in real use; the all-1 run above does
not show that.

- Right: 4096 of 4096 words equal the CPU's int32 sums.
- **One minute back to back: 212.5079 tera-ops.**
  - 12113 launches in 62672.4 ms, mean 5.1740 ms (median 5.2070 = 211.1587).
  - 2385 MHz median, 193.2 W at the power cap, 1.000 J a product.

| one minute, the same remainders | tera-ops | mean ms | MHz | W | J a product |
|---|---|---|---|---|---|
| cuBLASLt INT8 | 212.5079 | 5.1740 | 2385 | 193.2 | 1.000 |
| ours, `exacttc::gemm2` (best of T5) | 205.6133 | 5.3475 | 2490 | 195.1 | 1.043 |

Ours is 96.8 % of cuBLASLt here. The gemm2 run used the mod 256 remainders too
(`tcgemm --v 2 ...`).

As FP32, the exact product needs 8 INT8 products. Products only, at these one-minute means:

- cuBLASLt: 2 x 8192^3 / (8 x 5.1740 ms) = **26.56 TFLOPS**;
- ours: 25.70.

Our whole lossless pipeline (remainders and rebuild included) ran 18.7915 TFLOPS (T6,
docs/TENSOR.md). This setup was not measured with Nsight Compute.

Raw log: `results/raw/stable_int8_res256_minute`.
