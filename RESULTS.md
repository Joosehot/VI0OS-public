# FP32 matmul results: GOLDEN (final)

The FP32 phase is finished. GOLDEN is the final FP32 champion, and the git tag
`fp32-final-26tflops` marks it. Its generator settings are not changed again. The next
phase is bit-exact Tensor Cores.

## The result

8192 x 8192 x 8192 FP32 matrix product (2 x 8192^3 = 1.0995e12 operations a launch), on one
NVIDIA GeForce RTX 4070. The GPU clock was not locked and the 200 W power limit was not changed.

| measure | GOLDEN | how |
|---|---|---|
| **sustained** | **26.0178 TFLOPS** | 1430 launches back to back in 60.4 s (60431.9 ms of GPU events summed, mean 42.2600 ms); A and B all 1.0 |
| sustained clock and power | mean 2647 MHz (median 2640), 182.9 W (sd 1.4), at the power cap through the run (clock event reason 0x4), 77 C max | nvidia-smi power.draw.instant every 100 ms, plateau samples |
| energy | 7.730 J a matmul (sustained, A and B all 1.0) | plateau W x mean launch time |
| Nsight Compute peak | **22.690 TFLOPS** (48.46 ms, 2.31 GHz, 112.24 M cycles, issue 89.29 %) | one launch at the card's own clock, the golden inputs |
| sustained on the golden inputs | 18.912 TFLOPS (300 launches, median 58.1396 ms, 1920 MHz, 189.7 W, 11.031 J a matmul) | the one-minute mean on these inputs was not measured |

How correctness was checked:

- **Golden inputs** (`bench/ffma_loop/SPEC.md` in Nuome: hashed values in -2 .. 2):
  - 64 of 64 checked words are bit for bit the processor's sequential fma sum.
  - 0 differing words in 5 repeated launches.
  - The whole 8192^3 output has the golden answer's SHA-256,
    `654d34ed465e96b313c1038907c9937246eb4dd858ce8681a0e645fbd0622efa` (`results/raw/fix37`).
- **The 26.0 sustained run** (A and B all 1.0):
  - 64 of 64 words are bit for bit the processor's sum of the same inputs.
  - These are not the golden inputs, so the golden SHA-256 does not apply to this run.
  - The owner decided to count it (2026-11-30). For VI0's aim the sustained number at the power
    cap matters more than one launch.
- **Nsight Compute FFMA count:** exactly 8192^3 thread FFMAs.

## cuBLAS, the same tests

cuBLAS 12.4 SGEMM, `CUBLAS_DEFAULT_MATH` (no TF32), with the same inputs and the same checked
words. Its sums run in its own order, so it is checked to within 1e-4 of the exact sum and is
not bit-exact.

| test | GOLDEN | cuBLAS | GOLDEN vs cuBLAS |
|---|---|---|---|
| one minute back to back, A and B all 1.0, 1430 launches | 26.0178 TFLOPS (60.4 s; 2647 MHz, 182.9 W) | 23.9426 TFLOPS (65.7 s; 2644 MHz, 193.7 W) | +8.7 % |
| Nsight Compute, one launch, the golden inputs | 22.690 (2.31 GHz) | 19.2493 (2.14 GHz, kernel cutlass_80_simt_sgemm_256x128_8x4_nn_align1) | +17.9 % |

The two are not the same kind of check:

- cuBLAS on all 1.0: largest error 0 (sums of whole numbers).
- cuBLAS on the golden inputs: largest error 1.180e-7 of sum |a b|.
- GOLDEN: bit for bit on both inputs.

## Timeline

The owner's timeline, with what each step was:

| TFLOPS | what |
|---|---|
| 4 | the first timed launches on VO's own path (docs/GPU.md: "the first launch (4.1 teraflops)", a register FMA loop) |
| 16.49 | the 4-chain FMA loop, bench_stable, sustained (an FMA loop, not a matmul) |
| 22.2438 | CCommander knob 20976, the first matmul above 22 (Nsight Compute, one launch, 2.32 GHz) |
| 22.6004 | CCommander knob 41966064 (+ a by LDS.128, the loop moved in its lines; 2.35 GHz) |
| **22.690 / 26.0178** | **GOLDEN** knob 109206512: Nsight Compute one launch / one-minute sustained (A and B all 1.0) |

Every step in between is recorded in `docs/NSIGHT.md`, `docs/LONGLOOP.md` and
`docs/WORKLOG-2026-11-30.md`.

## What GOLDEN is

GOLDEN is `ccshape::Shape::GOLDEN`, built with `vi0os cubin ccommander --golden`:

- block tile 128 x 256, k tile 16, thread tile 8 x 16, warp 2 x 16, raster 8;
- 256 threads, 254 registers, 98.3 KB of shared memory;
- knob 109206512 = the champion before it (41966064) plus:
  - reuse kept over the shared loads (512);
  - four shared buffers (131072);
  - the loop body written for two tiles a pass over the four buffers (67108864): no buffer
    index rotates, and the tile counter moves once a pass.
- 2168.5 instructions a k tile. Of those, 2048 FFMA, 96 LDS.128 and 6 LDGSTS are the forced
  minimum.

## How the fixes were found

- **Know Your Guess** drove every change:
  - each mechanic was taken from a reference (ptxas 12.4 / nvdisasm output, the PTX ISA, CUTLASS,
    maxas, our own measurements) or marked UNVERIFIED and tested alone first;
  - one change at a time;
  - bit-exactness was checked against the processor before any timing.
- **Nuome's golden answer** (`src/golden_ffma.rs`, logical kind) worked from the golden output and
  `SPEC.md`:
  - it derived that the loop's FFMAs, shared loads and copies are already at their forced
    counts, and that only the address math, counters and syncs can go;
  - writing the body out over all four buffers (146 KB) stalled on instruction fetch;
  - two tiles a pass (76.5 KB) kept the gain, and that became GOLDEN.

Where the energy goes (sustained, pJ a FFMA above idle; `docs/WORKLOG-2026-11-30.md`):

| part | pJ a FFMA | share |
|---|---|---|
| FFMA machinery | 9.78 | 50 % |
| the data's toggling in the FFMAs | 1.73 | 9 % |
| shared loads | 2.82 | 14 % |
| the rest | 6.90 | 35 % |

Of the rest, the data's toggling outside the FFMAs is 4.42 pJ. DRAM costs about 0.276 J a GB.

## Setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 (AD104, sm_89, 46 SMs), VBIOS 95.04.3e.48.bf, power limit 200 W (not changed) |
| driver | NVIDIA 591.86, CUDA driver API 13.1 |
| toolkit | CUDA 12.4 (cuBLAS 12.4, nvdisasm 12.4), Nsight Compute 2024.1.0 |
| OS | Windows 11 |

## Reproduce

Run these from the VI0OS repository at the tag `fp32-final-26tflops`.

```
cargo build --release
cd tools/ncuhost && cargo build --release && cd ../..
cd tools/cublashost && cargo build --release && cd ../..

# correctness and the golden SHA-256 (5 repeats, the whole C saved)
tools/ncuhost/target/release/ncuhost --kernels ccommander --launches 0 --vi0os target/release/vi0os \
    --cubin-args "--golden" --repeat-check 5 --save-c golden_c_8192.f32
# then SHA-256 of golden_c_8192.f32 = 654d34ed...2efa

# the one-minute sustained test (PowerShell; writes logs/stable_ones)
scripts/run_stable_ones.ps1
#   = ncuhost --kernels ccommander --launches 1430 --vi0os target/release/vi0os --cubin-args "--golden" --fill ones

# cuBLAS, the same test (writes logs/stable_cublas_ones)
scripts/run_stable_cublas_ones.ps1
#   = cublashost --fill ones --launches 1430

# Nsight Compute, one launch at the card's own clock (as administrator)
scripts/occupancy.ps1 -Kernel ccommander -Variants "golden=--golden" -Clocks own -NoChampion -Launches 30
```

## Raw logs

`results/raw/` holds:

| folder | what |
|---|---|
| stable_ones, stable_cublas_ones | the two one-minute runs |
| energy1, energy2, energy3 | the energy runs |
| fix37 | GOLDEN's correctness check and its golden SHA-256 |
| ncu-occ-20261130-205239 | GOLDEN's Nsight Compute report |
| ncu-occ-20261130-213245 | GOLDEN with A and B all 1.0 under Nsight Compute: one launch at 1.96 GHz, 19.240 TFLOPS |
| ncu-occ-20261130-194732 | 41966064 rerun |
| ncu-cublas-20261130-161220 | cuBLAS's Nsight Compute report |
