# VI0OS

**VI0OS** ("Sixty OS") is an operating system built only for running AI models. The kernel, memory
manager, scheduler, inference engine and GPU kernels are its own, in Rust. Its matrix kernels are
hand-built SASS: VI0OS writes every GPU instruction word itself with its own encoders and packs
the cubin itself. It runs hosted on Windows, or boots from UEFI with its own drivers (see
[ARCHITECTURE.md](ARCHITECTURE.md) and [QUICKSTART.md](QUICKSTART.md)).

This page shows the matrix-product results. Every number below was measured on one machine, and
the command that produced it is given.

## Headline results

**Hardware and software:**
- NVIDIA GeForce RTX 4070 (12 GB, SM89) on Windows 11.
- NVIDIA driver 591.86 (CUDA driver API 13.1), CUDA Toolkit 12.4. cuBLAS 12.4 is used for the
  comparisons.

**Conditions:**
- No clock lock, no power-limit change (stock 200 W), and no overclock or undervolt.
- Every run is on NVIDIA's own driver.
- The kernels run at the clock the card picks. In sustained runs that means the power cap; the
  clocks are listed with the results.

**Correctness:** every result is checked against the CPU before it is timed.

### FP32: GOLDEN against cuBLAS SGEMM, 8192 x 8192 x 8192

| measure | GOLDEN | cuBLAS SGEMM | GOLDEN vs cuBLAS |
|---|---:|---:|---:|
| **one minute back to back, A and B all 1.0** | **26.0178 TFLOPS** (1430 launches, 60.4 s; 2647 MHz, 182.9 W) | 23.9426 TFLOPS (65.7 s; 2644 MHz, 193.7 W) | **+8.7 %** |
| **Nsight Compute, one launch, golden inputs** | **22.690 TFLOPS** (48.46 ms, 2.31 GHz) | 19.2493 TFLOPS (2.14 GHz) | **+17.9 %** |
| one minute back to back, golden inputs | 18.1066 TFLOPS (1501 launches; 1830 MHz, 189.5 W) | 17.1928 TFLOPS (1452 launches; 1935 MHz, 191.5 W) | +5.3 % |

- **Same inputs, same checks, same timing for both.**
  - *Golden inputs:* hashed values in -2 .. 2. *All 1.0:* every element of A and B is 1.0.
  - With inputs that toggle fewer bits the card draws less power and holds a higher clock under
    the 200 W cap. That is why the all-1.0 run is faster. In both runs every product is computed.
- **GOLDEN is bit-exact.** Every checked word equals the CPU's sequential FMA chain
  (k = 0 .. K-1), bit for bit. On the golden inputs the whole 8192^2 output has SHA-256
  `654d34ed465e96b313c1038907c9937246eb4dd858ce8681a0e645fbd0622efa`. That hash was measured
  again for this release.
- **cuBLAS sums in its own order.** It is checked to within 1e-4 of the exact sum: largest error
  1.18e-7 of sum |a b| on the golden inputs, 0 on all 1.0.
- **Other sizes, one minute back to back, golden inputs:**

  | size | GOLDEN | cuBLAS SGEMM |
  |---|---:|---:|
  | 4096^3 | 18.5856 TFLOPS (1995 MHz) | 18.5723 TFLOPS (2160 MHz) |
  | 16384^3 | 17.0499 TFLOPS (1710 MHz) | 16.8923 TFLOPS (1845 MHz) |

  At 4096 the two are equal within run-to-run noise.

### INT2/4: the exact INT2 matrix product on INT4 Tensor Cores, 8192 x 8192 x 8192

The units are **INT4 tensor tera-ops** (2 N^3 integer operations a product). They are integer
operations, not TFLOPS, and are not to be compared with INT8 numbers as if they were the same
operation.

- The inputs are INT2 values (-2 .. 1), stored two to a byte.
- One INT4 product (`IMMA.16864.S4.S4`) gives the exact int32 sums. -2 .. 1 is inside INT4's
  range, and the sums fit int32.

| kernel | 4096^3 | **8192^3** | 16384^3 |
|---|---:|---:|---:|
| **INT2/4 (VI0OS, own SASS)** | 366.4655 (2565 MHz) | **422.3337** (2490 MHz, 195.7 W) | 438.8158 (2430 MHz) |
| CUTLASS v3.5.1 INT4 GEMM, the same data | 366.8005 (2565 MHz) | 375.7034 (2235 MHz) | not measured |
| cuBLASLt INT8 on the same INT2 values (cuBLAS has no INT4 GEMM) | 199.8202 | 220.3136 | not measured |

- **All are one minute back to back** (GPU events: all launches' operations over their summed
  time).
  - The INT2/4 8192 figure comes from the master's own minute run (23559 launches, 0.510 J a
    product). The release run of the same kernel gave 419.9148.
  - At 16384 the run lasted 70 s, because launches queued up.
- **Checks:** 4096 words against the CPU's int32 sums, and a second launch equal word for word.
- **Bit-exact across implementations:** INT2/4, CUTLASS and cuBLASLt give the same whole output.

  | size | SHA-256 of C (int32, row-major) |
  |---|---|
  | 4096 | `eabbcedc2d0fee535e59d38357e20a2b49d7c14261492b989388c268ca325361` |
  | 8192 | `57bfcbce0a9c51be8ed9f3ff0d846d303295589b1c7d992c26ac7ddc7ea4fb74` |
  | 16384 | `c4465a34691f852cc50c19e4558c22e1995f964d0a98161b6575817775ff9a5a` (INT2/4 only; the others were not run at this size) |

- **The configuration.** CUTLASS uses a 128 x 256 x 128 block and 64 x 64 x 128 warps, from
  CUTLASS's own unit test with the depth halved to fit 99 KB of shared memory. It uses 4 stages,
  the faster of 3 and 4 in a 20-launch check.
- **cuBLASLt INT8 runs at a different hardware rate.** It is listed because it is the closest
  cuBLAS route to the same exact result.

### Also in this repository

- **Lossless FP32 matrix product from INT8 Tensor Cores.** It uses 8 INT8 products of remainders
  (CRT), and the result is correctly rounded. It runs at 23.9359 TFLOPS (191.49 INT8 tera-ops),
  one minute at 8192^3. See [docs/TENSOR.md](docs/TENSOR.md).
- **LLM decoding** on the same engine: [BENCHMARKS.md](BENCHMARKS.md).

## How the numbers were measured

| measure | how |
|---|---|
| **Sustained** | One call, then launches back to back on the default stream, each between two GPU events, for at least 60 s of GPU time. The mean counts every launch: total operations over the summed event time. nvidia-smi samples power and SM clock every 100 ms; the listed clock and power are the medians of the loaded samples. |
| **Nsight Compute** | One launch at the card's own clock (`--clock-control none`). TFLOPS = 2 N^3 / `gpu__time_duration`. |
| **Correctness before timing** | GOLDEN: 64 words bit for bit against the CPU's FMA chain. cuBLAS: 64 words within 1e-4. Integer kernels: 4096 words exact, then a second launch compared over the whole C. |

## Reproduce

Requirements:
- an RTX 40-series card (SM89; the hand-built kernels are SM89 only);
- the NVIDIA driver, CUDA Toolkit 12.4 (ptxas, nvdisasm, nvcc and cuBLAS for the comparison
  tools) and Rust;
- for the CUTLASS comparison, CUTLASS v3.5.1 checked out outside the repository and MSVC.

```
cargo build --release
cd tools\ncuhost && cargo build --release && cd ..\..
cd tools\cublashost && cargo build --release && cd ..\..
cd tools\tcprobe && cargo build --release && cd ..\..
cd tools\tensorhost && cargo build --release && cd ..\..
# optional: tools\cutlasshost\cutlass_int4.cu with nvcc -arch=sm_89 -I <cutlass>\include

powershell -ExecutionPolicy Bypass -File scripts\release_bench.ps1   # all of the above, three sizes
powershell -ExecutionPolicy Bypass -File scripts\run_stable_ones.ps1 # GOLDEN, A and B all 1.0
powershell -ExecutionPolicy Bypass -File scripts\run_stable_int24_master_minute.ps1
powershell -ExecutionPolicy Bypass -File scripts\release_ncu.ps1     # Nsight Compute (prepared)
```

The single commands:
- GOLDEN: `ncuhost --kernels ccommander --cubin-args --golden --n 8192 --seconds 60`.
- INT2/4: `tcgemm --v 2 --swizzle --stages 4 --spread --prefetch --midbar --raster 16 --serpentine --imma-delay 8 --s4 --int2 --stg64 --seconds 60`.
- Every tool takes `--n`.

The raw logs of this release (program output, nvidia-smi samples, SHA-256s) are in
`results/raw/release/` and `results/raw/stable_*`.

## Limitations

- **One card.** Everything here was measured on one RTX 4070. The hand-built kernels target SM89
  only, and the instruction encodings were checked on SM89 only.
- **Sustained numbers depend on the card's power cap, temperature and inputs.** Run to run they
  move by a few percent. The all-1.0 FP32 figure is higher than the golden-input one for that
  reason; both are given above.
- **Not measured yet:**
  - Nsight Compute numbers for INT2/4, CUTLASS and cuBLASLt.
  - CUTLASS and cuBLASLt at 16384.
  - GOLDEN's Nsight Compute at 4096 and 16384.
- **The 16384 "one minute" runs lasted longer** (70 s to 326 s), because launches queue ahead of
  the GPU. Every launch is counted, so the mean is still the mean over all of them.
- **INT2/4 is an exact INT2 product** (inputs -2 .. 1). It is not an FP32 or an INT4-range
  product; full INT4 inputs (-8 .. 7) run at 370 tera-ops (one minute, the kernel before the
  STG.E.64 fix).
- **CUTLASS was run at one configuration.** It may be faster with another; the cuBLASLt figure
  is cuBLASLt's own heuristic choice.

## How it was built: Know Your Guess and Nuome

- **Know Your Guess** is the rule set every change here followed. New ideas are free, but every
  mechanic must come from a real reference or be marked UNVERIFIED and tested alone first. That
  covers an instruction's bits, an API's behaviour and a scheduling trick.
  - Every SASS encoding comes from a named source. Most come from Mesa's NAK encoder; the
    Tensor Core and store forms come from ptxas output on our own PTX probes (`docs/ref/`),
    written back bit for bit by a test.
  - Every speed change was one change and one measurement, checked against the CPU before it was
    timed.
  - The skill is public: https://github.com/Joosehot/claude-skill-know-your-guess (MIT).
- **Nuome** is the author's separate mathematics engine. It answers questions in a logical
  (derived, every step checkable), theoretical (named results) or abstract kind. It was used to
  decide what to build:
  - the lower bounds for an exact FP32 product from INT8 products (at least 4 by counting, 7 for
    linear rebuilds, 8 for remainders);
  - that plain INT2 remainders cannot work;
  - that one INT4 product already is the exact INT2 product (checked on 4096 words at K = 8192);
  - that 2 or 3 binary products cannot give it (an exact search).

## Credits

VI0OS contains code adapted from MIT-licensed works and uses techniques from others. The full list,
with copyright notices and licence texts, is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md):

- Mesa's NAK compiler and NVK driver (Collabora, Red Hat; MIT): instruction encodings and the
  scheduling algorithm.
- ggml / llama.cpp (MIT): the K-quant scale decode.
- Linux nouveau, NVIDIA open-gpu-kernel-modules and open-gpu-doc (MIT): hardware facts and
  layouts.
- maxas by Scott Gray (MIT) and CUTLASS (BSD-3-Clause): techniques only.
- Ozaki, Uchino and Imamura (Ozaki scheme II), and other papers: ideas.

cuBLAS, cuBLASLt and CUTLASS are measured against. They are not part of VI0OS.

## Licence

GNU AGPL-3.0 ([LICENSE](LICENSE)). A commercial licence is available separately.
