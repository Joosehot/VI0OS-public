# VI0OS

**VI0OS ("Sixty OS") is an operating system for running AI models, written from scratch in Rust.**
Its headline matrix kernels (GOLDEN and INT2/4 below) are hand-built: VI0OS writes every GPU
instruction word (SASS) itself and packs the binary itself. They use no CUDA C, no cuBLAS and no
other vendor library.

It runs hosted on Windows, or boots from UEFI with its own drivers. See
[ARCHITECTURE.md](ARCHITECTURE.md) for the design and [QUICKSTART.md](QUICKSTART.md) to chat with a
model.

## Results at a glance

One NVIDIA GeForce RTX 4070, 8192 x 8192 x 8192 matrix products. The clocks are not locked and
the power limit is the stock 200 W.

| what | VI0OS | NVIDIA's best | result |
|---|---:|---:|---|
| **FP32**, one minute sustained | **26.02 TFLOPS** | cuBLAS 23.94 TFLOPS | **+8.7 %**, bit-exact |
| **FP32**, Nsight Compute, one launch | **22.69 TFLOPS** | cuBLAS 19.25 TFLOPS | **+17.9 %** |
| **INT2 exact product** (INT4 Tensor Cores), one minute | **422.33 tera-ops** | CUTLASS INT4 375.70 tera-ops | **+11.8 %** in the same session (419.91 vs 375.70), the same output bit for bit |

Every result is checked against the CPU before it is timed. The raw logs are in `results/`.

## What the numbers mean

### FP32: GOLDEN

GOLDEN is VI0OS's FP32 matrix kernel.

**It is bit-exact.** Every output word equals the CPU's straightforward sum
`acc = fma(a[k], b[k], acc)` for k = 0, 1, 2, ..., bit for bit. The whole 8192^2 result has
SHA-256 `654d34ed465e96b313c1038907c9937246eb4dd858ce8681a0e645fbd0622efa`. cuBLAS adds in its
own order and is only close (within 1.2e-7 of the size of the sum).

| test | GOLDEN | cuBLAS SGEMM | difference |
|---|---:|---:|---:|
| one minute back to back, A and B all 1.0 | 26.0178 TFLOPS (2647 MHz, 183 W) | 23.9426 TFLOPS (2644 MHz, 194 W) | +8.7 % |
| Nsight Compute, one launch, real data | 22.690 TFLOPS (2.31 GHz) | 19.2493 TFLOPS (2.14 GHz) | +17.9 % |
| one minute back to back, real data | 18.1066 TFLOPS (1830 MHz) | 17.1928 TFLOPS (1935 MHz) | +5.3 % |
| one minute, real data, 4096^3 | 18.5856 TFLOPS | 18.5723 TFLOPS | equal (within noise) |
| one minute, real data, 16384^3 | 17.0499 TFLOPS | 16.8923 TFLOPS | +0.9 % |

- **"Real data"** means hashed random values in -2 .. 2. **"All 1.0"** means every input element
  is 1.0.
- **Why the all-1.0 run is faster.** Inputs that flip fewer bits draw less power, so the card
  holds a higher clock under its 200 W cap. All the work is still done, and the result is checked
  bit for bit.
- **The comparison is fair.** Both kernels get the same inputs, the same checks and the same
  timing in every row.

### INT2/4: exact INT2 matrix product

**What it computes.** The inputs are INT2 values (-2, -1, 0, 1), stored two to a byte. VI0OS
multiplies them with INT4 Tensor Core instructions. -2 .. 1 is inside INT4's range, and the sums
fit 32-bit integers, so **one INT4 product is the exact INT2 product**. Nothing is approximated.

**The units.** The numbers are *integer* operations per second (tera-ops, 2 N^3 a product), not
TFLOPS. They are INT4 tensor operations and should not be compared with INT8 numbers as the same
thing.

| size | VI0OS INT2/4 | CUTLASS v3.5.1 INT4 | cuBLASLt INT8 * |
|---|---:|---:|---:|
| 4096^3 | 366.47 | 366.80 | 199.82 |
| **8192^3** | **422.33** (2490 MHz, 196 W) | 375.70 | 220.31 |
| 16384^3 | 438.82 | not measured | not measured |

\* cuBLAS has no INT4 matrix product. INT8 is the closest cuBLAS route to the same exact result,
and it runs at a different hardware rate.

**The same output.** VI0OS, CUTLASS and cuBLASLt give the same whole result, bit for bit:

| size | SHA-256 of the int32 result |
|---|---|
| 4096 | `eabbcedc...ca325361` |
| 8192 | `57bfcbce...c7ea4fb74` |
| 16384 | `c4465a34...775ff9a5a` (VI0OS only) |

The full hashes are in [results/raw/release](results/raw/release).

### Also here

- **Lossless FP32 from INT8 Tensor Cores.** This product is correctly rounded, unlike Golden's FMA
  order. It runs at 23.94 TFLOPS at 8192^3, built from 8 INT8 products of remainders (CRT). See
  [docs/TENSOR.md](docs/TENSOR.md).
- **LLM decoding** on the same engine: [BENCHMARKS.md](BENCHMARKS.md).

## Test setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070, 12 GB (SM89) |
| System | Windows 11, NVIDIA driver 591.86, CUDA Toolkit 12.4, cuBLAS 12.4 |
| Clocks | the card's own: no lock, no overclock, no undervolt, stock 200 W power limit |
| Sustained | launches back to back for at least 60 s; the mean over all of them, from GPU timestamps; clock and power from nvidia-smi every 100 ms (medians) |
| Nsight Compute | one launch at the card's own clock (`--clock-control none`) |
| Checks | FP32: 64 words bit for bit against the CPU. Integer kernels: 4096 words exact, and a second launch identical over the whole result |

## Reproduce

You need an RTX 40-series GPU (the hand-built kernels are SM89 only), the NVIDIA driver, the CUDA
Toolkit 12.4 and Rust. The CUTLASS comparison also needs CUTLASS v3.5.1 and MSVC.

```
cargo build --release
cd tools\ncuhost && cargo build --release && cd ..\..
cd tools\cublashost && cargo build --release && cd ..\..
cd tools\tcprobe && cargo build --release && cd ..\..
cd tools\tensorhost && cargo build --release && cd ..\..

powershell -ExecutionPolicy Bypass -File scripts\release_bench.ps1   # every kernel above, three sizes
```

The two headline kernels on their own:

```
tools\ncuhost\target\release\ncuhost.exe --kernels ccommander --cubin-args --golden --n 8192 --seconds 60
tools\tcprobe\target\release\tcgemm.exe --v 2 --swizzle --stages 4 --spread --prefetch --midbar --raster 16 --serpentine --imma-delay 8 --s4 --int2 --stg64 --seconds 60
```

Add `--fill ones` to the first for the all-1.0 run.

## Limitations

- **One card.** All of this was measured on one RTX 4070. The hand-built kernels are for SM89
  (RTX 40 series) only.
- **Sustained numbers move by a few percent** with temperature, power cap and inputs.
- **Not measured yet:**
  - Nsight Compute for the INT2/4, CUTLASS and cuBLASLt kernels;
  - CUTLASS and cuBLASLt at 16384;
  - GOLDEN's Nsight Compute at 4096 and 16384.
- **CUTLASS was run in one configuration.** It is taken from CUTLASS's own unit test, with the k
  depth halved to fit the card's 99 KB of shared memory. Another configuration may be faster.
- **INT2/4 is an exact INT2 product.** It is not an FP32 product. With full INT4 inputs (-8 .. 7),
  the previous version of the kernel ran 370 tera-ops.
- **Some older experiment scripts** in `scripts/` carry a `<home>` placeholder where a local path
  was. The scripts named above use relative paths.

## How it was built

- **Know Your Guess.** Ideas are free; mechanics are not guessed. Every instruction encoding,
  API behaviour and optimisation trick comes from a named reference, or is marked UNVERIFIED and
  tested alone first. Encodings come from Mesa's NAK compiler or from `ptxas` output on our own
  PTX probes (`docs/ref/`), and a test checks each one bit for bit. Every speed change was one
  change, measured, and checked against the CPU first.
  The rules are public: https://github.com/Joosehot/claude-skill-know-your-guess (MIT).
- **Nuome**, the author's mathematics engine, decided what to build. It derived and checked:
  - that an exact FP32 product needs at least 4 INT8 products by counting, 7 with a linear
    rebuild and 8 with remainders;
  - that one INT4 product already is the exact INT2 product;
  - that 2 or 3 binary products cannot give it (an exhaustive search).

## Credits

VI0OS adapts code from MIT-licensed works and learned techniques from others. Full notices and
licence texts are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- **Mesa NAK / NVK** (Collabora, Red Hat; MIT): instruction encodings and the scheduling algorithm.
- **ggml / llama.cpp** (MIT): the K-quant scale decode.
- **Linux nouveau, NVIDIA open-gpu-kernel-modules and open-gpu-doc** (MIT): hardware facts.
- **maxas** by Scott Gray (MIT) and **CUTLASS** (BSD-3-Clause): techniques only.
- **Ozaki scheme II** (Ozaki, Uchino, Imamura) and the other papers named in the notices: ideas.

cuBLAS, cuBLASLt and CUTLASS are what VI0OS is measured against. They are not part of VI0OS.

## Licence

GNU AGPL-3.0 (see [LICENSE](LICENSE)). A commercial licence is available separately.
