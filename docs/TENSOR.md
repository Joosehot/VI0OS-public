# Bit-exact Tensor Cores: the INT8 method (started 2026-12-01)

The next phase after FP32 (`RESULTS.md`, tag `fp32-final-26tflops`).

## The goal

The FP32 product C = A B for 8192 x 8192 x 8192 on the RTX 4070's Tensor Cores, **lossless**:
every word is the exact sum of a_k b_k rounded once to nearest even. Exact means bit for bit
against the CPU's exact integer sums.

GOLDEN's own fma order is not the target. Nuome proved that INT8 products cannot reach it, because
the chain's 8192 roundings stay on the CUDA cores (Nuome `src/golden_tensor.rs`, S9 - S11).

## The owner's decisions (2026-12-01)

- The project lives inside VI0OS.
- **All kernels are our own**: the INT8 matrix product (IMMA, generated SASS like the CCommander),
  the remainders and the rebuild. cuBLAS and cuBLASLt are only measured against.
- The ideas of the master (GOLDEN) are tried in the Tensor Core kernel first.

## The method

Nuome's construction (golden_tensor S5), validated on 256^3 and run on the card with cuBLASLt for
the products (`tensorhost --mode exact8`, BASELINE_TENSOR.md):

1. On the golden inputs every input x 2^23 is an integer in [-2^24, 2^24] (Nuome checked all
   134217728).
2. Take its remainders mod 256, 255, 253, 251, 247, 241, 239 and 233. Each one fits int8.
3. Run one INT8 product a modulus: the int32 sums are exact, |sum| <= 8192 x 128 x 128 = 2^27.
4. Rebuild with Garner: P = 2^63.58 > 2 x 2^61, so the sum is fixed. Round once.

Nuome's bounds: 8 is the least for remainders and 7 for any linear rebuild. Counting allows 4,
but no 4-product method is known.

## Where we start (measured)

| what | number | source |
|---|---|---|
| cuBLASLt INT8, one product, one minute | 250.6825 tera-ops, 4.3861 ms | BASELINE_TENSOR.md |
| cuBLASLt INT8, Nsight Compute | 237.53 tera-ops, 4.628896 ms, 2.67 GHz | BASELINE_TENSOR.md |
| exact8 first version (cuBLASLt products, NVRTC kernels), one minute | 11.7934 TFLOPS, 93.23 ms | BASELINE_TENSOR.md |
| its split | remainders 32.88, 8 products 36.61, rebuild 18.63 ms | the same |
| GOLDEN FP32, one minute (all 1) / Nsight Compute | 26.0178 / 22.690 TFLOPS | RESULTS.md |

The ceiling if the remainders and the rebuild cost nothing is 8 products at cuBLASLt's rate:
about 31.3 TFLOPS. That is reasoned from the measurements, not measured.

## References (Know Your Guess)

- `docs/ref/imma_probe.ptx`, `.sass`: our PTX, compiled by ptxas 12.4 for sm_89 and disassembled
  by nvdisasm 12.4. It gives the words of:
  - `IMMA.16832.S8.S8` (mma.sync m16n8k32 .row.col .s32.s8.s8.s32);
  - its `.SAT` form;
  - `LDSM.16.M88.4` and `.2` (ldmatrix x4 and x2).
- From those words, UNVERIFIED until our encoder writes the same words bit for bit:
  - opcode 0x237 in bits 0-11;
  - Rd bits 16-23, Ra bits 24-31, Rb bits 32-39, Rc bits 64-71;
  - .SAT bit 82;
  - control bits from bit 105 up, as in the other sm_89 instructions in `sm80async.rs`.
- The PTX ISA, "Matrix fragments for mma.m16n8k32" (.s8): which thread holds which A, B and C
  elements. It is UNVERIFIED on the card until the layout probe (step T3) passes.
- `crates/vi0-arch/src/sm80async.rs`: LDGSTS and the L2 policies (the master's).
- CUTLASS (BSD-3) `mma_multistage.h` and its sm80 int8 tile shapes are read for the structure only.

## Steps (one change at a time, each checked before it is timed)

- **T1. References.** Done: `docs/ref/imma_probe.*`.
- **T2. Encoder.** Done: `crates/vi0-arch/src/exacttc.rs` (IMMA.16832.S8.S8 with .SAT, LDSM .x2/.x4). Its test is the
  ptxas words, bit for bit.
- **T3. Layout probe on the card.** Done (2026-12-01, `tools/tcprobe`):
  - one warp ran one IMMA of our encoder, built into a cubin by our packer and run on NVIDIA's
    driver;
  - D equals the CPU's A B + C by the PTX ISA's m16n8k32 .s8 fragment layout: 128 of 128 words, in
    21 of 21 runs with different inputs (`logs/tcprobe/t3.txt`);
  - the encoder's IMMA words and the layout are verified;
  - still UNVERIFIED: IMMA's latency (4 NOPs of delay 15 stood after it) and the register
    alignments.
- **T4. First INT8 matrix product.** Done (2026-12-01, version 1: `exacttc::gemm1`,
  `tools/tcprobe` bin `tcgemm`):
  - 8192^3, one modulus (the golden inputs' remainders mod 256), our IMMA in our cubin;
  - 4 warps a block, warp tile 64 x 32 (16 IMMAs a k step of 32), fragments straight from global
    memory (32-bit loads, B transposed), no shared memory;
  - right: 4096 of 4096 words equal the CPU's int32 sums, and a second launch differs in 0 of
    67108864 words;
  - one minute back to back (`scripts/run_stable_tcgemm1_minute.ps1`): **25.5307 tera-ops**,
    1905 launches in 82041.3 ms (mean 43.0663 ms; the queue ran 22 s past the minute), 2850 MHz,
    194.6 W at the power cap, 8.383 J a product;
  - Nsight Compute, one launch at the card's own clock: **26.030 tera-ops** (42.23952 ms, 2.91 GHz,
    123.05 M cycles):
    - tensor pipe active 9.5 %, issue active 1.7 %, warps active 24.7 %;
    - the stall samples are mostly lg_throttle (1.85 M) and long_scoreboard (1.64 M): the global
      loads;
  - against cuBLASLt INT8 (250.68 / 237.53): about 1/10. The loads are the next thing to fix (T5).
- **T5. The master's ideas, one at a time**, each measured:
  - the block tile and raster order;
  - LDGSTS into four buffers;
  - two tiles a pass (no rotating buffer index);
  - the barrier at step bk - 2 with the next tile's loads in the last step;
  - the L2 policies (B evict_normal, A evict_last 0.75);
  - the global loads spread among the IMMAs;
  - the loop's place in its 128-byte lines;
  - a shared layout without bank conflicts for LDSM (XOR swizzle).
- **T6. The whole exact product with our kernels:**
  - remainders in 32-bit arithmetic (|x| <= 2^24 fits int32; the first version used 64-bit `%`);
  - the 8 moduli;
  - the rebuild, fused into the product's epilogue where the registers and shared memory allow it;
  - each option measured.
- **T7. The lossless golden output.** The 8192^3 C computed two independent ways (cuBLASLt
  exact8 and our kernel) must agree on every word. Its SHA-256 is then recorded like GOLDEN's.
- **T8. Results:**
  - one minute back to back and Nsight Compute;
  - J a product;
  - against cuBLASLt INT8, cuBLAS FP16 and GOLDEN.

The machine rules stay:
- no clock lock, no power-limit change, no GPU reset;
- every new kernel waits for the owner's word, with its worst case stated.
