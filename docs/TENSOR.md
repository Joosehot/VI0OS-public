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
- **T5. The master's ideas, one at a time.** 20 fixes done (2026-12-01, `exacttc::gemm2`, knobs
  in `Opt2`, `tcgemm --v 2 ...`).
  - Every version was right: 4096 of 4096 words equal the CPU's int32 sums, and a second launch
    differs in 0 words.
  - Quick measure: 100 launches back to back, GPU-event median, tera-ops. Logs in
    `results/raw/tcprobe/fix*.txt`.

  | fix | what | tera-ops | kept |
  |---|---|---|---|
  | 1 | block 128x256, 8 warps (2x4), warp 64x64; LDGSTS to shared, 2 stages, 2 tiles a pass; LDSM.x4 | 75.84 (gemm1: 25.47) | yes |
  | 2 | XOR swizzle of the 16-byte chunks (ncu: 0 bank conflicts already) | 75.96 | yes |
  | 3 | 4 stages alone (96 KB, dynamic shared) | 60.06 | after fix 4 |
  | 4 | raster 8 (with 4 stages: 176.89) | 176.02 | yes |
  | 5 | fragment double buffer | 171.50 vs 177.65 | no |
  | 6 | IMMA delay 8 (4: 178.51, 2: 177.71) | 178.84 | yes |
  | 7 | the next tile's copies spread among the IMMAs | 188.87 | yes |
  | 8 | the second k step's LDSMs in the middle of the first's IMMAs | 190.85 | yes |
  | 9 | L2 policies (A evict_last 0.75, Bt evict_normal) | 192.25 vs 192.36 | no |
  | 10 | the barrier in the middle of the tile, copies 2 tiles ahead | 204.33 | yes |
  | 11 | the loop's place in its lines (pad 1, 3, 5, 7) | 203.09 .. 203.40 | no |
  | 12 | light stores (no NOP before each) | 204.41 vs 204.33 | no |
  | 13 | the next tile's first LDSMs during this tile's second k step | 203.36 vs 204.25 | no |
  | 14 | raster 16 (l2 again: 206.09) | 206.13 | yes |
  | 15 | IMMA order column-major | 202.17 vs 203.86 | no |
  | 16 | IMMA delay 6 / 10 | 206.05 / 205.58 | no |
  | 17 | copies every 3rd / 8th IMMA | 206.45 / 205.15 | no |
  | 18 | the prefetch after IMMA 8 / 24 | 205.62 / 204.80 | no |
  | 19 | serpentine raster | 208.49 | yes |
  | 20 | the best combination, measured properly | below | |

  **The best** (`--v 2 --swizzle --stages 4 --spread --prefetch --midbar --raster 16 --serpentine
  --imma-delay 8`): 1208 instructions, 238 registers, 96 KB shared memory.
  - One minute back to back (`scripts/run_stable_tcgemm2_best_minute.ps1`): **205.6133
    tera-ops**.
    - 11734 launches in 62747.2 ms, mean 5.3475 ms.
    - 2490 MHz median, 195.1 W at the power cap (0x4), 1.043 J a product.
  - Nsight Compute, one launch at the card's own clock: **222.009 tera-ops**.
    - 4.952544 ms, 2.73 GHz, 13.59 M cycles.
    - Tensor pipe 87.2 %, DRAM 327 MB.
  - Against cuBLASLt INT8:
    - Nsight Compute: 237.532 tera-ops, 12.45 M cycles. Ours is 93.5 % of it in tera-ops and
      takes 9.2 % more cycles.
    - The minute numbers cannot be compared: cuBLASLt's 250.68 ran on A and B all 1 (2850 MHz,
      189.1 W), and ours on the golden remainders, whose bits toggle (2490 MHz at the same cap).
      The same inputs were not measured for both.
- **T6. The whole exact product with our kernels.** Done 2026-12-01.
  - Code:
    - `crates/vi0-arch/src/exact6.rs`: `residues` and `rebuild`;
    - 8 x `exacttc::gemm2` (the best of T5);
    - the host is `tools/tcprobe` bin `tcexact`.
  - Moduli 256, 253, 251, 247, 241, 239, 233, 229 (P = 2^63.42). 255 is left out, so no
    remainder needs a fix: |r| <= p/2 + 1 <= 127 for p <= 253.
  - Remainders by FP32: q = FFMA(s, 1/p, 1.5 2^23) - 1.5 2^23, then r = FFMA(q, -p, s), and the
    byte is the low 8 bits of r + 1.5 2^23.
  - Rebuild by the CRT basis: X = sum r'_i E_i mod 2^64, with the carry chain ptxas writes
    (IADD3 P0 + IMAD.X).
    - k = round(sum r'_i E_i / P) in f32. The sum over P is within 0.19 of k, because
      |s| <= 2^61 = 0.19 P.
    - s = X + k (2^64 - P), I2F.S64 (round to nearest even, once), x 2^-46.
  - New instructions, each written back to ptxas 12.4's words bit for bit (`tests/exacttc.rs`,
    `docs/ref/rebuild_probe*.sass`): IMAD.WIDE.U32 (immediate, C = RZ), IADD3 with a carry out,
    IMAD.X with a carry in, I2F.S64, I2FP.F32.S32.
  - The arithmetic was simulated on the CPU instruction by instruction (`tests/exact6.rs`,
    f32 mul_add = FFMA):
    - 2 000 000 values x 8 moduli: every remainder fits int8 and is right mod p;
    - 1 000 000 sums up to +-2^61, with arbitrary int32 representatives: every rebuilt word is
      the exact sum rounded once.
  - Version 1 schedules VO's way: serial, with a NOP before every store. Slow, but proven.
  - The first run on the card was WRONG (4066 of 4096 words). The stage checks (`tcexact
    --stages`) found the remainders and the int32 sums right on all 8 moduli. The rebuild's step
    dump (`--dbg`) then showed the cause: `sm70bits::shr_imm` with signed = true makes a LOGICAL
    shift on the card (it was from the reference only). The fix keeps the shift unsigned:
    c' = c + p 2^20 >= 0, then v = (c' >> 14)(16384 mod p) + (c' & 16383).
  - **Right:** 4096 of 4096 words are the exact sum rounded once (the CPU's i128 sums), bit for
    bit, and a second product differs in 0 of 67108864 words.
  - One product (GPU events): remainders 8.91 ms, 8 INT8 products 39.14 ms, rebuild 6.85 ms,
    all 54.90 ms = 20.03 TFLOPS.
  - **One minute back to back** (`scripts/run_stable_tcexact_minute.ps1`, golden inputs):
    **18.7915 TFLOPS, lossless**.
    - 1111 products in 65005.9 ms, mean 58.5112 ms.
    - 2535 MHz median, 186.0 W at the power cap, 10.882 J a product.
    - For the same golden inputs, GOLDEN's sustained number is 18.912 TFLOPS (300 launches,
      RESULTS.md), and the first exact8 (cuBLASLt products, NVRTC kernels) was 11.7934.

- **T6 next ten fixes (Know Your Guess).** Each has a reference, or a measurement of ours behind
  it. None is run yet.

  | # | fix | why (the measurement or the reason) | reference |
  |---|---|---|---|
  | 1 | schedule the remainder and rebuild kernels instead of running them serially | serial puts a 15-cycle delay and a wait on every instruction | NAK `sm80_instr_latencies.rs` through `sm70sched`; ptxas's scheduling words in `docs/ref/*.sass` |
  | 2 | 128-bit loads and stores in both kernels | 4 32-bit loads and stores where 1 does | ptxas `LDG.E.128` (`docs/ref/imma_probe.sass`); `sm70::store_global_128`, run on the card |
  | 3 | pack the 4 bytes with PRMT, not AND/SHL/ADD | 10 instructions for each modulus word become 3 | PTX ISA `prmt`; a ptxas probe first |
  | 4 | transpose B through shared memory, so the Bt stores are coalesced | now every store of a warp hits another 32-byte sector | M. Harris, "An Efficient Matrix Transpose in CUDA C/C++" (NVIDIA blog), and the CUDA C++ Programming Guide's shared-memory example |
  | 5 | the product's epilogue writes c mod p (one byte or 16 bits), not the int32 | the rebuild takes any representative (tests/exact6.rs); 2 GB written and read becomes 0.5 GB or less | our own: exact6's bound and tests |
  | 6 | one launch for the 8 moduli (blockIdx.y = the modulus) | 2048 blocks / 46 SMs = 44.5 waves: the half wave at each launch's end is lost 8 times | our ncu (`launch__occupancy_limit_*`, the grid) |
  | 7 | block tile 256 x 128, the shape cuBLASLt chose for this problem | its kernel `cutlass_80_tensorop_i16832gemm_s8_256x128_64x3` reached 95.6 % tensor pipe against our 87.2 % | the ncu report `results/raw/ncu-int8-*` (the name only; cuBLAS is not opened) |
  | 8 | 3 stages of k 64 (the same name's `64x3`), with the barrier placed for 3 | 4 stages alone lost (fix 3); with midbar 4 is needed now; 3 with a reworked barrier saves 24 KB | the same ncu name; CUTLASS `mma_multistage.h` (BSD-3) for the barrier order with 3 stages |
  | 9 | reuse flags on IMMA's operands, if ptxas writes them | short_scoreboard and wait stalls remain; HMMA and FFMA have operand reuse | a ptxas probe with several mma.sync sharing an A fragment; UNVERIFIED until ptxas shows them on IMMA |
  | 10 | the remainders made inside the product's loop from FP32 tiles in shared memory | removes both remainder kernels and their 1.5 GB of traffic; the copies are 4x larger, though (FP32, not int8) | LDGSTS (ours) and STS (`sm70bits::store_shared`); the trade-off has to be measured |
- **T6 fixes, run (2026-12-01).** Every version was right before it was timed: 4096 of 4096 words
  equal the exact sum rounded once, and a second product differs in 0 words. Quick measure: 20
  whole products back to back, GPU-event median (base: 57.77 ms).

  | # | fix | median ms | split (remainders / 8 products / rebuild) | kept |
  |---|---|---|---|---|
  | 1 | sm70timed scheduling of our kernels (T6's instructions in exacttc::uses) | 56.84 | 9.02 / 39.20 / 6.12 | yes |
  | 2 | 128-bit loads and stores (16 values, 4 words a thread) | 51.03 | 4.03 / 39.28 / 5.10 | yes |
  | 3 | PRMT byte packing (ptxas words, docs/ref/prmt_reuse_probe.sass) | 50.97 | 4.04 / 39.19 / 5.09 | no (no change) |
  | 9 | IMMA A-operand .reuse (ptxas writes it: scheduling bit 26) | 51.18 | 4.04 / 39.82 / 5.10 | no (worse) |
  | 6 | one launch for the 8 moduli (blockIdx.y; SR_CTAID.Y = 0x26, now seen right on the card) | 50.71 | 4.12 / 38.74 / 5.09 | yes |
  | 5 | the epilogue writes r' in 16 bits (two a word by PRMT); the rebuild reads 16-bit planes | 46.95 | 4.07 / 36.90 / 2.82 | yes |

  - Fix 5 was first WRONG: exacttc::uses had I2FP as a scoreboarded Load, and a reader right
    after it raced.
    - Serial scheduling gave the right answer.
    - ptxas gives I2FP no scoreboard and puts a dependent FFMA 5 cycles after it
      (`docs/ref/i2fp_latency_probe.sass`).
    - Now I2FP is Fixed (sm70timed's Alu row gives an FMA reader 5).
    - Fix 1's timed rebuild had been right only because other instructions stood in between.
  - Not done: 4 (B's transpose through shared memory; the remainders take 4.07 ms against about
    3.3 ms for their 1.5 GB at the card's bandwidth), 7 (block tile 256 x 128), 8 (3 stages),
    10 (the remainders inside the product's loop).
  - **After fixes 1, 2, 5, 6, one minute back to back** (`scripts/run_stable_tcexact2_minute.ps1`,
    golden inputs): **22.9621 TFLOPS, lossless**.
    - 1459 products in 69862.5 ms, mean 47.8838 ms.
    - 2460 MHz median, 188.9 W, 9.047 J a product.
    - As INT8 work, 183.70 tera-ops over the whole pipeline.
    - The whole C has the lossless golden SHA-256 (2efe102a...8b45).
    - GOLDEN's FP32 on the same golden inputs: 18.912 TFLOPS (300 launches, median). That is
      another measure (a median of 300, not a one-minute mean) and another answer (GOLDEN's fma
      order, not the exact sum rounded once).
- **Towards 200 tera-ops over the whole lossless pipeline (2026-12-01).** 200 tera-ops means a
  mean of 43.98 ms for one product's 8 x 2 x 8192^3 INT8 operations. Every version was right
  (4096 of 4096 words, a second product 0 differing words). Base: 46.95 ms (20 products, median).

  | fix | median ms | split (remainders / products / rebuild) | kept |
  |---|---|---|---|
  | B1: byte planes (r as an int8, 4 a word from 2 neighbouring tiles; `rebuild8` sign-extends by PRMT) | 45.04 | 4.12 / 36.53 / 1.67 | yes |
  | B2: 32 values a thread in the remainders (whole 32-byte sectors) | 45.01 | 4.04 / 36.73 / 1.67 | no (no change) |
  | raster 8 / 32 in the 8-modulus launch | 45.86 / 47.81 | | no |
  | IMMA delay 6 / 10 | 45.20 / 45.31 | | no |
  | copies every 3rd IMMA | 45.29 | | no |
  | no serpentine | 45.56 | | no |

  - The remainders run at about 380 GB/s (1.5 GB in 4.04 ms) and the rebuild at about 460 GB/s
    (0.77 GB in 1.67 ms). The card's peak is 504 GB/s, so both are near the bandwidth.
  - **One minute back to back, B1** (`scripts/run_stable_tcexact3_minute.ps1`): **23.8065 TFLOPS
    = 190.45 tera-ops**, lossless.
    - 1506 products, mean 46.1854 ms.
    - 2445 MHz, 189.9 W, 8.769 J a product.
  - **The same with A fixed** (weights: A's remainders made once before the minute; a different
    measure, reported apart; `run_stable_tcexact3_afixed_minute.ps1`): **24.5368 TFLOPS = 196.29
    tera-ops**.
    - 1596 products, mean 44.8107 ms.
    - 2415 MHz, 191.7 W, 8.591 J a product.
  - Left: the INT8 products themselves (about 36 ms of the 44 to 46). Their knobs are exhausted.
    What remains is structural: block tile 256 x 128, 3 stages, the remainders inside the loop.
- **Structural changes (2026-12-01).**
  - **ncu of the whole lossless pipeline** (`results/raw/ncu-pipeB1-*`, one product):
    - gemm2 (8 moduli, one launch): 36.67 ms at 2.68 GHz, **tensor pipe 95.2 % active** (cuBLASLt's
      kernel: 95.6 %). The INT8 products are at the tensor pipe's limit.
    - Remainders: A 1.70 ms, B 2.29 ms (B's stores are a column apart). Both are long_scoreboard
      bound.
    - Rebuild: 1.65 ms (about 476 GB/s).
    - So 200 tera-ops over the whole pipeline needs everything but the products under about 3.9 ms
      at the sustained clock. Now it is about 5.6 ms.
  - S1, gemm2's set-up timed instead of serial: 45.04 vs 45.09 ms. Not kept.
  - S2, B's remainders through shared memory (exact6::residues_bt; a warp writes a Bt row in 128
    consecutive bytes; STS / LDS in ptxas's form, `docs/ref/shared32_probe.sass`, words checked
    in tests/exacttc.rs):
    - Timed by sm70timed it is WRONG on the first plane only (mod 256: 525 to 732 of 4096 bytes
      wrong, the other 7 planes right).
    - Making the barrier wait on all scoreboards did not change that.
    - Serial it is right, but slower: remainders 5.95 ms against 4.10.
    - **Found by bisecting** (`residues_bt_range`: chosen instructions made to wait on all
      scoreboards, delay 15):
      - making the code before the barrier serial fixed it, and so did each part of it a little;
      - the fault grew with speed: a race between warps, so the barrier did not hold.
      - Cause: exact6's timed `finish` gave BAR.SYNC sm70timed's word (delay 1, no yield).
        ptxas and the master (`sm70sync::finish`) give it BAR_SCHED (delay 6, yield).
      - With BAR_SCHED back it is right (0 of 4096 bytes wrong).
    - Timed and right: remainders 4.08 -> 4.00 ms; 20-product median 45.16 -> 44.90 ms. **Kept.**
    - One minute: **23.9359 TFLOPS = 191.49 tera-ops** (1513 products, mean 45.9356 ms, 2445 MHz,
      189.8 W).
    - With A fixed: 24.5208 TFLOPS = 196.17 (1595, mean 44.8399 ms, 2385 MHz). No change from
      196.29.
  - The block tile 256 x 128 and 3 stages were not built: with the tensor pipe at 95 %, they can
    win only a few percent of the products at most.
- **T7. The lossless golden output.** Done 2026-12-01. The 8192^3 C was computed two
  independent ways, and they agree on every word:
  - `tcexact`: our kernels, moduli ..., 229;
  - `tensorhost --mode exact8`: cuBLASLt's INT8 products and NVRTC kernels, moduli ..., 255,
    64-bit Garner.
  - Both are right on 4096 CPU-checked words, and they are equal in 67108864 of 67108864 words.
  - **The lossless golden SHA-256: `2efe102ae62ca31fedf02559dcfe3d5075dab9d6a647ff0802918e3d36eb8b45`**
    (`results/raw/tcexact/lossless_c_8192.sha256`; the 256 MB file is in the git-ignored `logs/`).
- **T8. Results:**
  - one minute back to back and Nsight Compute;
  - J a product;
  - against cuBLASLt INT8, cuBLAS FP16 and GOLDEN.

- **INT4 and lossless INT2** (owner, 2026-12-01; Nuome's answer: one INT4 product is the exact INT2
  product, values -2 .. 1 unchanged, Nuome bench/tensor_exact/plain_int2_logical.txt).
  - `IMMA.16864.S4.S4` from ptxas 12.4 on our probe `docs/ref/imma4_probe.ptx` (.sass): the S8
    words with bits 72..96 = 0x7854 (S8 0x405c); `.SAT` the same bit 82. `exacttc::imma_16864_s4`,
    written back bit for bit (`tests/exacttc.rs`).
  - gemm2 `Opt2::s4`: the same kernel, k in bytes, two int4 a byte (low nibble first). The PTX ISA's
    m16n8k64 .s4 fragments hold element 8t + i in nibble i where m16n8k32 .s8 holds 4t + i in byte i,
    so the same LDSMs load them. `tcgemm --v 2 --s4 [--int2]`, 8192 x 8192, K = 8192 int4 values.
  - Checks: 4096 of 4096 words equal the CPU's int32 sums; a second launch equal in 67108864 of
    67108864 words; both data sets.
  - One minute back to back (`scripts/run_stable_tcgemm2_s4_minute.ps1`, the best gemm2's fixes):
    - INT2 data (-2 .. 1): **377.0703 tera-ops**, 21090 launches in 61497.0 ms, mean 2.9159 ms,
      median 376.36; 2550 MHz median, 193.6 W, 0.565 J a product.
    - INT4 data (-8 .. 7): **370.3120 tera-ops**, 20719 launches in 61517.8 ms, mean 2.9691 ms,
      median 370.13; 2520 MHz median, 193.8 W, 0.575 J a product.
    - Against our INT8 gemm2's minute (205.6133): 1.83x (INT2 data), 1.80x (INT4). Against
      cuBLASLt INT8's minute (250.6825): 1.50x, 1.48x.
  - Not run: Nsight Compute. Not tuned for INT4: the fixes are INT8's (the tile is twice as deep in
    values, the same in bytes).
  - **The Tensor Core master (owner, 2026-12-01): INT2/4 at 377.0703 tera-ops** (named INT2/4 by the owner: INT2 values on the INT4 product) (the INT2-data minute
    above). The same line is in CLAUDE.md. New Tensor Core kernels are compared against it, in
    tera-ops of the same one-minute measurement. Open: its Nsight Compute number, and fixes tuned
    for INT4 (the kernel still has INT8's).

- **The 30 INT2/4 fixes and the new master** (owner, 2026-12-01: "400 tera-ops before deploying").
  - `scripts/run_int24_fixes.ps1`: the master plus one change each, 8192^3 on INT2 data, 1000
    launches each, every one RIGHT (4096 of 4096 words, a second launch equal). Summary:
    `results/raw/int24_fixes/summary-20261201-133301.txt`.
  - **I1, C stored by STG.E.64** (`Opt2::stg64`; `sm70::store_global_64` from ptxas,
    `docs/ref/stg64_probe`): **428.4328 tera-ops**. The master in the same run: 381.60 before,
    378.71, 376.45, 376.02 between, 376.42 after (the card warming).
  - The other 29 (I2-I7 variants and 20 INT4 retunes of INT8's knobs) stayed within that drift or
    below; the lowest were the mid barrier after IMMA 16 (369.84) and the copies in step 1 (370.21).
  - Why STG.E.64 wins this much is not known (not profiled). It halves the stores and fills each
    32-byte sector whole.
  - **The new master (owner, "BLESS HIM"): INT2/4 + STG.E.64, 428.4328 tera-ops over 1000 launches.**
    - One minute back to back (`scripts/run_stable_int24_master_minute.ps1`): **422.3337 tera-ops**,
      23559 launches in 61334.0 ms, mean 2.6034 ms, median 421.74; 2490 MHz median, 195.7 W at the
      power cap (0x4), 0.510 J a product. RIGHT 4096 of 4096, a second launch equal in all words.
    - Against the old master's minute (377.0703): 1.120x. Nsight Compute not measured yet.

The machine rules stay:
- no clock lock, no power-limit change, no GPU reset;
- every new kernel waits for the owner's word, with its worst case stated.
