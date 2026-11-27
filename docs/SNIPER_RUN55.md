# Sniper Gun, run 55: the three fixes from the register-bank diagnosis

- Kernel: `snipermm` (`crates/vi0-arch/src/snipermm.rs`), commit `2a1184e`.
- Run: `scripts/sniper_fix.ps1`, 2026-11-28, exit code 0.
- Log: `logs/hw/sniper_fix-20261128-012927.txt`.
- Setting: run 54's kernel at 8192 x 8192 x 8192:
  - tile 8 x 8, 8 x 16 threads (a 128 x 64 block of C);
  - depth 16, groups of 8, 2 stages, pad 4;
  - split columns, interleaved loads;
  - 242 registers (252 timed), 25616 bytes of shared memory;
  - computed occupancy 2 blocks = 8 of 48 warps an SM.
- Every kernel was checked against the processor before it was timed: 64 of 64 checked elements are bit for bit the processor's.
- Every kernel was then timed with bench_stable: 70 s, the first 10 s left out, the card's own clock.

## Results

| kernel | median TFLOPS | lowest | highest | samples | clock (measured) | of 29.15 | vs champion 16.49 |
|---|---|---|---|---|---|---|---|
| run 54 (no fix) | 11.2391 | 11.0616 | 11.3364 | 613 | 2599.2 MHz | 38.56 % | −5.25 |
| + banks | 11.0448 | 10.9095 | 11.0667 | 602 | 2611.0 MHz | 37.89 % | −5.45 |
| + banks + reuse | 11.0096 | 10.8772 | 11.0845 | 601 | 2605.5 MHz | 37.77 % | −5.48 |
| **+ banks + reuse + pinned scoreboards** | **12.1260** | 12.0525 | 12.2022 | 662 | 2491.1 MHz | **41.60 %** | **−4.36** |

The champion stays the 4-chain FMA loop at 16.49 TFLOPS.

### Stage timing

Taken from the timed kernels (thread 0 of 256 blocks, mean cycles a thread). The shares are of the timed kernel, which is slower than the untimed one (see S8).

| kernel | timed TFLOPS | cycles a multiply-add a thread | FMA issue an SM (of 4) | FMA (firing) | VRAM asked | shared reads | shared stores | barriers |
|---|---|---|---|---|---|---|---|---|
| run 54 | 10.9538 | 3.657 | 2.188 (54.7 %) | 66.13 % | 18.15 % | 8.02 % | 3.15 % | 4.42 % |
| + banks | 10.8370 | 3.556 | 2.250 (56.2 %) | 63.11 % | 20.27 % | 8.76 % | 2.98 % | 4.75 % |
| + banks + reuse | 10.8353 | 3.549 | 2.254 (56.4 %) | 63.00 % | 20.31 % | 8.83 % | 2.98 % | 4.75 % |
| + all three | 11.9879 | 2.735 | 2.925 (73.1 %) | 55.96 % | 32.71 % | 2.12 % | 4.01 % | 5.02 % |

How the two derived columns are worked out:

- **Cycles a multiply-add:** the FMA stage's cycles divided by 64 × 8192 (a thread does 64 multiply-adds a step, for 8192 steps).
- **FMA issue an SM:** 8 warps divided by the cycles a multiply-add.

## Conflicts

These counts come from the code, not from the card. Nsight Compute cannot run on VO's own driver.

### Register banks

- **What was counted:** the group loop's 512 multiply-adds, counted from the built code.
- **Model:** the bank is the register's number mod 2. This model was published for Volta and has not been measured on Ada.

| kernel | all three sources in one bank | two banked sources in one bank | reuse flag on a | shared loads waiting |
|---|---|---|---|---|
| run 54 | 256 / 512 | 512 / 512 | 0 / 512 | 17 / 32 |
| + banks | 0 / 512 | 512 / 512 | 0 / 512 | 17 / 32 |
| + banks + reuse | 0 / 512 | 64 / 512 | 448 / 512 | 17 / 32 |
| + all three | 0 / 512 | 64 / 512 | 448 / 512 | 0 / 32 |

Notes on the columns:

- **Two banked sources in one bank:** with three sources and two banks, two sources always share a bank. A source read from the reuse cache does not count. That leaves 64: the first multiply-add of each run of 8 that shares an a.
- **Waits:** a static checker (`check_waits`) confirms that every multiply-add waits for the shared loads it reads.

### Shared memory

- **What was counted:** one 128 x 64 block of the card's setting, run in the interpreter with every shared access traced (`sm70sim::run_block_traced`), over three tiles.
- **Model:** 32 banks of 4 bytes; an access of n words a lane is served in phases of 32 / n lanes. A phase needs as many wavefronts as the most distinct words any one bank holds in it. This is NVIDIA's documented model; the 8-lane phases for 128-bit accesses are widely reported but not measured on this card.
- **Same in every variant:** the three fixes do not touch the shared-memory layout, so all four variants give the same counts.

| access | instructions | wavefronts / least | conflict |
|---|---|---|---|
| LDS.128 (A and B reads in the groups) | 32 | 3072 / 3072 | none |
| STS.32 into A | 32 | 2 x | 2-way, on every store |
| STS.32 into B | 16 | 4 x | 4-way, on every store |
| all stores | 48 | 768 / 288 | 2.67 x |

In the stage timing, the shared-store stage is 3–4 % of a thread's cycles. Some of that stage is waiting for VRAM, not the stores themselves.

Test: `crates/vi0-arch/tests/sim_sniper.rs`, `conflicts_of_the_card_s_setting`. It prints the lines that begin `CONFLICTS`.

## Suspected problems

Each item below is a suspicion, not a finding. None of them has been confirmed on the card.

- **S1. Clock drop with the pinned scoreboards.**
  - Measured: both pinned kernels ran at 2491.1 and 2486.9 MHz; the six others ran at 2573.9–2611.0 MHz, so about 4 % lower.
  - Suspected: the card lowered its clock under the higher FMA rate (power or heat).
  - Not measured: power and temperature.
  - At the measured clock, the pinned kernel is 41.34 % of that clock's peak, against 36.72 % for run 54.
- **S2. The bank fix made the kernel slower.**
  - Measured: −1.7 % untimed and −1.1 % timed, even though the FMA stage's cycles a multiply-add fell from 3.657 to 3.556.
  - Measured: the VRAM-ask share rose from 18.15 % to 20.27 %.
  - Suspected: (a) the mod 2 bank model is not Ada's, or (b) the time saved in the FMA stage moved to the wait for VRAM.
  - Not checked: which of the two it is.
- **S3. Reuse flags had no measurable effect.**
  - Measured: −0.3 % untimed, ±0.0 % timed; cycles a multiply-add went from 3.556 to 3.549.
  - Not known: what the reuse bit means. It was taken from the reference's layout of the scheduling word (`add_reuse(idx)`), which the reference never sets.
  - Not proven: that the card honours the bit at all.
- **S4. The wait moved to VRAM.**
  - Measured: with the pinned scoreboards, the VRAM-ask stage rose to 32.71 % (from 20.31 %), and its cycles rose from about 600 k to 838–886 k a thread.
  - Suspected: once the shared reads no longer wait, the global loads of the next tile are not far enough ahead with 2 stages.
  - Also possible: the first shared store of a put waits for all 6 global loads of the tile at once, because they now share scoreboard 5.
- **S5. Shared-store bank conflicts.**
  - From the static count: the A stores are 2-way and the B stores 4-way.
  - Suspected cost: small, because the stage is 3–4 % of cycles, but it is a known conflict and should be removed.
- **S6. Low occupancy.**
  - From the build: 242 registers give 8 of 48 warps an SM, which leaves little room to hide latency.
  - Even at its best, FMA issue reaches 73.1 % of the maximum, and only inside the FMA stage.
- **S7. The register-bank model is unverified.** All register-bank counts above depend on it.
- **S8. Timing changes the kernel.**
  - Measured: the timed kernels are 1.1–2.5 % slower than the untimed ones (252 against 242 registers, and 10 more instructions in the loop).
  - The stage shares are therefore shares of a slightly different kernel.
- **S9. The stage timing is a sample.** It reads thread 0 of 256 blocks, not every warp.
- **S10. A stale fault record.**
  - Seen: before any job, the card's fault record reads reason 29 (a reason VO has no name for), NOT marked valid.
  - Seen in earlier runs too: the same record appears in runs 52–54, with slightly different values.
  - Suspected: left over from boot or the firmware. No job failed.
- **S11. Open from earlier runs.**
  - The timed champion's 16.71 is not explained and not confirmed.
  - The `scripts/lossless_fix.ps1` re-run (GEMV rows with 512 threads) has not been run.

## Fixed in this round

- **Scoreboard pin pass:** steps were found by runs, which merged steps 6 and 7, so step 7's multiply-add did not wait for its loads. The static checker caught it. It now counts loads and multiply-adds, and it was fixed before the card run.
- **Run label:** the `--sniper-split` label said "run 53's best setting". It now says "run 54's kernel".
