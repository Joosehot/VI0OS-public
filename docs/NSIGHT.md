# Nsight Compute on VO's kernels

Nsight Compute (ncu) does not work on VO's driver. It works on NVIDIA's own one, and VO's
kernels can run there: `vi0os cubin` packs a hand-assembled kernel as the ELF NVIDIA's driver
loads (`crates/vi0-arch/src/cubin.rs`), and `tools/ncuhost` loads it with cuModuleLoad.

## What is here

- `vi0os cubin sniper|ccommander --a HEX --b HEX --c HEX --out FILE` and
  `vi0os cubin champion --c HEX --out FILE`: the kernel at those device addresses (the kernels
  take no parameters; the addresses are in the code). It prints the launch and, for the champion,
  the word every thread must store. cuobjdump reads all three.
- `tools/ncuhost` (own crate, no dependencies, `cargo build --release` in it): NVIDIA's driver
  through nvcuda.dll. It allocates A, B and C, has each kernel packed, fills A and B with the
  interpreter tests' values, poisons C, launches once, compares 64 words with the processor (a
  wrong kernel STOPS it), then launches once more. It measures no speed.
- `scripts/ncu_profile.ps1`: ncu --set full on the second launch of each kernel. It refuses to
  start while VO's driver is loaded or while the card is not on NVIDIA's driver.

On this machine: Nsight Compute 2024.1.0, CUDA 12.4, NVIDIA's driver 32.0.15.9186 installed
for the RTX 4070 and the card disabled in Device Manager (problem code 22) so that VO owns it.

## Switching the card to NVIDIA's driver and back

1. Power the machine off and on. VO's driver (vogpu, started by hand) is then not loaded, and
   the card is fresh after VO's runs. Never unload vogpu under a running card: it crashed the
   machine on 2026-11-27.
2. Device Manager, Display adapters, NVIDIA GeForce RTX 4070: Enable device.
3. As administrator: `powershell -ExecutionPolicy Bypass -File scripts/ncu_profile.ps1`.
4. Back to VO: Disable device in Device Manager, then power the machine off and on before
   `scripts/windrv.ps1 -Load`.

## The first run (2026-11-28, commit `385e3d7`, report `logs/ncu/ncu-20261128-210727.ncu-rep`)

NVIDIA's driver (CUDA driver API 13.1) loaded all three cubins; all three were RIGHT against
the processor (64 of 64 words bit for bit). ncu --set full, its default clock control (the SM
at 1.92 GHz, so the durations are not bench_stable's and not comparable with it):

| | Sniper Gun (run 55) | CCommander | champion |
|---|---|---|---|
| duration | 109.24 ms | 79.51 ms | 190.27 ms |
| compute (SM) throughput | 51.01 % | 70.02 % | 65.54 % |
| DRAM throughput | 33.71 % | 45.97 % | 0.27 % |
| issue slots busy | 51.27 % | 70.28 % | 65.55 % |
| executed IPC (active) | 2.04 | 2.80 | 2.43 |
| warp cycles per issued instruction | 3.89 | 2.84 | 18.14 |
| active / eligible warps a scheduler | 1.99 / 0.71 | 2.00 / 1.16 | 11.89 / 6.32 |
| no eligible warp | 48.73 % | 29.74 % | 34.45 % |
| registers, occupancy (theoretical / achieved) | 242, 16.67 / 16.62 % | 242, 16.67 / 16.64 % | 21, 100 / 99.17 % |

ncu's notes: both matmuls' shared stores average a 2.7-way bank conflict (671088640 conflicts,
62.50 % of the stores' 1073741824 wavefronts; 16 % excess wavefronts of all shared accesses);
2 % excess global sectors (uncoalesced). The champion's biggest stall is "not selected"
(8.6 of its 18.1 cycles between two instructions, 47.7 %).

## The CCommander with fix 6 (2026-11-28, commit `af0f2fe`, report `logs/ncu/ncu-20261128-211957.ncu-rep`)

Shared stores without bank conflicts (B as STS.128, A's threads remapped). RIGHT against the
processor (64 of 64 words). ncu --set full, SM at 1.92 GHz; the CCommander before it (fixes 4
and 5, report `ncu-20261128-210727`) beside it:

| | CCommander, fixes 4 + 5 | CCommander, fixes 4 + 5 + 6 |
|---|---|---|
| duration | 79.51 ms | 83.90 ms |
| compute (SM) throughput | 70.02 % | 65.68 % |
| DRAM throughput | 45.97 % | 42.32 % |
| issue slots busy | 70.28 % | 65.86 % |
| executed IPC (active) | 2.80 | 2.63 |
| warp cycles per issued instruction | 2.84 | 3.03 |
| eligible warps a scheduler (of 2.00 active) | 1.16 | 1.09 |
| no eligible warp | 29.74 % | 34.14 % |
| mem busy / mem pipes busy | 71.02 / 44.98 % | 65.49 / 39.90 % |

ncu reports no shared-store bank conflict and no excess shared wavefronts any more (before:
2.7-way, 671088640 conflicts). Excess global sectors: 2 %, unchanged. Fix 6 also changed which
thread loads which A chunk from VRAM (2 threads a 32-byte sector instead of 4 threads a 64-byte
run).

## The CCommander with fix 7 (2026-11-28, commit `5a62d14`, report `logs/ncu/ncu-20261128-212522.ncu-rep`)

A's threads as before (the owner's word), B stored as STS.128, blocks in groups of 8 block
rows. RIGHT against the processor (64 of 64 words). ncu --set full, SM at 1.92 GHz:
duration 76.90 ms; DRAM throughput 20.30 %; L2 hit rate 85.46 %; compute (SM) throughput
71.66 %; issue slots busy 71.85 %; executed IPC (active) 2.87; warp cycles per issued
instruction 2.78; eligible warps a scheduler 1.19; no eligible warp 28.15 %; mem busy 67.50 %;
mem pipes busy 43.54 %. ncu: shared stores average a 2.2-way bank conflict (A's), 268435456
excess shared wavefronts (7 % of all); excess global sectors 2 %.

## At the card's own clock (2026-11-28, commit `41a21a5`, `-Clock`, report `logs/ncu/ncu-20261128-212729.ncu-rep`)

`--clock-control none --section SpeedOfLight`, one profiled launch of each (the second; the
first was checked RIGHT against the processor). Not bench_stable: one launch, not a sustained
median. Teraflops = operations / duration (2 x 8192^3 for the CCommander, 8192^2 x 1024 x 16 x 2
for the champion).

| | CCommander (`5a62d14`) | champion |
|---|---|---|
| duration | 67.35 ms | 125.83 ms |
| SM frequency | 2.19 GHz | 2.90 GHz |
| elapsed cycles | 147,873,388 | 366,940,108 |
| teraflops | 16.3253 | 17.4761 |
| of 29.15 | 56.00 % | 59.95 % |
| compute (SM) throughput | 71.64 % | 65.54 % |
| DRAM throughput | 24.21 % | 0.40 % |

## Fix 8 at the card's own clock (2026-11-28, commit `41a1cee`, `-Clock`, report `logs/ncu/ncu-20261128-213118.ncu-rep`)

A's second half shifted 8 words (A's stores without bank conflicts, the threads as before).
Both RIGHT against the processor. One profiled launch each, `--clock-control none --section SpeedOfLight`:

| | CCommander (`41a1cee`) | champion |
|---|---|---|
| duration | 66.26 ms | 125.51 ms |
| SM frequency | 2.22 GHz | 2.91 GHz |
| elapsed cycles | 147,090,818 | 366,506,444 |
| teraflops | 16.5939 | 17.5207 |
| of 29.15 | 56.93 % | 60.11 % |
| compute (SM) throughput | 71.92 % | 65.54 % |
| DRAM throughput | 23.62 % | 0.40 % |

## Fixes 9 and 10 (2026-11-28)

- `51b56fd` (swirl with slot-1 reuse; bit 109 on every group-loop instruction): the card stopped
  the checking launch, CUDA error 700 (ILLEGAL_ADDRESS); the driver logged "Out Of Range
  Address" on every SM. Nothing profiled.
- `dd6279c` (bit 109 as ptxas sets it: not on a fixed-latency instruction with a delay of 3 or
  more): RIGHT against the processor. At the card's own clock (`-Clock`, report
  `logs/ncu/ncu-20261128-214126.ncu-rep`, nvidia-smi `logs/ncu/smi-20261128-214122.csv`):

| | CCommander (`dd6279c`) | champion |
|---|---|---|
| duration | 66.05 ms | 125.54 ms |
| SM frequency | 2.25 GHz | 2.91 GHz |
| elapsed cycles | 148,688,907 | 366,606,336 |
| teraflops | 16.6467 | 17.5165 |
| of 29.15 | 57.11 % | 60.09 % |
| compute (SM) throughput | 71.13 % | 65.54 % |
| DRAM throughput | 26.94 % | 0.40 % |

## The block tile 128 x 128 (2026-11-28, commit `eb53ec8`, `-Clock`, report `logs/ncu/ncu-20261128-214728.ncu-rep`)

The CCommander with 16 x 16 threads (block tile 128 x 128, 4096 blocks of 256 threads, 234
registers, 8 warps an SM). Both RIGHT against the processor. One profiled launch each:

| | CCommander (`eb53ec8`) | champion |
|---|---|---|
| duration | 64.04 ms | 125.56 ms |
| SM frequency | 2.46 GHz | 2.91 GHz |
| elapsed cycles | 157,550,961 | 366,608,968 |
| teraflops | 17.1691 | 17.5137 |
| of 29.15 | 58.90 % | 60.08 % |
| compute (SM) throughput | 66.19 % | 65.54 % |
| DRAM throughput | 18.36 % | 0.40 % |

nvidia-smi during the run (`logs/ncu/smi-20261128-214724.csv`, values updated about every 0.5 s,
so not tied to one kernel): power.draw up to 135.32 W, power.draw.instant up to 192.26 W (limit
200 W), up to 68 C, clock event reasons 0x0, 0x1, 0x4 (SW power cap) and 0x24 (SW power cap and
SW thermal slowdown).

## Weak global accesses (2026-11-28, commit `db03afd`, `-Clock`, report `logs/ncu/ncu-20261128-215234.ncu-rep`)

Fix 11: the global loads and stores weak (order bits 77..79 = 0). Both RIGHT against the
processor. One profiled launch each, at the card's own clock:

| | CCommander (`db03afd`) | champion |
|---|---|---|
| duration | 59.66 ms | 125.55 ms |
| SM frequency | 2.63 GHz | 2.91 GHz |
| elapsed cycles | 157,903,152 | 366,641,198 |
| teraflops | 18.4296 | 17.5151 |
| of 29.15 | 63.22 % | 60.09 % |
| compute (SM) throughput | 66.05 % | 65.54 % |
| DRAM throughput | 21.69 % | 0.40 % |

The CCommander is above the champion by this measurement (ncu, one launch, the card's own
clock; not bench_stable, so the champion line of CLAUDE.md, a bench_stable number, is not
changed here). nvidia-smi (`logs/ncu/smi-20261128-215230.csv`): power.draw up to 162.49 W,
power.draw.instant up to 191.47 W, up to 68 C, reasons 0x0, 0x1, 0x4, 0x24.

## Occupancy: 8, 12 and 16 warps an SM (2026-11-28, commit `3c0b3a4`, `scripts/occupancy.ps1`, logs `logs/ncu/occ-20261128-220036/`)

All RIGHT against the processor (each checking launch, and again before each sustained run). No
local loads or stores (ncu: smsp__sass_inst_executed_op_local_ld/st.sum = 0). Variants: 8 = the
CCommander (`db03afd` settings, 16 x 16 threads, tile 8 x 8, block tile 128 x 128); 12 = 8 x 16
threads, tile 8 x 8, block tile 128 x 64, two fragment sets; 16 = 32 x 16 threads, tile 8 x 4,
block tile 128 x 128, two fragment sets. Carveout 100 % for all three. One ncu launch (--set
full, --clock-control none) each; then 300 launches with nvidia-smi every 100 ms (samples with
the SM above 1000 MHz).

At the card's own clock:

| | 8 warps | 12 warps | 16 warps | champion |
|---|---|---|---|---|
| registers / thread | 234 | 146 | 90 | 21 |
| achieved warps / SM | 8.00 | 11.91 | 16.00 | 47.58 |
| issue slots busy | 66.22 % | 71.41 % | 63.59 % | 65.55 % |
| eligible warps / scheduler | 1.07 | 1.61 | 1.66 | 6.32 |
| top stalls (cycles a issued instruction) | not selected 0.618, short scoreboard 0.464, MIO throttle 0.455 | not selected 1.239, MIO throttle 0.683, barrier 0.421 | MIO throttle 1.773, not selected 1.619, short scoreboard 0.847 | not selected 8.643, dispatch 5.059, math pipe throttle 1.149 |
| ncu launch: SM clock | 2.67 GHz | 2.17 GHz | 2.67 GHz | 2.91 GHz |
| ncu launch: elapsed cycles | 159,522,186 | 149,459,732 | 174,889,196 | 366,127,480 |
| ncu launch: duration | 59.48 ms | 68.62 ms | 65.15 ms | 125.68 ms |
| ncu launch: teraflops | 18.4854 | 16.0232 | 16.8766 | 17.4970 |
| sustained: SM clock median (min-max) | 2430 (2385-2925) MHz | 1980 (1950-2925) MHz | 2460 (2430-2925) MHz | 2865 (2865-2925) MHz |
| sustained: power.draw mean / instant max | 178.90 / 194.10 W | 183.25 / 194.35 W | 182.52 / 193.36 W | 154.92 / 168.54 W |
| sustained: samples with SW power cap (0x4 or 0x24) | 186 of 200 | 204 of 217 | 200 of 207 | 0 of 362 |
| sustained: temperature max | 78 C | 78 C | 79 C | 76 C |

With the clock locked at 2200 MHz (nvidia-smi -lgc 2200,2200; reset with -rgc after):

| | 8 warps | 12 warps | 16 warps | champion |
|---|---|---|---|---|
| ncu launch: SM clock | 2.20 GHz | 2.20 GHz | 2.20 GHz | 2.20 GHz |
| ncu launch: elapsed cycles | 159,069,579 | 149,009,018 | 174,742,106 | 365,330,288 |
| ncu launch: duration | 72.14 ms | 67.58 ms | 79.25 ms | 165.68 ms |
| ncu launch: teraflops | 15.2414 | 16.2698 | 13.8740 | 13.2727 |
| sustained: SM clock median (min-max) | 2205 (2205-2205) MHz | 1980 (1950-2205) MHz | 2205 (2205-2205) MHz | 2205 (2205-2205) MHz |
| sustained: power.draw mean / instant max | 155.53 / 176.84 W | 174.01 / 194.11 W | 153.05 / 173.16 W | 82.86 / 86.78 W |
| sustained: samples with SW power cap | 0 of 229 | 204 of 229 | 0 of 247 | 0 of 476 |

The 12-warp kernel did not hold 2200 MHz in its sustained run (power cap). The sustained runs
are not timed (ncuhost measures no speed); their teraflops are not known.

## 4 warps an SM (2026-11-28, commit `cdcdfdf`, report `logs/ncu/ncu-20261128-221729.ncu-rep`)

The 12-warp kernel (8 x 16 threads, tile 8 x 8, block tile 128 x 64, two fragment sets, 146
registers) with the shared-memory carveout asked at 32 % (configuration 32.77 KB: one block an
SM by shared memory). RIGHT against the processor. One ncu launch, --set full, the card's own
clock: achieved warps / SM 3.99 (theoretical 8.33 %); SM 2.69 GHz; 182,394,755 cycles; 67.57 ms;
16.2722 teraflops (55.82 % of 29.15); issue slots busy 58.53 %; warp cycles per issued
instruction 1.70; eligible warps / scheduler 0.59; no eligible 41.27 %; compute (SM) throughput
58.37 %; DRAM throughput 21.97 %. (A first launch, `ncu-20261128-221655`, ran the 8-warp kernel
by mistake: the script's arguments were split; it is not this measurement.)

## Fix 12, one lap a tile (2026-11-28, commit `4cb7089`, logs `logs/ncu/occ-20261128-222329/`)

The CCommander with `--unroll` (1396 instructions, 234 registers, 8 warps an SM). RIGHT against
the processor. One ncu launch (--set full, the card's own clock): SM 2.62 GHz, 152,027,293
cycles, 57.90 ms, 18.9898 teraflops (65.15 % of 29.15; the champion 18.4296: +0.5602); issue
slots busy 68.71 %; eligible warps / scheduler 1.12 (smsp__warps_eligible 1.118512), issued
0.69 a cycle; no eligible 31.29 %. Cycles between issues 2.910: selected 1.000, not selected
0.628, short scoreboard 0.446, MIO throttle 0.424, dispatch 0.131, barrier 0.084, long scoreboard
0.081, wait 0.043. Shared bank conflicts 0; no local loads or stores. 300 launches with
nvidia-smi: SM median 2340 MHz (2295-2925), power.draw mean 175.57 W, instant max 192.36 W, 77 C,
SW power cap in 167 of 180 samples.

## Fix 13, the short-scoreboard waits gone (2026-11-28, commit `67687b1`, logs `logs/ncu/occ-20261128-224134/`)

The CCommander with `--unroll --ssb`. RIGHT against the processor. One ncu launch (--set full,
the card's own clock): SM 2.48 GHz, 149,092,001 cycles (fix 12: 152,027,293), 59.89 ms,
18.3589 teraflops (62.98 % of 29.15; the champion 18.9898: -0.6309); issue slots busy 70.02 %;
eligible warps / scheduler 1.14 (1.140613), issued 0.70 a cycle; no eligible 29.99 %. Cycles
between issues 2.857: selected 1.000, not selected 0.629, short scoreboard 0.441, MIO throttle
0.423, dispatch 0.131, barrier 0.086, LG throttle 0.050, wait 0.042, long scoreboard 0.002.
Shared bank conflicts 0; no local loads or stores. 300 launches with nvidia-smi: SM median
2295 MHz (2250-2925), power.draw mean 176.66 W, instant max 192.31 W, 77 C, SW power cap in 182
of 199 samples.

## Fixes 12-15 side by side, and why the teraflops fell (2026-11-28, commit `aaeea17`, logs `logs/ncu/occ-20261128-231704/`)

fix12 = `--unroll` (the champion), fix13 = `--unroll --ssb`, fix14 = `+ --spread`, fix15 =
`+ --early`. All RIGHT against the processor. Per kernel: one ncu launch (--set full,
--clock-control none), then 300 launches timed one by one with GPU events (ncuhost) while
nvidia-smi samples every 100 ms (samples with the SM above 1000 MHz). Not bench_stable.

At the card's own clock:

| | fix12 | fix13 | fix14 | fix15 |
|---|---|---|---|---|
| ncu: elapsed cycles | 152,023,283 | 149,050,897 | 140,425,088 | 135,000,309 |
| ncu: SM clock | 2.60 GHz | 2.42 GHz | 2.33 GHz | 2.24 GHz |
| ncu: duration / teraflops | 58.08 ms / 18.9310 | 61.43 ms / 17.8986 | 60.08 ms / 18.3008 | 60.07 ms / 18.3038 |
| ncu: eligible warps / scheduler | 1.118 | 1.141 | 0.957 | 0.999 |
| ncu: issue slots busy | 68.69 % | 70.04 % | 74.43 % | 77.30 % |
| ncu: cycles between issues | 2.911 | 2.856 | 2.686 | 2.589 |
| short scoreboard | 0.446 | 0.441 | 1.003 | 0.930 |
| MIO throttle | 0.424 | 0.423 | 0.104 | 0.105 |
| long scoreboard | 0.081 | 0.002 | 0.002 | 0.002 |
| not selected | 0.628 | 0.629 | 0.285 | 0.293 |
| 300 launches: median time / teraflops | 66.5600 ms / 16.5191 | 66.8703 ms / 16.4425 | 67.4355 ms / 16.3046 | 67.3618 ms / 16.3225 |
| 300 launches: SM clock median (min-max) | 2340 (2310-2895) | 2265 (2220-2925) | 2115 (2070-2925) | 2010 (1980-2925) MHz |
| 300 launches: power.draw mean / instant max | 180.6 / 197.4 W | 179.6 / 192.6 W | 177.5 / 192.2 W | 177.8 / 192.3 W |
| 300 launches: samples with SW power cap | 186 of 198 | 186 of 197 | 186 of 200 | 186 of 199 |

Locked at 2200 MHz (nvidia-smi -lgc 2200,2200, reset with -rgc after):

| | fix12 | fix13 | fix14 | fix15 |
|---|---|---|---|---|
| ncu: elapsed cycles | 151,715,226 | 148,874,312 | 140,127,603 | 134,987,853 |
| ncu: SM clock / duration / teraflops | 2.20 GHz / 68.81 ms / 15.9790 | 2.20 / 67.52 / 16.2842 | 2.17 / 64.61 / 17.0177 | 2.16 / 62.54 / 17.5809 |
| 300 launches: median time / teraflops | 70.4297 ms / 15.6115 | 68.5138 ms / 16.0480 | 67.1386 ms / 16.3768 | 66.8989 ms / 16.4354 |
| 300 launches: SM clock median (min-max) | 2205 (2205-2205) | 2205 (2205-2205) | 2115 (2070-2205) | 2025 (1980-2205) MHz |
| 300 launches: power.draw mean / instant max | 161.6 / 184.1 W | 167.4 / 189.0 W | 168.6 / 192.6 W | 168.4 / 192.0 W |
| 300 launches: samples with SW power cap | 0 of 220 | 0 of 211 | 182 of 211 | 181 of 211 |

Measured: every fix took cycles off (152.0 M -> 135.0 M, -11.2 %), and at the same clock drew more
power (fix12 161.6 W, fix13 167.4 W at 2200 MHz; fix14 and fix15 reach the power cap even locked
at 2200 and fall to 2115 and 2025 MHz). At the card's own clock all four sit at the power cap
(186 samples of about 200) at about 178-181 W, and the SM clock falls as the cycles fall
(2340 -> 2010 MHz): the 300-launch teraflops stay within 16.30-16.52, fix12 the highest.

### Fixes 13-15 again at the card's own clock (2026-11-29)

Run at commit 863a724 (kernels unchanged since aaeea17); `scripts/occupancy.ps1 -Variants "fix13=--unroll --ssb;fix14=--unroll --ssb --spread;fix15=--unroll --ssb --spread --early" -Clocks own -NoChampion`; logs `logs/ncu/occ-20261129-124618/`. No clock lock, power limit unchanged at 200 W. All RIGHT (64 of 64 words bit for bit the processor's).

| | fix13 | fix14 | fix15 |
|---|---|---|---|
| ncu one launch: duration | 57.81 ms | 60.32 ms | 60.40 ms |
| ncu one launch: SM frequency | 2.56 GHz | 2.32 GHz | 2.23 GHz |
| ncu one launch: teraflops | 19.0194 | 18.2280 | 18.2038 |
| elapsed cycles | 149.1 M | 140.4 M | 135.0 M |
| 300 launches: median | 66.1760 ms | 67.0976 ms | 66.8754 ms |
| 300 launches: teraflops | 16.6150 | 16.3867 | 16.4412 |
| clock median (nvidia-smi) | 2280 MHz | 2115 MHz | 2025 MHz |
| average power | 184.2 W | 179.1 W | 176.8 W |
| power cap (0x4) samples | 182/189 | 182/197 | 186/199 |

fix13's one-launch 19.0194 is above the champion's 18.9898 (+0.0296), but the same kernel measured 17.8986 in the run of 2026-11-28 (occ-20261128-231704); the one-launch number moves with the clock the card happens to start at (2.56 GHz here). The champion line is not changed until the owner decides.

### Fixes 14 and 15 dropped; fix 13 kept (2026-11-29)

By the owner's word, only the fixes that helped stay. Fix 13 (`--ssb`) stays: in the run above it gave the most teraflops of the three, in one launch (19.0194 at 2.56 GHz, against the champion's 18.9898 at 2.62 GHz) and over 300 launches (16.6150). Fixes 14 (`--spread`) and 15 (`--early`) are gone from the code. They cut cycles, but they drew more power for each one, so the clock fell further: 16.3867 and 16.4412 over 300 launches, 18.2280 and 18.2038 in one launch. Their code is in commits 5a5c760 and aaeea17. Checked without the card: `vi0os cubin ccommander --unroll --ssb` and `--unroll` write the same bytes as before the removal, and all 483 tests pass (the two tests of fixes 14 and 15 are gone).

### Where the champion's time goes (fix 13, 2026-11-29)

From the saved report `logs/ncu/occ-20261129-124618/fix13-own.ncu-rep` (no new run): `ncu -i ... --page source --csv --print-source sass`, read by `tools/where.py` and `tools/lds.py`; output in `fix13-own-where.txt`. 3,670,005 warp samples.

- 99.1 % of the warp time is in the main loop. FFMA is 90.7 % of the executed instructions, LDS 5.7 %.
- Warp time: selected (issuing) 35.0 %, not selected 22.0 %, short scoreboard 15.4 %, MIO throttle 14.8 %, dispatch 4.6 %, barrier 3.0 %, lg 1.8 %, wait 1.5 %, no instruction 1.0 %. Issue slots busy 70.00 %.
- The short scoreboard sits on the first FFMA of each step (16 of them, about 1.3-1.8 % each), which waits for the step's LDS. The MIO throttle sits on the LDS.128s. The barrier wait sits on the IADD3 after the tile's BAR (3.19 %).
- Shared memory: A's LDS.128 take 2 wavefronts each, B's 4 (both at ncu's ideal); with the STS, 0.203 wavefronts per FFMA warp instruction. At 4 FFMA warp instructions and 1 wavefront a cycle an SM, shared memory needs 0.81 of the cycles the FFMAs need. B's loads are 62 % of the wavefronts.

### Fix 16, 8 x 4 lanes a warp (2026-11-29)

Commit 40b8a53, `vi0os cubin ccommander --unroll --ssb --lanes`; `scripts/occupancy.ps1 -Variants "fix16=--unroll --ssb --lanes" -Clocks own -NoChampion`; logs `logs/ncu/occ-20261129-131515/` (with `fix16-own-where.txt`). RIGHT (64 of 64 words bit for bit the processor's).

- ncu, one launch at the card's own clock: 58.05 ms at 2.55 GHz, 18.9408 teraflops (64.98 % of 29.15), -0.0786 on the champion's 19.0194. 149,160,692 cycles (fix 13: 149,080,458).
- 300 launches: median 65.8156 ms, 16.7060 teraflops; clock median 2295 MHz, 182.2 W, power cap in 177 of 191 samples.
- Shared memory unchanged: A's LDS.128 still 2 wavefronts each and B's still 4 (ncu's ideal too), 0.203 wavefronts per FFMA. Neither model of the card's 128-bit shared loads (half warps of distinct 16-byte pieces; or 8-lane phases with equal neighbours merged) holds: with 8 different 16-byte pieces of B a warp (128 bytes) the card still takes 4 wavefronts. Stalls as fix 13's (short scoreboard 0.441, MIO throttle 0.424).

### 16 warps an SM with fixes 12 and 13 (2026-11-29)

Commit f579937, `vi0os cubin ccommander --warps 16 --unroll --ssb` (tile 8 x 4, 32 x 16 threads, block tile 128 x 128, two fragment sets, 90 registers); `scripts/occupancy.ps1 -Variants "w16fix13=--warps 16 --unroll --ssb" -Clocks own -NoChampion`; logs `logs/ncu/occ-20261129-131934/`. RIGHT (64 of 64 words bit for bit the processor's).

- ncu, one launch at the card's own clock: 65.59 ms at 2.56 GHz, 16.7634 teraflops (57.51 % of 29.15), -2.2560 on the champion's 19.0194. 168,284,944 cycles (16 warps on 2026-11-28 without fixes 12 and 13: 174,889,196; the champion: 149,080,458).
- 16.00 warps an SM; issue slots busy 64.71 %; warp cycles per issued instruction 6.18; MIO throttle 1.926, not selected 1.593, short scoreboard 0.647.
- 300 launches: median 70.2054 ms, 15.6613 teraflops; clock median 2415 MHz, 180.4 W, power cap in 191 of 207 samples.

## Every Man's Rights, steps 1 and 2 (2026-11-29)

The CCommander with one producer warp (`vi0_arch::ccws`, commit 96e88db): 8 computing warps (16 x 16 threads, tile 8 x 8, block tile 128 x 128, one lap a tile, fix 13's pinned scoreboards, swirl, reuse, stay, banks, raster 8, weak stores) + 1 warp that copies A and B with LDGSTS into 4 shared buffers (74752 bytes, dynamic); 158 registers (the card refused 194 with CUDA error 701: 3 of 9 warps on one sub-partition, at most 168). Step 1 `--emr`: one whole-block barrier a tile; step 2 `--emr --named`: named barriers full (1) and empty (2). `scripts/occupancy.ps1 -Variants "emr1=--emr;emr2=--emr --named" -Clocks own -NoChampion -Launches 30`; logs `logs/ncu/occ-20261129-150024/`. Both RIGHT (64 of 64 words bit for bit the processor's).

| | step 1 (`--emr`) | step 2 (`--emr --named`) | champion (fix 13, 2026-11-29) |
|---|---|---|---|
| ncu one launch: duration | 60.89 ms | 61.22 ms | 57.81 ms |
| ncu one launch: SM clock | 2.18 GHz | 2.20 GHz | 2.56 GHz |
| ncu one launch: teraflops | 18.0573 (61.95 %) | 17.9600 (61.61 %) | 19.0194 |
| difference to the champion | -0.9621 | -1.0594 | |
| elapsed cycles | 133,280,714 | 135,269,374 | 149,080,458 |
| warps an SM | 8.99 | 8.99 | 8.00 |
| issue slots busy | 76.50 % | 75.54 % | 70.00 % |
| eligible warps a scheduler | 1.60 | 1.58 | 1.14 |
| barrier (cycles an issued instruction) | 0.181 | 0.201 | about 0.09 (3.0 % of 2.86) |
| short scoreboard | 0.113 | 0.108 | 0.441 |
| long scoreboard | 0.004 | 0.004 | |
| MIO throttle | 0.269 | 0.270 | 0.424 |
| 30 launches: median | 65.9958 ms, 16.6603 teraflops | 65.9927 ms, 16.6611 teraflops | (300 launches: 16.6150) |
| nvidia-smi over the 30 launches | 32 samples, clock median 2070 MHz, power cap in 23 | 35 samples, clock median 2055 MHz, power cap in 19 | |

The 30-launch runs last about 2 seconds, so nvidia-smi saw only 32 and 35 samples with the SM above 1000 MHz, ramp included; their mean power (119.2 W, 117.2 W) is not comparable with the 300-launch runs' and is not given as a number for the kernel. The champion's sustained number is from 300 launches, these from 30.

### Every Man's Rights, step 4: persistent blocks (2026-11-29)

Commit daa7985, `vi0os cubin ccommander --emr --persistent` (step 1's kernel; 46 blocks, one wave; thread 256 takes block tiles from a counter after C with ATOMG.INC, limit tiles + blocks - 1, so the counter wraps to 0 each launch); `scripts/occupancy.ps1 -Variants "emr4=--emr --persistent" -Clocks own -NoChampion -Launches 30`; logs `logs/ncu/occ-20261129-150843/` (with `emr4-own-where.txt`). RIGHT (64 of 64 words bit for bit the processor's, the checking launch; the 30 timed launches are not checked one by one).

- ncu, one launch at the card's own clock: 58.43 ms at 2.27 GHz, 18.8176 teraflops (64.55 % of 29.15), -0.2018 on the champion's 19.0194. 133,545,031 cycles (step 1: 133,280,714).
- 9.00 warps an SM; issue slots busy 76.43 %; eligible warps a scheduler 1.60; barrier 0.187, short scoreboard 0.112, long scoreboard 0.004, MIO throttle 0.268 (cycles an issued instruction).
- 30 launches: median 66.0480 ms, 16.6472 teraflops; 33 nvidia-smi samples, clock median 2055 MHz, power cap (0x4 or 0x24) in 29.
- Where the time goes (warp samples): the computing loop 91.0 %, the producer's loop 8.3 %. The barrier wait sits on the first LDS after each tile's BAR (6.53 % of all samples on that one instruction, 219,956 of them barrier).

### Every Man's Rights with mbarriers: the barrier wait fixed (2026-11-29)

Commit c5dd8ed, `vi0os cubin ccommander --emr --mbar` (step 1's kernel with a full and an empty mbarrier for each of the 4 buffers instead of the whole-block barrier: the producer's 32 lanes arrive at full with ARRIVES.LDGSTSBAR once their copies landed, lane 0 of each computing warp at empty with ATOMS.ARRIVE; waits poll the phase bit with LDS, as ptxas for sm_89). Before it: CUDA error 715 (illegal instruction) with ARRIVES.LDGSTSBAR [R21]; ptxas gives it only a uniform register or a constant, so the producer's loop is unrolled 4 times. `scripts/occupancy.ps1 -Variants "emrmbar=--emr --mbar" -Clocks own -NoChampion -Launches 30`; logs `logs/ncu/occ-20261129-155322/`. RIGHT (64 of 64 words bit for bit the processor's).

| | mbarriers (`--emr --mbar`) | step 1 (`--emr`) | champion |
|---|---|---|---|
| ncu one launch: duration | 62.27 ms | 60.89 ms | 57.81 ms |
| ncu one launch: SM clock | 2.09 GHz | 2.18 GHz | 2.56 GHz |
| ncu one launch: teraflops | 17.6572 (60.57 %) | 18.0573 | 19.0194 |
| difference to the champion | -1.3622 | -0.9621 | |
| elapsed cycles | 131,027,346 | 133,280,714 | 149,080,458 |
| issue slots busy | 79.62 % | 76.50 % | 70.00 % |
| eligible warps a scheduler | 1.64 | 1.60 | 1.14 |
| barrier | 0.0001 | 0.181 | |
| short scoreboard | 0.201 | 0.113 | 0.441 |
| wait | 0.087 | 0.041 | |
| MIO throttle | 0.213 | 0.269 | 0.424 |
| dispatch | 0.181 | 0.185 | |
| 30 launches: median | 67.9270 ms, 16.1867 teraflops | 65.9958 ms, 16.6603 teraflops | |
| nvidia-smi over the 30 launches | 33 samples, clock median 1935 MHz | 32 samples, 2070 MHz | |

The barrier wait is gone (0.181 to 0.0001) and the cycles fell 1.7 %, but the polls' LDS now wait on a short scoreboard (0.113 to 0.201) and the issue slots are busier (79.62 %), and the clock fell further at the power cap.

## The inner belt (2026-11-29)

No producer warp: the CCommander's 8 warps each copy their 4 chunks of tile t + 2 with LDGSTS among their FFMAs (one every 4 steps, after row 3) into 3 shared buffers; one barrier a tile (DEPBAR for tile t, then BAR.SYNC 0); the shared loads of step s + ahead issued in step s, right after its first FFMA or spread among its FFMAs (after rows 0, 2, 4, 6); 186 registers, 56064 bytes of shared memory (dynamic). Commit e48786f, `vi0os cubin ccommander --emr --belt [--ahead 2] [--spread]`; `scripts/occupancy.ps1 -Variants "belt1=--emr --belt;belt1s=--emr --belt --spread;belt2=--emr --belt --ahead 2;belt2s=--emr --belt --ahead 2 --spread" -Clocks own -NoChampion -Launches 30`; logs `logs/ncu/occ-20261129-160140/` (with `belt1-own-where.txt`, `belt1s-own-where.txt`). All RIGHT (64 of 64 words bit for bit the processor's).

| | ahead 1 | ahead 1, spread | ahead 2 | ahead 2, spread | champion (fix 13) |
|---|---|---|---|---|---|
| ncu one launch: duration | 56.30 ms | 57.35 ms | 58.74 ms | 57.86 ms | 57.81 ms |
| ncu one launch: SM clock | 2.27 GHz | 2.22 GHz | 2.20 GHz | 2.22 GHz | 2.56 GHz |
| ncu one launch: teraflops | **19.5295 (67.00 %)** | 19.1720 (65.77 %) | 18.7183 (64.21 %) | 19.0030 (65.19 %) | 19.0194 |
| difference to the champion | **+0.5101** | +0.1526 | -0.3011 | -0.0164 | |
| elapsed cycles | 128,106,160 | 127,932,453 | 130,179,332 | 129,138,140 | 149,080,458 |
| issue slots busy | 80.40 % | 80.47 % | 79.23 % | 79.69 % | 70.00 % |
| eligible warps a scheduler | 1.26 | 1.27 | 1.23 | 1.22 | 1.14 |
| short scoreboard | 0.531 | 0.551 | 0.532 | 0.594 | 0.441 |
| MIO throttle | 0.078 | 0.075 | 0.139 | 0.110 | 0.424 |
| barrier | 0.040 | 0.036 | 0.040 | 0.035 | |
| 30 launches: median | 65.6609 ms, 16.7453 | 65.3517 ms, 16.8245 | 65.6579 ms, 16.7461 | 65.6712 ms, 16.7427 | (300 launches: 16.6150) |
| nvidia-smi over the 30 launches: clock median | 1950 MHz (34 samples) | 2520 MHz (36) | 2010 MHz (33) | 1995 MHz (35) | |

Shared memory (ahead 1, from the source page): A's LDS.128 2.00 wavefronts each, B's 4.00, both at ncu's ideal (no conflicts); 0.188 wavefronts per FFMA. The short scoreboard sits on each step's first FFMA (step 0, after the tile's barrier: 3.75 % of all samples; step 1 2.83 %, step 2 2.70 %). The 30-launch runs are about 2 seconds; their nvidia-smi samples include the ramp, so no power is given for them.

### The inner belt: power baseline and the tile's start fixed (2026-11-29)

Commit 642c71c (the champion's kernel unchanged, byte for byte, from e48786f); `scripts/occupancy.ps1 -Variants "belt=--emr --belt;beltp=--emr --belt --prefetch" -Clocks own -NoChampion -Launches 300`; logs `logs/ncu/occ-20261129-160942/`. Both RIGHT (64 of 64 words bit for bit the processor's). Power limit 200 W (nvidia-smi power.limit, read 2026-11-29; not logged in this run). `--prefetch`: the barrier and DEPBAR moved into step 12 of the tile before, the next tile's first fragments loaded in steps 14 and 15, 4 buffers.

| | champion (`--emr --belt`) | `--emr --belt --prefetch` |
|---|---|---|
| ncu one launch: SM clock | 2.09 GHz | 2.10 GHz |
| ncu one launch: duration | 61.16 ms | 58.54 ms |
| ncu one launch: teraflops | 17.9776 (61.67 %) | 18.7822 (64.43 %) |
| elapsed cycles | 128,047,845 | 123,515,709 |
| issue slots busy | 80.43 % | 83.50 % |
| eligible warps a scheduler | 1.26 | 1.36 |
| short scoreboard | 0.531 | 0.370 |
| barrier | 0.040 | 0.059 |
| MIO throttle | 0.078 | 0.042 |
| 300 launches: median | 67.2266 ms, 16.3553 teraflops | 68.2762 ms, 16.1039 teraflops |
| nvidia-smi, 100 ms, samples with the SM above 1000 MHz | 196 | 200 |
| mean power.draw / instant max | 181.38 / 192.28 W | 181.58 / 195.18 W |
| SM clock median (min-max) | 1905 (1875-2925) MHz | 1815 (1785-2925) MHz |
| power cap (0x4) | 186 of 196 | 190 of 200 |
| teraflops per watt (300-launch median / mean power) | 0.0902 | 0.0887 |

The champion's own one-launch number in this run is 17.9776 at 2.09 GHz; on its first run it was 19.5295 at 2.27 GHz. The one-launch ncu number of the same kernel moves by 1.55 teraflops with the clock the card starts at, so it is not a stable measure between runs.

### Energy per FFMA: three variants of the inner belt (2026-11-29)

Commit a131ae7; `scripts/occupancy.ps1 -Variants "lf=--emr --belt --loads-first;r4=--emr --belt --raster 4;r16=--emr --belt --raster 16" -Clocks own -NoChampion -Launches 300`; logs `logs/ncu/occ-20261129-161635/`. All RIGHT (64 of 64 words bit for bit the processor's). The baseline is the champion's 300-launch run of 642c71c (same kernel). Teraflops per watt: 300-launch median teraflops / mean power.draw.

| | baseline (`--emr --belt`, raster 8) | `--loads-first` (1008 of 1024 FFMAs with a reuse, baseline 989) | `--raster 4` | `--raster 16` |
|---|---|---|---|---|
| 300 launches: teraflops (% of 29.15) | 16.3553 (56.11 %) | 16.2474 (55.74 %) | 16.2260 (55.66 %) | 15.7072 (53.88 %) |
| difference to the baseline | | -0.1079 | -0.1293 | -0.6481 |
| mean power.draw | 181.38 W | 179.20 W | 180.31 W | 180.19 W |
| SM clock median | 1905 MHz | 1935 MHz | 1890 MHz | 1830 MHz |
| power cap (0x4) samples | 186 of 196 | 182 of 198 | 186 of 197 | 195 of 208 |
| teraflops per watt | 0.0902 | 0.0907 | 0.0900 | 0.0872 |
| ncu one launch: teraflops (clock) | 17.9776 (2.09 GHz) | 18.0071 (2.13 GHz) | 18.5728 (2.16 GHz) | 17.0652 (1.99 GHz) |
| elapsed cycles | 128,047,845 | 130,618,925 | 127,981,785 | 128,356,643 |
| DRAM throughput | | 21.98 % | 21.69 % | 29.48 % |

None raised the 300-launch teraflops, so none is kept (the owner's rule): `--loads-first` and `--no-stay` are taken out again; `--raster N` stays as a setting (default 8, the champion's). `--loads-first` drew 2.2 W less and ran 30 MHz faster, but took 2.0 % more cycles. `--no-stay` was not run: without bit 109 nvdisasm shows no reuse flag on any FFMA (0 of 1024), as fix 5 found. Each variant ran once, so the run-to-run spread of the 300-launch number is not known; differences of about 0.1 teraflops may be within it.

## The inner belt, --banks (VO 20bde3c, 2026-11-29, logs/ncu/occ-20261129-181729)

`vi0os cubin ccommander --emr --belt --banks`: each step's rows start and end at columns
(kk + 2) % 4 and + 4 (FFMAs with a register bank conflict, counted from the formulas: 72 -> 16 by
register % 2, 36 -> 0 by % 4). RIGHT 64/64.

| | belt (occ-20261129-160942, 300 launches) | --banks |
|---|---|---|
| 300 launches, median | 16.3553 TFLOPS | 16.5216 TFLOPS |
| power / SM clock (smi samples > 100 W, mean) | 187.89 W / 1948 MHz | 193.40 W / 1945 MHz |
| ncu one launch: cycles | 128,047,845 (2.09 GHz, 61.16 ms) | 127,980,169 (2.09 GHz, 60.92 ms) |
| dispatch stall per issue | 0.137 (occ-20261129-160140) | 0.097 |
| short scoreboard per issue | 0.531 | 0.682 |
| not selected per issue | 0.571 | 0.456 |
| issue active | 80.48 % | 80.35 % |

(An earlier try, occ-20261129-181624, ran `--emr` alone: the arguments were cut at a space. Not a
result of --banks.)

## The inner belt, --banks --l2 (VO 4844c70, 2026-11-29, logs/ncu/occ-20261129-182946): THE CHAMPION

`vi0os cubin ccommander --emr --belt --banks --l2`: A's copies with L2 policy evict_last, B's
evict_first. RIGHT 64/64.

| | belt e48786f (occ-20261129-160140) | --banks (181729) | --banks --l2 |
|---|---|---|---|
| ncu one launch, card's own clock | 19.5295 TFLOPS, 2.27 GHz, 56.30 ms | 18.0485, 2.09 GHz, 60.92 ms | **19.8396**, 2.28 GHz, 55.42 ms |
| cycles | 128,106,160 | 127,980,169 | 127,187,587 |
| DRAM read | - | 6.256 GB | 5.574 GB |
| L2 hit rate | - | 89.26 % | 91.92 % |
| 300 launches, median | 16.3553 (160942) | 16.5216 | 16.8369 |
| power / SM clock (smi > 100 W, mean) | 187.89 W / 1948 MHz (160942) | 193.40 W / 1945 MHz | 187.64 W / 1967 MHz |

## Tile-shape sweep, first run (VO 07f76fe, 2026-11-29, logs/ncu/occ-20261129-183943)

30 launches each. The run STOPPED at s128x256x8: the ncu launch RIGHT, the sustained run's check WRONG (1 of 64: word 8191 0x4297928b, the processor's 0x429e3967). Measured before it (tools/sweep.py):

```
variant                  ok      TFLOPS  %peak   vs ch  clock    Mcyc regs   sh KB blk/SM spill DRAM GB  30-run      W   MHz   TF/W  top stalls
s128x256x8               RIGHT  20.0751  68.87 +0.2355   2.53   139.4  242    43.4      1 -   5.071 - - - -  not_selected 0.924, mio_throttle 0.318, dispatch_stall 0.123
s128x128x32              RIGHT  19.2626  66.08 -0.5770   2.11   120.8  194    99.8      1 -   5.311 17.9835  157.2  2131 0.1144  short_scoreboard 0.692, not_selected 0.426, dispatch_stall 0.107
s128x128x8               RIGHT  19.0425  65.33 -0.7971   2.45   142.6  186    31.1      1 -   4.842 16.8652  176.5  2256 0.0955  short_scoreboard 0.631, not_selected 0.538, mio_throttle 0.155
s128x128x16              RIGHT  18.2734  62.69 -1.5662   2.11   127.3  186    56.1      1 -   5.309 17.2683  166.1  2438 0.1039  short_scoreboard 0.658, not_selected 0.475, dispatch_stall 0.098
```

## The tile-shape sweep's race (2026-11-29, logs/race)

ncuhost --repeat-check 20 (each launch's whole C against the checking launch's): 128x256x8 t8x16
850461 differing words in 20 launches, 128x256x16 267712, 256x128x8 t16x8 28608, the champion 0.
The differing words: only B's last column quad (c 12..15 of 16, c 4..7 of 8), rows i 0..3 mostly
0, all lanes; 40 of 40 sampled explained by one b two steps old (the same register set), most in
step 0 of a tile. So the tile's first FFMA went before the last B loads of the tile's start had
landed: 12 (8 LDS.64 + 4 LDS.128) or 18 (16 LDS.64 + 2 LDS.128) shared loads on scoreboard 1; the
champion's 10 (8 + 2 LDS.128) never. Fix (ccshape): at most 10 loads on one scoreboard, more dealt
over SB1, SB2, SB4, SB5 at the tile's start and over sb(s), sb(s) + 3 in a step; the champion's
words unchanged.

The scoreboard spread alone did not fix it (logs/race2: 793755 / 255072 / 27296). An exact search
(the processor's FMA chain bit for bit) reproduced every sampled wrong word with step 0's b two
steps old. Experiments on 128x256x8, 10 repeats each (logs/race3): knob 0 381568 differing words;
knob 1 (B first at the tile's start) 0; knob 2 (a NOP waiting for the tile start's loads) 0;
knob 4 (a step's loads after row 0) 0; all three 0. Kept: knob 2's NOP whenever more than 10 loads
start a tile (the champion's 10 unchanged).

Repeat check of the 25 shapes (logs/race4, 5 repeats): 23 clean; 128x128x8 15360 and 64x256x16 w2x16
3072 differing words (10 loads at a tile's start, no NOP then). Those differ otherwise: all rows,
only B's last quad, only wx = 0; no single wrong term, no stale tile reproduces them bit for bit.
Knobs on both (logs/race5, 5 repeats): knob 0 8192 / 10202, knobs 1, 2, 4, 7 all 0. Now the NOP in
every ccshape kernel (knob 8: without, for the champion's words). The champion (ccws) unchanged: 0
in 20 repeats (logs/race).

## Tile-shape sweep, the whole run (VO 1292795, 2026-11-29, logs/ncu/occ-20261129-190525; repeat check logs/race6: all 25 shapes 0 differing words in 5 repeats)

30 launches each (about 2 s: the power and clock means rest on few samples). tools/sweep.py:

```
variant                  ok      TFLOPS  %peak   vs ch  clock    Mcyc regs   sh KB blk/SM spill DRAM GB  30-run      W   MHz   TF/W  top stalls
s128x256x8               RIGHT  20.0312  68.72 +0.1916   2.52   139.4  242    43.4      1 -   5.023 17.8389  180.4  2437 0.0989  not_selected 0.923, mio_throttle 0.317, dispatch_stall 0.123
s128x128x32              RIGHT  19.8075  67.95 -0.0321   2.16   120.8  194    99.8      1 -   5.719 17.9823  165.9  2398 0.1084  short_scoreboard 0.694, not_selected 0.424, dispatch_stall 0.107
s256x128x16              RIGHT  19.7505  67.75 -0.0891   2.41   134.8  250    86.8      1 -   7.674 17.9944  164.1  2482 0.1097  not_selected 0.947, mio_throttle 0.284, dispatch_stall 0.174
s128x128x16w4x8          RIGHT  19.6376  67.37 -0.2020   2.36   132.8  186    56.1      1 -   5.005 17.1563  179.3  2322 0.0957  short_scoreboard 0.710, not_selected 0.461, mio_throttle 0.149
s128x128x16              RIGHT  19.5226  66.97 -0.3170   2.25   127.1  186    56.1      1 -   5.293 17.2212  163.9  2456 0.1050  short_scoreboard 0.661, not_selected 0.471, dispatch_stall 0.097
s128x256x16w4x8          RIGHT  19.2897  66.17 -0.5499   2.33   133.2  250    80.6      1 -   4.893 18.0303  163.7  2538 0.1101  not_selected 0.928, mio_throttle 0.316, dispatch_stall 0.137
s128x256x16              RIGHT  19.2559  66.06 -0.5837   2.27   130.2  250    80.6      1 -   7.285 18.0537  167.2  2332 0.1080  not_selected 0.927, mio_throttle 0.279, dispatch_stall 0.137
s64x256x16               RIGHT  19.0227  65.26 -0.8169   2.18   127.1  194    65.3      1 -   8.178 16.5885  170.6  2198 0.0972  short_scoreboard 0.613, not_selected 0.510, dispatch_stall 0.099
s256x128x8               RIGHT  18.8628  64.71 -0.9768   2.53   148.5  250    49.5      1 -   6.211 17.4176  170.9  2448 0.1019  not_selected 0.942, mio_throttle 0.387, dispatch_stall 0.149
s256x128x16w4x8          RIGHT  18.6643  64.03 -1.1753   2.48   146.8  250    86.8      1 -   5.878 17.7059  172.1  2462 0.1029  not_selected 0.934, mio_throttle 0.517, dispatch_stall 0.171
s64x256x16w4x8           RIGHT  18.4513  63.30 -1.3883   2.21   132.6  194    65.3      1 -   8.120 16.5252  152.9  2349 0.1081  short_scoreboard 0.665, not_selected 0.497, mio_throttle 0.148
s128x128x8               RIGHT  17.8290  61.16 -2.0106   2.29   142.0  186    31.1      1 -   4.602 16.8462  173.9  2326 0.0969  short_scoreboard 0.633, not_selected 0.535, mio_throttle 0.154
s256x64x16               RIGHT  17.6458  60.53 -2.1938   2.19   137.3  194    74.5      1 -  11.080 15.6435  179.2  2115 0.0873  short_scoreboard 0.660, not_selected 0.501, mio_throttle 0.149
s128x256x16w8x4          RIGHT  17.6204  60.45 -2.2192   2.56   160.1  250    80.6      1 -   7.053 17.2201  181.1  2615 0.0951  not_selected 0.788, mio_throttle 0.732, short_scoreboard 0.355
s128x128x16w8x4          RIGHT  17.3015  59.35 -2.5381   2.59   165.1  186    56.1      1 -   5.358 16.6443  172.3  2608 0.0966  short_scoreboard 1.457, mio_throttle 0.340, not_selected 0.200
s64x256x16w2x16          RIGHT  17.2554  59.20 -2.5842   1.98   126.9  194    65.3      1 -   8.249 16.4586  171.5  2112 0.0960  short_scoreboard 0.613, not_selected 0.510, dispatch_stall 0.099
s64x256x8                RIGHT  17.2364  59.13 -2.6032   2.19   140.1  186    34.2      1 -   9.602 16.2030  161.0  2480 0.1006  short_scoreboard 0.599, not_selected 0.561, mio_throttle 0.153
s64x256x16w8x4           RIGHT  16.5290  56.70 -3.3106   2.48   165.4  194    65.3      1 -   8.980 16.1455  174.9  2552 0.0923  short_scoreboard 1.437, mio_throttle 0.357, not_selected 0.199
s256x64x16w8x4           RIGHT  15.7501  54.03 -4.0895   2.41   169.2  194    74.5      1 -  12.931 15.2800  161.1  2439 0.0949  short_scoreboard 1.436, mio_throttle 0.357, not_selected 0.200
s256x64x8                RIGHT  14.9818  51.40 -4.8578   2.52   185.1  186    43.4      1 -   8.249 14.5636  172.9  2388 0.0842  short_scoreboard 0.702, not_selected 0.537, mio_throttle 0.285
s256x128x16w8x4          RIGHT  13.7628  47.21 -6.0768   2.85   228.5  250    86.8      1 -   5.439 13.1051  176.9  2750 0.0741  mio_throttle 1.868, short_scoreboard 0.703, not_selected 0.626
s128x256x16w16x2         RIGHT  13.3177  45.69 -6.5219   2.76   228.5  250    80.6      1 -   6.066 13.1849  164.4  2767 0.0802  mio_throttle 1.471, short_scoreboard 1.057, not_selected 0.670
s128x128x16w16x2         RIGHT  12.8733  44.16 -6.9663   2.82   241.3  186    56.1      1 -   5.269 12.4564  176.3  2787 0.0707  short_scoreboard 2.593, mio_throttle 0.654, not_selected 0.194
s256x64x16w16x2          RIGHT  12.6004  43.23 -7.2392   2.76   241.8  194    74.5      1 -  12.783 12.1584  175.2  2722 0.0694  short_scoreboard 2.557, mio_throttle 0.685, not_selected 0.194
s256x128x16w16x2         RIGHT   7.9011  27.10 -11.9385   2.91   405.4  250    86.8      1 -   5.070  7.8729  160.6  2912 0.0490  mio_throttle 4.514, short_scoreboard 1.675, not_selected 0.465
```

THE CHAMPION: 128x256x8 t8x16 w2x16, 20.0312 TFLOPS (2.52 GHz, 139.4 M cycles; the champion before it 19.8396 at 2.28 GHz, 127.2 M cycles). Depth 32 fits only 128x128 (99840 bytes); 128x256x32, 256x128x32, 64x256x32, 256x64x32 do not fit 3 buffers in 99 KB.

## 2026-11-30: five fixes from the champion's ncu source page (ccshape da6620d, 128x256x8 t8x16)

Champion 20.0312. Same measurement (ncu, one launch, the card's own clock); logs/ncu/occ-20261130-151624.
All right against the CPU and 0 differing words in 5 repeats (logs/fix5). raster 6 was not built:
the raster must be a power of 2 (my mistake in the plan).

| variant | TFLOPS | % of 29.15 | vs champion | clock GHz | M cycles | DRAM GB | 30-run TF | W | MHz | TF/W | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|
| knob 32 (B rows unpadded) | 19.8360 | 68.05 | -0.1952 | 2.50 | 139.0 | 5.125 | 18.4014 | 163.3 | 2460 | 0.1127 | not_selected 0.923, mio_throttle 0.317, dispatch 0.123 |
| knob 16 (A rows unpadded) | 19.6236 | 67.32 | -0.4076 | 2.47 | 139.1 | 5.124 | 18.1981 | 168.3 | 2539 | 0.1081 | not_selected 0.923, mio_throttle 0.317, dispatch 0.123 |
| knob 64 (LDS among FFMAs) | 19.4880 | 66.85 | -0.5432 | 2.24 | 127.0 | 5.041 | 18.0007 | 166.0 | 2365 | 0.1085 | not_selected 0.913, short_scoreboard 0.131, mio_throttle 0.125 |
| knob 128 (STG.E.128) | 19.2492 | 66.03 | -0.7820 | 2.41 | 138.3 | 5.022 | 17.9567 | 180.7 | 2447 | 0.0994 | not_selected 0.924, mio_throttle 0.318, dispatch 0.123 |
| raster 4 | 19.0921 | 65.50 | -0.9391 | 2.40 | 138.9 | 5.992 | 17.9133 | 164.3 | 2544 | 0.1090 | not_selected 0.923, mio_throttle 0.317, dispatch 0.123 |

Copies per warp instruction (ncu source page): knob 32 B 10-11 -> 4.0 wavefronts, 24 -> 16.0
sectors (ideal); knob 16 A 24 -> 16.0 wavefronts, 24 -> 16.0 sectors. The champion: 139.4 M
cycles. None beats the champion; no champion change. 30-run means rest on about 2 s of samples.

## 2026-11-30: knob 96 (32 + 64) — NEW CHAMPION

ccshape da6620d (measured at 2cd384c), `vi0os cubin ccommander --shape 128x256x8 --thread 8x16 --knob 96`.
Right against the CPU, 0 differing words in 5 repeats (logs/fix6). logs/ncu/occ-20261130-151957.

| variant | TFLOPS | % of 29.15 | vs champion 20.0312 | clock GHz | M cycles | ncu Duration | DRAM GB | 30-run TF | W | MHz | TF/W | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knob 96 | 21.1120 | 72.43 | +1.0808 | 2.43 | 127.3 | 52.08 ms | 5.055 | 18.4889 | 164.3 | 2298 | 0.1125 | not_selected 0.913, short_scoreboard 0.131, mio_throttle 0.125 |

Champion line updated in both CLAUDE.md files.

## 2026-11-30: knob 240 (16 + 32 + 64 + 128) — NEW CHAMPION

ccshape da6620d (measured at 9161936), `vi0os cubin ccommander --shape 128x256x8 --thread 8x16 --knob 240`.
Right against the CPU, 0 differing words in 5 repeats (logs/fix7). logs/ncu/occ-20261130-152342.

| variant | TFLOPS | % of 29.15 | vs champion 21.1120 | clock GHz | M cycles | ncu Duration | sh KB | DRAM GB | 30-run TF | W | MHz | TF/W | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knob 240 | 21.5042 | 73.77 | +0.3922 | 2.45 | 126.3 | 51.13 ms | 36.9 | 4.930 | 19.0572 | 161.5 | 2556 | 0.1180 | not_selected 0.912, short_scoreboard 0.131, mio_throttle 0.125 |

Champion line updated in both CLAUDE.md files.

## 2026-11-30: five more fixes (ccshape 1d4a877) — NEW CHAMPION 128x256x16 knob 240

Champion was 21.5042 (128x256x8 knob 240). Same measurement; logs/ncu/occ-20261130-154105.
All right against the CPU, 0 differing words in 5 repeats (logs/fix8).

| variant | TFLOPS | % of 29.15 | vs 21.5042 | clock GHz | M cycles | ncu Duration | regs | sh KB | DRAM GB | 30-run TF | W | MHz | TF/W | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128x256x16 knob 240 | 22.0476 | 75.63 | +0.5434 | 2.36 | 118.4 | 49.87 ms | 250 | 73.7 | 5.061 | 19.3175 | 173.1 | 2328 | 0.1116 | not_selected 0.938, dispatch 0.141, short_scoreboard 0.076 |
| knob 1264 (240 + three tiles a pass) | 21.5084 | 73.79 | +0.0042 | 2.41 | 124.1 | 51.12 ms | 242 | 36.9 | 4.714 | 18.9838 | 166.9 | 2303 | 0.1137 | not_selected 0.915, short_scoreboard 0.133, dispatch 0.125 |
| knob 752 (240 + reuse over a load) | 21.4455 | 73.57 | -0.0587 | 2.44 | 126.0 | 51.27 ms | 242 | 36.9 | 5.039 | 19.1166 | 165.1 | 2542 | 0.1158 | not_selected 0.911, short_scoreboard 0.132, mio_throttle 0.125 |
| knob 2288 (240 + a by LDS.128) | 20.6481 | 70.83 | -0.8561 | 2.28 | 121.8 | 53.25 ms | 250 | 36.9 | 4.784 | 19.1586 | 158.8 | 2492 | 0.1206 | not_selected 0.895, short_scoreboard 0.155, mio_throttle 0.109 |
| knob 4080 (all) | 20.5978 | 70.66 | -0.9064 | 2.11 | 113.1 | 53.38 ms | 250 | 36.9 | 7.246 | 18.8624 | 176.8 | 2279 | 0.1067 | not_selected 0.908, dispatch 0.101, mio_throttle 0.054 |
| knob 496 (240 + next tile's loads in the last step) | 19.7896 | 67.89 | -1.7146 | 2.12 | 118.3 | 55.56 ms | 242 | 36.9 | 7.367 | 18.5916 | 177.3 | 2300 | 0.1048 | not_selected 0.912, dispatch 0.144, no_instruction 0.064 |

Knob 496 and 4080 read 7.4 / 7.2 GB from DRAM (5.0 without knob 256); why is not known.
Champion line updated in both CLAUDE.md files.

## 2026-11-30: depth 16 with knobs 256 / 512 / 1024 on top of 240 (ccshape a1dd2e0)

Champion 22.0476 (128x256x16 knob 240). Same measurement; logs/ncu/occ-20261130-154511.
All right against the CPU, 0 differing words in 5 repeats (logs/fix9). None beats the champion.

| knob | TFLOPS | % of 29.15 | vs 22.0476 | clock GHz | M cycles | ncu Duration | DRAM GB | 30-run TF | W | MHz | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1264 (+1024) | 21.4706 | 73.66 | -0.5770 | 2.32 | 119.8 | 51.21 ms | 6.533 | 18.9556 | 162.0 | 2275 | not_selected 0.796, no_instruction 0.213, dispatch 0.129 |
| 752 (+512) | 21.4665 | 73.64 | -0.5811 | 2.29 | 117.9 | 51.22 ms | 5.011 | 19.2745 | 175.5 | 2351 | not_selected 0.936, dispatch 0.135, short_scoreboard 0.077 |
| 1008 (+256 +512) | 21.2630 | 72.94 | -0.7846 | 2.22 | 115.4 | 51.71 ms | 9.176 | 18.9446 | 177.5 | 2154 | not_selected 0.916, dispatch 0.142, no_instruction 0.070 |
| 496 (+256) | 21.1445 | 72.54 | -0.9031 | 2.21 | 115.4 | 52.00 ms | 8.988 | 18.8727 | 156.0 | 2231 | not_selected 0.918, dispatch 0.149, no_instruction 0.068 |
| 1776 (+512 +1024) | 21.1363 | 72.51 | -0.9113 | 2.29 | 119.8 | 52.02 ms | 7.784 | 18.8594 | 176.7 | 2336 | not_selected 0.786, no_instruction 0.226, dispatch 0.123 |
| 2032 (+256 +512 +1024) | 19.6201 | 67.31 | -2.4275 | 2.06 | 115.7 | 56.04 ms | 10.420 | 18.2203 | 170.7 | 2274 | not_selected 0.770, no_instruction 0.265, dispatch 0.127 |
| 1520 (+256 +1024) | 19.5330 | 67.01 | -2.5146 | 2.05 | 115.9 | 56.29 ms | 10.812 | 18.2212 | 167.4 | 2283 | not_selected 0.773, no_instruction 0.263, dispatch 0.133 |

With 1024 at depth 16 the no_instruction stall rose to 0.21-0.27 (the code three times as long).
With 256 the DRAM read rose to 9.0-10.8 GB (5.0 without); why is not known.

The champion 128x256x16 knob 240 is named BANANADIAL (owner, 2026-11-30): `vi0os cubin ccommander --bananadial`, ccshape::Shape::BANANADIAL; the same cubin byte for byte as the spelled-out flags.

## 2026-11-30: the clock knobs on BANANADIAL (ccshape 9fb51db) — NEW CHAMPION knob 16624 (by +0.0443)

Champion was 22.0476 (BANANADIAL). Same measurement; logs/ncu/occ-20261130-155740.
All right against the CPU, 0 differing words in 5 repeats (logs/fix10). All 128x256x16 t8x16.

| variant | TFLOPS | % of 29.15 | vs 22.0476 | clock GHz | M cycles | ncu Duration | DRAM GB | L2 hit % | 30-run TF | W | MHz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16624 (240 + A evict_last 0.75) | 22.0919 | 75.79 | +0.0443 | 2.36 | 118.3 | 49.77 ms | 4.933 | 84.32 | 19.3192 | 172.5 | 2358 |
| 4592 (240 + 256 + B evict_normal) | 21.8808 | 75.06 | -0.1668 | 2.29 | 115.6 | 50.25 ms | 4.742 | 84.07 | 19.1442 | 152.6 | 2244 |
| 4336 (240 + B evict_normal) | 21.6909 | 74.41 | -0.3567 | 2.32 | 118.1 | 50.69 ms | 4.346 | 84.13 | 19.3209 | 178.8 | 2305 |
| 240 raster 16 | 21.2589 | 72.93 | -0.7887 | 2.27 | 118.4 | 51.72 ms | 7.068 | 81.30 | 18.9945 | 179.6 | 2331 |
| 28912 (240 + all three) | 20.9750 | 71.96 | -1.0726 | 2.24 | 117.9 | 52.42 ms | 4.144 | 84.13 | 19.3227 | 177.5 | 2204 |
| 8432 (240 + C stores evict-first) | 20.9511 | 71.87 | -1.0965 | 2.24 | 118.0 | 52.48 ms | 4.904 | 84.51 | 19.3223 | 157.1 | 2331 |

The champion's margin, +0.0443, is 0.1 M cycles (118.3 against 118.4) at the same clock: inside
the launch-to-launch spread. B evict_normal cut DRAM (5.061 -> 4.346 GB; with knob 256 8.988 ->
4.742 GB), but no clock rose above BANANADIAL's 2.36 GHz: the fit's DRAM term did not show here.
Champion line updated in both CLAUDE.md files (rule 7).

## 2026-11-30: combinations around 16624 (ccshape 2ef5f4b) — NEW CHAMPION knob 20976

Champion was 22.0919 (16624). Same measurement; logs/ncu/occ-20261130-160115.
All right against the CPU, 0 differing words in 5 repeats (logs/fix11). All 128x256x16 t8x16.

| knob | TFLOPS | % of 29.15 | vs 22.0919 | clock GHz | M cycles | ncu Duration | DRAM GB | 30-run TF | W | MHz |
|---|---|---|---|---|---|---|---|---|---|---|
| 20976 (16624 + 256 + 4096) | 22.2438 | 76.31 | +0.1519 | 2.32 | 115.3 | 49.43 ms | 4.422 | 19.1757 | 157.3 | 2258 |
| 24816 (16624 + 8192) | 22.0431 | 75.62 | -0.0488 | 2.36 | 118.2 | 49.88 ms | 4.823 | 19.3175 | 160.1 | 2454 |
| 20720 (16624 + 4096) | 21.7209 | 74.51 | -0.3710 | 2.32 | 118.1 | 50.62 ms | 4.331 | 19.3178 | 161.5 | 2247 |
| 29168 (16624 + 256 + 4096 + 8192) | 21.2056 | 72.75 | -0.8863 | 2.22 | 115.5 | 51.85 ms | 4.541 | 19.0850 | 158.6 | 2350 |

20976's gain is in cycles (115.3 against 118.3 M), not in the clock.

### What sets the clock (telemetry of the sustained runs, 1817 samples under load; nvidia-smi -q)

- Power limit 200 W (default and current; max 216 W), max SM clock 3105 MHz, target 84 C.
- Under load the reason is 0x4 (SW power cap) in 984 samples: 2245 MHz mean at 71 C, instant
  power 181 W mean; 189-193 W instant at 65-80 C, clock 2159-2305 MHz. No HW slowdown, no SW
  thermal slowdown at load (0x24 samples are at 44 W, in the ramps).
- One-launch clock spread at the same work: 10 launches with 117.9-118.4 M cycles gave 2.12-2.36
  GHz, mean 2.288, sd 0.075. A kernel change worth less than about 0.1 GHz is not visible in one
  launch.

## 2026-11-30: cuBLAS SGEMM, the same measurement

`tools/cublashost` (cuBLAS 12.4, CUBLAS_DEFAULT_MATH, row-major C = A B as sgemm(N, N) on B, A;
ncuhost's inputs and 64 checked words; launch 2 profiled), ncu --set full --clock-control none;
logs/ncu/cublas-20261130-161220. Right: 64 of 64 words within 1e-4 of the exact sum (largest
error 1.180e-7 of sum |a b|; not bit for bit, cuBLAS sums in its own order).

| kernel | TFLOPS | % of 29.15 | vs champion 22.2438 | clock GHz | M cycles | ncu Duration | regs | sh KB | DRAM read GB | L2 hit % |
|---|---|---|---|---|---|---|---|---|---|---|
| cutlass_80_simt_sgemm_256x128_8x4_nn_align1 (cuBLAS) | 19.2493 | 66.03 | -2.9945 | 2.14 | 122.7 | 57.12 ms | 202 | 49.2 | 14.762 | 57.53 |

FP32 SIMT: tensor (HMMA) pipe 0 %. Grid 2048 x 256 threads, 1 block an SM (16.67 % occupancy).

## 2026-11-30: clock fixes 1-3 on the champion 20976 (ccshape eb2a50e)

Champion 22.2438. Same measurement; logs/ncu/occ-20261130-162547. All right against the CPU,
0 differing words in 5 repeats (logs/fix12). Power and clock under load: the sustained run's
samples above 150 W.

| variant | TFLOPS | % of 29.15 | vs 22.2438 | ncu clock GHz | M cycles | DRAM GB | L2 hit % | load power W (mean / max) | load clock MHz |
|---|---|---|---|---|---|---|---|---|---|
| champion 20976 (occ-20261130-160115) | 22.2438 | 76.31 | 0 | 2.32 | 115.3 | 4.422 | 84.06 | 192.6 / 194.1 | 2025 |
| 1: 20976 + L2 set-aside max | 22.0255 | 75.56 | -0.2183 | 2.30 | 115.6 | 4.891 | 85.33 | 189.8 / 190.7 | 2005 |
| 2: 53744 (+ two halves) | 21.9376 | 75.26 | -0.3062 | 2.29 | 115.7 | 4.781 | 84.06 | 192.6 / 193.2 | 2008 |
| 3: 21488 (+ reuse over a load) | 21.9595 | 75.33 | -0.2843 | 2.29 | 115.5 | 4.752 | 83.98 | 194.2 / 199.5 | 1992 |
| 54256 + set-aside max (all) | 21.9858 | 75.42 | -0.2580 | 2.29 | 115.5 | 4.787 | 85.29 | 189.3 / 190.3 | 2020 |

The default persisting set-aside is 7077888 bytes. No clock moved beyond the one-launch spread
(sd 0.075 GHz).

CORRECTION (2026-11-30, found after the swizzle run): vi0os.exe was last built at 15:55, before
knob 32768 (16:25) and knob 65536 (16:33). The rows "2: 53744" and "54256 + set-aside" above are
NOT measurements of knob 32768: their cubins were 20976's and 21488's (the knob bit was unknown to
the old binary and ignored). The earlier line "the halves left no_instruction at 0.068 (the
loop-size reason is disproven)" was wrong and is withdrawn. Rows 1 and 3 are valid.

## 2026-11-30: lighter fix 4, warp 4x8 on the champion 20976 (ccshape db11c5e)

logs/ncu/occ-20261130-162958; right, 0 differing words in 5 repeats (logs/fix13).

| variant | TFLOPS | % of 29.15 | vs 22.2438 | ncu clock GHz | M cycles | ncu Duration | DRAM GB | load power W (mean / max) | load clock MHz |
|---|---|---|---|---|---|---|---|---|---|
| 20976 warp 4x8 | 21.8417 | 74.93 | -0.4021 | 2.33 | 118.3 | 50.34 ms | 5.042 | 187.2 / 190.1 | 2048 |

ncu: shared loads 1611005952 bank conflicts, 1141112832 excessive wavefronts (25 %): A's rows 8
apart are 128 words apart, the same banks, as computed before the run. Against the champion's
192.6 W / 2025 MHz under load: 5.4 W less, 23 MHz more, one run each.

## 2026-11-30: lighter fix 5, the swizzle (knob 86512): first run NOT VALID

logs/ncu/occ-20261130-163421 measured a stale vi0os.exe (built 15:55): its cubin was byte for
byte 20976 warp 4x8's (the same 1611005952 shared conflicts). Not a measurement of knob 65536.

## 2026-11-30: the rerun with a rebuilt vi0os.exe (checked: knob 32768 changes the cubin)

logs/ncu/occ-20261130-163658; all right, 0 differing words in 5 repeats (logs/fix15).

| variant | TFLOPS | % of 29.15 | vs 22.2438 | ncu clock GHz | M cycles | ncu Duration | DRAM GB | excess shared wavefronts | load power W (mean / max) | load clock MHz |
|---|---|---|---|---|---|---|---|---|---|---|
| 86512 (20976 + warp 4x8 + swizzle) | 22.1052 | 75.83 | -0.1386 | 2.32 | 116.1 | 49.74 ms | 4.644 | 2 % | 192.2 / 192.5 | 2012 |
| 53744 (20976 + halves) | 20.8201 | 71.42 | -1.4237 | 2.20 | 116.8 | 52.81 ms | 4.245 | 2 % | 192.8 / 193.2 | 2019 |
| 54256 + set-aside max | 20.9351 | 71.82 | -1.3087 | 2.21 | 116.5 | 52.52 ms | 4.479 | 2 % | 189.5 / 190.4 | 2027 |

The swizzle removed warp 4x8's conflicts (25 % -> 2 % excess). The halves: no_instruction 0.083
(0.068 without). Under load every variant of the day stays at 189-194 W and 1992-2048 MHz.

## 2026-11-30: third round (ccshape 1abec4c, vi0os rebuilt and checked)

logs/ncu/occ-20261130-165752; logs/ncu/probe-20261130-165833; logs/fix16.

| variant | TFLOPS | % of 29.15 | vs 22.2438 | ncu clock GHz | M cycles | ncu Duration | DRAM GB | load power W (mean / max) | load clock MHz |
|---|---|---|---|---|---|---|---|---|---|
| 1: 152048 (20976 + 4 buffers) | 21.9727 | 75.38 | -0.2711 | 2.28 | 114.9 | 50.04 ms | 4.815 | 193.0 / 193.9 | 2003 |
| 4: 128x256x8 knob 20976 | 20.7064 | 71.03 | -1.5374 | 2.22 | 118.6 | 53.10 ms | 4.505 | 190.9 / 191.9 | 2169 |

Both right, 0 differing words in 5 repeats. 2: knob 414192 (the split barrier, mbarriers) STOPPED
on the card at its checking launch: CUDA error 715, ILLEGAL_INSTRUCTION (no TDR); one of the
never-run mbarrier encodings is not legal on the card. Not measured.

3: the bank probes (64 FFMAs on 16 chains a round, 1024 rounds, every thread right):

| probe | a reuse | a, b, c banks (reg % 4) | dispatch (cycles a issue) | issue active | M cycles |
|---|---|---|---|---|---|
| 0 | kept | 2, 0, 1 | 0.706 | 51.9 % | 1532.1 |
| 1 | kept | 2, 0, 2 | 2.563 | 34.0 % | 2340.4 |
| 2 | kept | 2, 0, 0 | 2.563 | 34.0 % | 2340.4 |
| 3 | none | 2, 0, 1 | 0.706 | 51.9 % | 1532.1 |
| 4 | none | 0, 0, 0 | 2.563 | 34.0 % | 2340.4 |
| 5 | none | 1, 3, 1 | 2.552 | 34.1 % | 2329.8 |

Measured rule: the stall comes when b and c have the same parity (reg % 2); % 4 adds nothing
(1 = 2), a's bank and its reuse change nothing here (0 = 3). The champion's code has 0 of 2048
FFMAs with b and c of the same parity (tests/ccshape_bc.rs): its dispatch stall (0.149) is not
this conflict.

## 2026-11-30: the split barrier after the ARRIVES fix (ccshape 7ae2054)

logs/ncu/occ-20261130-170853; right, 0 differing words in 5 repeats (logs/fix17). The first run
of mbarriers (ARRIVES.LDGSTSBAR, ATOMS.ARRIVE, polls) on the card.

| variant | TFLOPS | % of 29.15 | vs 22.2438 | ncu clock GHz | M cycles | ncu Duration | DRAM GB | load power W (mean / max) | load clock MHz |
|---|---|---|---|---|---|---|---|---|---|
| 414192 (20976 + 4 buffers + split barrier) | 20.8280 | 71.45 | -1.4158 | 2.23 | 118.2 | 52.79 ms | 4.316 | 195.1 / 202.4 | 2008 |

Top stalls: not_selected 0.916, dispatch 0.144, wait 0.057 (the polls' loop).

## 2026-11-30: the split barrier, overhead cut (ccshape d5a4651)

logs/ncu/occ-20261130-171304; right, 0 differing words in 5 repeats (logs/fix18).

| variant | TFLOPS | % of 29.15 | vs 22.2438 | ncu clock GHz | M cycles | ncu Duration | DRAM GB | load power W (mean / max) | load clock MHz |
|---|---|---|---|---|---|---|---|---|---|
| 414192 (two full mbarriers, one pad block) | 21.4204 | 73.48 | -0.8234 | 2.25 | 115.6 | 51.33 ms | 4.149 | 190.7 / 192.3 | 1985 |

Cycles 118.2 -> 115.6 M (the champion 115.3); top stalls not_selected 0.931, dispatch 0.146, wait 0.048.

## 2026-11-30: round 2 of the big fixes (ccshape / bankprobe 8784865)

logs/ncu/occ-20261130-172249, logs/ncu/probe-20261130-172308; everything right (logs/fix19).

| variant | TFLOPS | % of 29.15 | vs 22.2438 | ncu clock GHz | M cycles | ncu Duration | DRAM GB | load power W (mean / max) | load clock MHz | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|
| 23024 (20976 + a by LDS.128, half pointers) | 21.5760 | 74.02 | -0.6678 | 2.26 | 115.8 | 50.96 ms | 5.309 | 192.6 / 192.9 | 2031 | not_selected 0.869, dispatch 0.127, no_instruction 0.116 |

Bank probes (1 launch each, ~2.90 GHz):

| probe | dispatch | no_instruction | issue active | M cycles |
|---|---|---|---|---|
| 0 (b, c fixed banks, 64 FFMAs a round) | 0.705 | 0.029 | 51.9 % | 1532.1 |
| 6 (consecutive FFMAs swap b's and c's % 2 banks) | 0.706 | 0.029 | 51.9 % | 1532.2 |
| 7 (consecutive FFMAs other % 4 banks) | 0.705 | 0.029 | 51.9 % | 1532.1 |
| loop 64 FFMAs (~1 KB) | 0.705 | 0.029 | 51.9 % | 1532.1 |
| loop 256 (~4 KB) | 0.857 | 0.008 | 50.3 % | 1511.1 |
| loop 512 (~8 KB) | 0.877 | 0.022 | 50.0 % | 1508.2 |
| loop 1024 (~16 KB) | 0.890 | 0.013 | 50.0 % | 1502.1 |
| loop 2048 (~32 KB) | 0.898 | 0.007 | 50.0 % | 1499.3 |
| loop 4096 (~64 KB) | 0.901 | 0.011 | 50.0 % | 1499.5 |

DISPROVEN by these runs: (1) consecutive FFMAs reading the same bank do not cost (6 = 7 = 0);
(3) a straight FFMA loop up to ~64 KB shows no no_instruction stall (<= 0.03), so the loop's
size is not what gives the champion its 0.068. The probe's own limit (about 50 % issue with 2
warps a scheduler) is not known.

CAVEAT to both probe rounds (found after them): the probes' FFMAs have the stay bit (109) clear,
while ptxas 12.4 and the champion set it on every FFMA; the probes reached about 50 % issue with
2 warps a scheduler against the champion's 88.7 %. The probe results hold for those probes; what
they say about the champion (the b / c parity rule, the two "disproven" lines above) is
UNVERIFIED until the probes run with the stay bit.

## 2026-11-30: where the champion's idle cycles are (its saved report, page source)

Bucketed by the instruction's slot in its 128-byte line (address / 16 % 8; the code is 128-byte
aligned), from logs/ncu/occ-20261130-160115/c20976-own.ncu-rep (the research agent's finding,
checked here):

| slot | no_instruction | not_selected | dispatch | selected |
|---|---|---|---|---|
| 0 | 3.01 % | 33.69 % | 3.10 % | 5.54 % |
| 1 | 0.00 % | 0.20 % | 0.42 % | 5.54 % |
| 2 - 7 | 0.00 % | 0.71 - 1.47 % each | 0.43 - 0.75 % each | about 5.55 % each |

Every no_instruction sample and most not_selected ones are on the first instruction of a line;
issue slots busy (88.69 %) is close to 8 / 9. Inferred, not proven: the two warps of a
scheduler take turns a line (8 instructions) at a time with about one idle cycle a turn; the
first probes (stay bit clear: a turn every instruction) issued 50 %. CORRECTION: earlier notes
here and in bankprobe.rs put the no_instruction "at the loop's top"; it is at every line's start.

## 2026-11-30: the big run (pending_run20, VI0OS 650e8c1)

logs/ncu/occ-20261130-185110 and logs/ncu/probe-20261130-185539; everything right (CPU check,
0 differing words in 5 repeats; every probe's word). Champion 22.2438 (115.3 M cycles).

| variant | TFLOPS | vs 22.2438 | ncu clock GHz | M cycles | DRAM GB | no_instruction | load W (mean) | load MHz |
|---|---|---|---|---|---|---|---|---|
| pad5 (20976 + 5 NOPs) | 22.0653 | -0.1785 | 2.30 | 115.1 | 4.176 | 0.054 | 190.6 | 2000 |
| pad4 | 21.9814 | -0.2624 | 2.28 | 115.0 | 4.481 | 0.055 | 185.2 | 2077 |
| 545264 (+ loads over rows 0..6) | 21.9595 | -0.2843 | 2.32 | 116.9 | 4.782 | 0.134 | 189.5 | 2015 |
| pad7 | 21.9157 | -0.3281 | 2.28 | 115.4 | 4.615 | 0.059 | 190.9 | 1999 |
| 4215280 (+ the later barrier) | 21.8939 | -0.3499 | 2.30 | 115.9 | 4.550 | 0.082 | 189.8 | 2019 |
| 1069552 (+ stay off at line ends) | 21.5000 | -0.7438 | 2.32 | 119.2 | 4.144 | misc 0.204, dispatch 0.225 | 189.9 | 2052 |
| pad2 | 21.5000 | -0.7438 | 2.28 | 117.5 | 5.191 | 0.135 | 189.9 | 2148 |
| pad6 | 21.0393 | -1.2045 | 2.19 | 114.8 | 4.242 | 0.047 | 190.2 | 1991 |
| pad3 | 20.9192 | -1.3246 | 2.22 | 117.3 | 5.049 | 0.141 | 192.8 | 2014 |
| 2118128 (+ serpentine raster) | 20.8044 | -1.4394 | 2.16 | 114.6 | 4.063 | 0.055 | 192.3 | 1994 |
| pad1 | 20.6986 | -1.5452 | 2.17 | 115.8 | 4.178 | 0.084 | 190.1 | 2020 |
| depth 4, 4 buffers (152048) | 20.2563 | -1.9875 | 2.29 | 124.8 | 4.815 | 0.146 | 194.4 | 1962 |
| depth 4 (20976) | 19.1386 | -3.1052 | 2.22 | 128.3 | 5.297 | 0.184 | 192.4 | 2011 |

The loop's place moves no_instruction from 0.047 to 0.141 but cycles only 114.8-117.5 M. The
9 KB depth-4 loop has MORE no_instruction (0.184) than the 35 KB champion (0.068).

Probes, now with the stay bit (2 warps a scheduler unless noted):

| probe | issue active | dispatch | no_inst |
|---|---|---|---|
| pattern 0, 64 FFMAs a round | 87.7 % | 0.015 | 0.051 |
| pattern 1 (b, c same parity) | 48.2 % | 1.815 | 0.051 |
| pattern 6 (consecutive banks swap) | 88.2 % | 0.000 | 0.051 |
| pattern 7 (consecutive % 4 differ) | 87.7 % | 0.015 | 0.051 |
| loop 256 / 512 / 1024 / 2048 / 4096 FFMAs | 96.4 / 94.8 / 97.5 / 98.7 / 97.5 % | <= 0.03 | 0.01 - 0.17 |
| one warp a scheduler, 64 / 1024 / 4096 | 74.6 / 96.1 / 92.4 % | 0.000 | 0.02 - 0.08 |

The replay probe did NOT run: a one-item PowerShell list in pending_run20 was unrolled ("r",
"-"), and the plain FMA loop ran twice in its place (65.5 %, as the champion fmaloop).

What this says (measured): a pure FFMA loop with the stay bit issues 96-99 % with 2 warps, at
32-64 KB too, and 96 % with one warp: the loop's size / L0 is not what holds the champion at
88.7 %, and the b / c parity rule holds (48.2 % when broken). The slot-0 not_selected pattern is
there in the 98.7 % probe too (32.58 %): it is the warps' turn-taking and costs nothing there.
WITHDRAWN: the inference "one idle cycle a 128-byte line" (WORKLOG, the first research agent).
The champion's loss is in cycles with no warp ready (11.3 %); its dispatch stall is 0.149
against <= 0.03 in the pure FFMA probes.

## 2026-11-30: the replay probe (the champion's first 256 FFMAs, its own words, no loads)

logs/ncu/probe-20261130-190444; right (64 of 64 words). 2 warps a scheduler, 250 registers.

| kernel | issue active | dispatch | no_inst |
|---|---|---|---|
| pure FFMA probes, stay bit, 256-4096 FFMAs | 94.8 - 98.7 % | <= 0.03 | 0.01 - 0.17 |
| replay of the champion's FFMAs | 91.0 % | 0.075 | 0.017 |
| the champion (20976) | 88.69 % | 0.149 | 0.068 |

About half the champion's dispatch stall is in its FFMA pattern itself (0.075 with no load in
the loop), the other half comes with the loads, copies and barriers. In the replay the
dispatch samples sit on slots 1, 2, 6 and 7 of the lines (0.74 / 0.89 / 0.42 / 1.27 %).
Which part of the FFMA pattern (reuse flags, register numbers, order) costs it: not known.

## 2026-11-30: real matmuls after the replay probes (ccshape, VI0OS 4887aaf) — NEW CHAMPION knob 41966064

The replay probes said: the champion's mixed load widths cost (mode 7: 123.3 M cycles), all
loads 128-bit cost less (mode 9: 116.6 M) for the same bytes. Run as real matmuls
(logs/ncu/occ-20261130-193036; all right against the CPU, 0 differing words in 5 repeats,
logs/fix27):

| variant | TFLOPS | % of 29.15 | vs 22.2438 | ncu clock GHz | M cycles | issue | dispatch | DRAM GB | load W | load MHz |
|---|---|---|---|---|---|---|---|---|---|---|
| 41966064 (20976 + a by LDS.128 + 5 NOPs) | 22.6004 | 77.53 | +0.3566 | 2.35 | 114.9 | 87.9 % | 0.131 | 4.555 | 189.9 | 2015 |
| 23024 (20976 + a by LDS.128) | 21.2877 | 73.03 | -0.9561 | 2.23 | 115.7 | 87.1 % | 0.127 | 5.258 | 193.1 | 2012 |
| 154096 (20976 + a by LDS.128 + 4 buffers) | 21.2425 | 72.87 | -1.0013 | 2.19 | 113.6 | 88.6 % | 0.130 | 4.700 | 189.9 | 1991 |
| 41964016 (20976 + 5 NOPs, a rerun) | 21.2179 | 72.79 | -1.0259 | 2.21 | 115.1 | 88.8 % | 0.148 | 4.320 | 190.9 | 2004 |

41966064 beats the champion by 0.3566 TFLOPS: 0.4 M cycles fewer (114.9 against 115.3) and a
higher start clock (2.35 against 2.32 GHz). The clock part is inside the one-launch spread
(sd 0.075 GHz); 154096 has the fewest cycles (113.6 M) but launched at 2.19 GHz. The rerun of
41964016 gave 21.2179 here against 22.0653 in the big run: the one-launch spread again.
Champion line updated in both CLAUDE.md files (rule 7).

## 2026-11-30: the long FFMA loop with matmul-like data (the clock question)

Probe `--bankprobe 0 --probe-stay --probe-len 2048` (2 warps a scheduler, 65536 FFMAs a thread,
8192 x 8192 threads = 8.80e12 FLOP), with a / b = 1.0 and with a = 0.734375, b in -1.77 .. 1.91;
both right (their stored words). logs/fix28 (30 launches, nvidia-smi every 100 ms) and
logs/ncu/probe-20261130-193640 (ncu one launch). TFLOPS computed from these FLOPs (ncuhost's own
"teraflops at the median" line uses the fmaloop champion's FLOP count and is wrong here).

| values | 30-launch median | FFMA TFLOPS (30 launches) | load power (mean / max) | load clock | ncu: FFMA TFLOPS, issue, clock, cycles |
|---|---|---|---|---|---|
| 1.0 | 263.6401 ms | 33.3640 | 158.9 / 168.9 W | 2912 MHz | 33.3408, 98.7 %, 2.89 GHz, 761.8 M |
| matmul-like | 283.7094 ms | 31.0039 | 184.5 / 186.6 W | 2692 MHz | 31.1131, 98.7 %, 2.69 GHz, 761.8 M |

The data alone costs 25.6 W and 220 MHz at the same cycles and issue. A pure FFMA stream with
real-looking data sits near the 200 W cap at about 2.69 GHz; the matmul adds its memory traffic
on top and runs at 2.0 - 2.35 GHz.

Rerun through the standard path (scripts/occupancy.ps1 -Kernel champion, the champion's own
measurement: ncu --set full at the card's own clock, Duration from the details page, then 30
launches with nvidia-smi; logs/ncu/occ-20261130-194131). TFLOPS = 8.796e12 FFMA FLOP / Duration.

| values | ncu Duration | FFMA TFLOPS | SM clock | cycles | issue slots busy | 30 launches: median, power mean / max, clock, temp max |
|---|---|---|---|---|---|---|
| 1.0 | 263.44 ms | 33.389 | 2.89 GHz | 762.66 M | 98.49 % | 263.6165 ms, 164.7 / 171.1 W, 2910 MHz, 76 C |
| matmul-like | 283.09 ms | 31.072 | 2.69 GHz | 763.16 M | 98.49 % | 283.7412 ms, 177.5 / 186.2 W, 2685 MHz, 80 C |

Champion knob 41966064 rerun, same path (logs/ncu/occ-20261130-194429): RIGHT; ncu Duration 49.37 ms
= 22.271 TFLOPS (2 x 8192^3), 2.32 GHz, 115.05 M cycles, issue 87.93 %, dispatch 0.131; 30 launches
median 56.9846 ms, 19 load samples, power mean 160.9 / max 192.3 W, clock median 2025 MHz, 74 C.
Its disassembly: 108 LDS.128, no LDS.64 / LDS.32 (the "all loads LDS.128" step is already in it).
