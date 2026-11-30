# The long-loop transplant (cclong)

Owner's plan (2026-11-30): take the long-loop test kernel's traits into the champion, step by
step, in a new file (`crates/vi0-arch/src/cclong.rs`, `vi0os cubin ccommander --long ...`), each
step bit-exact and measured (ncu TFLOPS, issue %, dispatch stall, clock, power). The champion's
own generator (`ccshape.rs`, knob 20976, 22.2438 TFLOPS) stays untouched as the fallback.
cclong starts as the champion byte for byte (test `cclong_starts_as_the_champion`; cubin md5
4a8d4c7d870 for both).

## 1. The two loops side by side (SASS level; every number measured unless marked)

| trait | long-loop probe (`--bankprobe 0 --probe-stay --probe-len 2048`) | the champion (ccshape 20976) |
|---|---|---|
| issue active / dispatch / no_inst | 98.7 % / 0.009 / 0.046 | 88.69 % / 0.149 / 0.068 |
| instructions in the loop | 2048 FFMA + IADD3 + ISETP + BRA (99.9 % FFMA) | 2205: 2048 FFMA, 128 LDS, 6 LDGSTS, BAR, DEPBAR, LDGDEPBAR, ~20 integer / branch |
| FFMA scheduling word | delay 1, stay bit (109) set | delay 1, stay bit set (same as ptxas) |
| a operand | one register for the whole loop, reuse bit on every FFMA | 8 rows x 16 FFMAs: a changes every 16, reuse within the row |
| b operand | 8 registers in turn, never reused | 16 registers a step, b reused at each row change |
| c operand | 16 chains, each updated every 16 FFMAs | 128 accumulators, each once a step |
| register-file reads an FFMA | 2 (b, c), in two banks (b even, c odd) | 2 for 1962 FFMAs; 3 for 86 (counted, tests/ccshape_rfreads.rs) |
| where the 3-read FFMAs are | none | the step's first FFMA (new a and b sets, 16 a tile), the FFMA after each interleaved LDS (rows 0-3, 64 a tile), after the copies (6) |
| b / c parity rule | kept | kept (0 of 2048 break it) |
| shared loads among the FFMAs | none | 8 a step, at the first FFMA of rows 0-3 (knob 64) |
| barrier / copies | none | one BAR a tile, 6 LDGSTS, DEPBAR |

What each trait costs, measured with the replay probe (the champion's first 256 FFMAs with its
own scheduling words, no loads; `--replay --replay-mode M`):

| replay | issue | dispatch |
|---|---|---|
| 0: the champion's FFMAs as they are | 91.0 % | 0.075 |
| 1: no reuse flags | 49.7 % | 1.881 |
| 2: only a's reuse | 87.6 % | 0.162 |
| 3: only b's reuse | 51.0 % | 1.783 |

Reading (inference, UNVERIFIED until the next probes): an FFMA that reads a, b and c all from
the register file stalls (2 banks for 3 reads); the reuse flags are what keeps the champion at
91 % without loads, and the FFMAs where its reuse chain breaks are the 86 above. The pure probe
never breaks its chain.

## 2. Steps (each one change, in cclong only)

Waiting for the replay modes 4-6 (built, interpreter right, not yet run: they need "aja"):
- 4: the FFMAs of knob + 512 (reuse kept across the loads), no loads: does removing the 64
  broken-chain FFMAs raise 91 % towards 98 %?
- 5: the champion's FFMAs with a real LDS at each of its load places (into an unread register);
- 6: as 5 with knob + 512's reuse flags: does the card keep a reuse across an LDS?

If 4 rises and 6 = 4: step 1 for cclong is knob 512's reuse across the loads (21488 measured
115.5 M cycles on the champion, no gain, so 6 is the real question). If 6 = 5 (the card drops the
reuse at an LDS): step 1 is to put the loads where no reuse is lost, which needs a new FFMA order
around them (designed after the run).

## 3. Why the long loop clocks high (measured 2026-11-30, docs/NSIGHT.md)

Same probe, same 761.8 M cycles and 98.7 % issue: with 1.0 values 158.9 W at 2912 MHz, with
matmul-like values 184.5 W at 2692 MHz. The data costs 25.6 W / 220 MHz; the rest of the gap to
the champion's 2.35 GHz is its loads, copies and memory traffic (not separated by a measurement).

## 4. Step 1: knob 512 on the champion (cclong 41966576), measured 2026-11-30

One change: 64 FFMAs get `.reuse` over the shared load between them (disassembly diff: 64 lines,
nothing else). RIGHT, 0 differing words in 5 repeats (logs/fix29). ncu (logs/ncu/occ-20261130-195001):
Duration 51.14 ms = 21.500 TFLOPS at 2.22 GHz, 114.22 M cycles, issue 88.33 %, dispatch 0.116
(champion rerun today: 114.92 M, 87.92 %, 0.131). 30 launches: 17 load samples, 161.3 / 190.2 W,
2025 MHz, 74 C. Replays with --knob 41966064 (logs/ncu/probe-20261130-195020): mode 0 91.01 % / 0.075,
mode 4 93.41 % / 0.019, the same as with 20976 (whether the replay takes the 2048 part: not checked).

## 5. The combination 44194800 (champion + 512 + 131072 + 2097152), measured 2026-11-30

Interpreter right (tests/cclong.rs). Card: RIGHT, 0 differing words in 5 repeats (logs/fix30).
ncu (logs/ncu/occ-20261130-195310): Duration 51.60 ms = 21.308 TFLOPS at 2.15 GHz, 111.34 M cycles
(champion 114.9 M), issue 90.46 %, dispatch 0.116. 30 launches: 14 load samples, 174.7 / 192.1 W,
1980 MHz, 74 C.

## 6. Every trick that goes together: 50035703, measured 2026-11-30

Champion 41966064 + 1 + 2 + 4 + 512 + 8192 + 65536 (swizzle, made to go with 2048) + 131072 +
524288 + 1048576 + 2097152 + 4194304. Left out as alternatives: 1024 (vs 131072), 32768 (vs half
pointers / 4194304), 262144 (vs 4194304 / 2048). Interpreter right; card RIGHT, 0 differing words
in 5 repeats (logs/fix32). ncu (logs/ncu/occ-20261130-200145): Duration 49.54 ms = 22.194 TFLOPS
at 2.33 GHz, 116.32 M cycles, issue 86.87 %, dispatch 0.208. 30 launches: 18 load samples,
161.1 / 192.2 W, clock median 2475 MHz (few samples, suspicious), 73 C.

## 7. The plan again, against the champion 41966064 (2026-11-30)

The champion's loop (nvdisasm, .L_x_0 .. BRA P0): 2048 FFMA, 96 LDS.128, 6 LDGSTS.128, 11 IADD3,
4 IMAD.U32, 2 MOV, 4 ISETP, LDGDEPBAR, DEPBAR, BAR.SYNC, BRA; 1962 `.reuse` operands. The probe's:
2048 FFMA, IADD3, ISETP, BRA.

| step (cumulative, cclong) | knob | TFLOPS | vs 22.6004 | clock | M cycles | issue | dispatch | 30 launches W mean / max |
|---|---|---|---|---|---|---|---|---|
| 1: reuse over the loads (512) | 41966576 | 21.500 | -1.100 | 2.22 | 114.22 | 88.33 % | 0.116 | 161.3 / 190.2 |
| 2: + only counters in the loop (131072, IADD + AND rotation) | 42097648 | 22.357 | -0.243 | 2.31 | 114.24 | 88.41 % | 0.114 | 175.3 / 190.1 |

Step 2: right, 0 differing words in 5 repeats (logs/fix33), ncu logs/ncu/occ-20261130-200419.
| 3: + the split barrier, no BAR.SYNC in the loop (262144 with 2048) | 42359792 | 21.047 | -1.553 | 2.16 | 113.52 | 90.05 % | 0.112 | 154.3 / 191.0 |

Step 3: right in the interpreter (interleaved warps) and on the card, 0 differing words in 5
repeats (logs/fix34); 253 registers; ncu logs/ncu/occ-20261130-200727: barrier stall 0.00007,
short scoreboard 0.086, long scoreboard 0.001.

## 8. Step 3 dropped (owner, 2026-11-30); where the dispatch stall sits (measured)

The owner took the split barrier (step 3) out; the work goes on from step 2 (42097648). Step 4,
the serpentine raster on step 2, is the kernel 44194800 already measured (section 5: 21.308
TFLOPS at 2.15 GHz, 111.34 M cycles).

Stall reasons (ncu raw, per issue): step 2 dispatch 0.114, no_instruction 0.099, barrier 0.070;
44194800 dispatch 0.116, barrier 0.043, no_instruction 0.038; champion dispatch 0.131,
no_instruction 0.098, barrier 0.058.

44194800's source page (per instruction): 178447 of the dispatch samples are on FFMAs (LDS 7032).
By the FFMA's slot in its 128-byte line, dispatch as a share of all samples:

| kernel | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| probe data2048 (98.7 %) | 0.0015 | 0 | 0 | 0 | 0 | 0.0025 | 0.0001 | 0 |
| champion 41966064 | 0.0251 | 0.0039 | 0.0031 | 0.0034 | 0.0046 | 0.0066 | 0.0031 | 0.0037 |
| 44194800 | 0.0233 | 0.0033 | 0.0029 | 0.0039 | 0.0034 | 0.0060 | 0.0030 | 0.0028 |
| replay 10: the champion's 2048 FFMAs, no loads | 0.0152 | 0 | 0 | 0 | 0 | 0.0045 | 0.0035 | 0.0147 |

Slot-0 FFMAs in 44194800: 332 dispatch samples each, others about 45. Not explained by (tested on
the samples): the reuse of a / b, the registers' banks % 2 or % 4, the previous instruction's
control word (all the same), the distance from the last load. Replay 10 (logs/ncu/
probe-20261130-201316, right): issue 91.91 %, dispatch 0.084, no_instruction 0.144, 107.58 M
cycles: the slot-0 cost is in the champion's FFMA stream itself, without loads. Why: not known.

## 9. The wide probe, and where the milliseconds go (2026-11-30)

Wide probe (`--probe-wide`: the long loop with the champion's 128 accumulators, logs/ncu/
probe-20261130-201531, right): no slot-0 dispatch and no dispatch stall to speak of, as the
16-chain loop. The accumulators' number is not what makes the champion's slot-0 cost.

Owner's new goal: 8192^3 in about 44 ms (25 TFLOPS), code only. tools/msbreak.py splits one ncu
launch (docs/msbreak-20261130.txt): FFMA issue 41.37 ms of the champion's 50.62 ms (2.26 GHz);
then dispatch 2.06 (attributed), LDS issue 1.94, no_instruction 1.54 (attributed), barrier 0.92
(attributed), idle SMs 0.63, other issue 0.52, wait / mio / short scoreboard about 0.4 each.
Shared-memory bank conflicts: 0 (l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum). The FFMA
count (ncu) is 8192^3 exactly in both. At 2.35 GHz, FFMA + LDS + other issue alone is 42.3 ms.

Rows probe (`--probe-rows`: the wide probe with a changing every 16 FFMAs as in the champion,
logs/ncu/probe-latest rows2048): no slot-0 dispatch either. Not the cause.

## 10. Nuome's idea as its own kernel: the body for the 4 buffers (42098672), measured 2026-11-30

Nuome (golden_ffma, logical): the loop's FFMAs, loads and copies are at their forced counts;
only its 25 address / counter / sync instructions can go, all but 6 / u with u tiles a pass.
Built: knob 1024 writes the body for every buffer (4 with 131072), one counter a pass: 2166.75
instructions a tile (2175), 145712 bytes of code (41840). Interpreter right (4 and 6 tiles); card
RIGHT, 0 differing words in 5 repeats (logs/fix35); whole C's SHA-256 = the golden's.
ncu (logs/ncu/occ-20261130-203651): Duration 76.64 ms = 14.347 TFLOPS at 2.85 GHz, 218.91 M
cycles, issue 46.00 %, no_instruction 2.798 per issue (38.82 ms attributed), dispatch 0.085.
30 launches: 23 load samples, 169.9 / 200.0 W, 2790 MHz, 75 C.

## 11. Two tiles a pass over four buffers (67108864): the no_instruction fix, measured 2026-11-30

76.5 KB loop (146 KB for the 4-tile body), 2168.5 instructions a tile, 254 registers. Both right
on the card, 0 differing words in 5 repeats, whole C's SHA-256 = the golden's (logs/fix36). ncu
(logs/ncu/occ-20261130-204216):

| kernel | knob | ms | TFLOPS | vs 22.6004 | clock | M cycles | issue | no_inst | dispatch | W mean / max (30 launches) |
|---|---|---|---|---|---|---|---|---|---|---|
| step 2 + two tiles a pass | 109206512 | 50.56 | 21.745 | -0.855 | 2.21 | 112.42 | 89.29 % | 0.137 | 0.113 | 174.6 / 191.4 |
| + serpentine raster | 111303664 | 52.35 | 21.005 | -1.595 | 2.13 | 112.24 | 89.68 % | 0.123 | 0.115 | 163.6 / 192.9 |

no_instruction 2.80 -> 0.137 / 0.123 per issue (the champion 0.098). Cycles 112.4 / 112.2 M
against the champion's 114.9 M.

## 12. GOLDEN: the merge, measured 2026-11-30 — NEW CHAMPION

cclong merged into ccshape (the champion 41966064's words unchanged); GOLDEN = knob 109206512
(`vi0os cubin ccommander --golden`). Right, 0 differing words in 5 repeats, whole C's SHA-256 =
the golden's (logs/fix37). ncu (logs/ncu/occ-20261130-205239): Duration 48.46 ms = 22.690 TFLOPS
(77.84 % of 29.15), +0.0896 against 22.6004, at 2.31 GHz, 112.24 M cycles, issue 89.29 %,
dispatch 0.113, no_instruction 0.137. 30 launches: 13 load samples, 170.8 / 190.5 W, 1950 MHz, 73 C.
Champion line updated in both CLAUDE.md files (rule 7).

## 13. GOLDEN fixes 1 and 3, measured 2026-11-30

Both right, 0 differing words in 5 repeats, whole C's SHA-256 = the golden's (logs/fix38); ncu
logs/ncu/occ-20261130-205852:

| fix | knob | ms | TFLOPS | vs 22.690 | clock | M cycles | issue | no_inst | dispatch | W mean / max |
|---|---|---|---|---|---|---|---|---|---|---|
| 1: loop top back at slot 7 (1 NOP) | 75652080 | 49.59 | 22.173 | -0.517 | 2.25 | 112.44 | 89.68 % | 0.123 | 0.115 | 174.3 / 190.2 |
| 1 + 3: + the half tile's shared move in the copies' offset | 209869808 | 49.85 | 22.055 | -0.635 | 2.25 | 112.68 | 89.41 % | 0.132 | 0.115 | 170.2 / 190.6 |

GOLDEN: 112.24 M cycles. Neither fix takes cycles off (+0.20 / +0.44 M).

## 14. GOLDEN fixes 1 (slot 0), 5 (serpentine), 4 (raster 4 / 16), measured 2026-11-30

All right, 0 differing words in 5 repeats, SHA-256 = the golden's (logs/fix39); ncu
logs/ncu/occ-20261130-211255. GOLDEN: 48.46 ms, 22.690, 2.31 GHz, 112.24 M cycles, 4.96 GB DRAM.

| fix | knob / raster | ms | TFLOPS | vs 22.690 | clock | M cycles | issue | DRAM GB | L2 hit |
|---|---|---|---|---|---|---|---|---|---|
| 1: loop top at slot 0 | 84040688 / 8 | 49.89 | 22.040 | -0.650 | 2.26 | 113.71 | 88.48 % | 5.611 | 81.6 % |
| 5: serpentine | 111303664 / 8 | 50.95 | 21.582 | -1.108 | 2.19 | 112.24 | 89.69 % | 5.121 | 81.3 % |
| 4: raster 4 | 109206512 / 4 | 51.08 | 21.523 | -1.167 | 2.19 | 112.45 | 89.30 % | 5.666 | 78.1 % |
| 4: raster 16 | 109206512 / 16 | 50.90 | 21.603 | -1.087 | 2.20 | 112.24 | 89.28 % | 7.263 | 75.9 % |

DRAM reads went from 4.96 to 7.26 GB with the cycles unchanged (112.24 M): the DRAM traffic is not
what bounds the time. Slot 0 cost 1.5 M cycles (no_instruction 0.174).

## 15. GOLDEN fix 2: the loads apart (377641968), measured 2026-11-30

No two LDS next to each other in the loop (was 48 pairs and 8 triples). Right, 0 differing words
in 5 repeats, SHA-256 = the golden's (logs/fix40). ncu (logs/ncu/occ-20261130-211646): Duration
52.50 ms = 20.943 TFLOPS at 2.12 GHz, 111.70 M cycles (GOLDEN 112.24: -0.54 M, the fewest so far),
issue 89.85 %; dispatch 0.102 (GOLDEN 0.113), mio throttle 0.024 (0.028), short scoreboard 0.034
(0.031). 30 launches: 14 load samples, 174.3 / 190.3 W, 1920 MHz.
