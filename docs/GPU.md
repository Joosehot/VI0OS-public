# The GPU on bare metal

What VO does with the GPU today, and what a driver of our own for the RTX 4070
has to do. The second part comes from reading the open sources on
2026-11-26. None of it has been run by us yet.

## Where VO stands

**On the real card (2026-11-26), from Windows through VO's own driver
(docs/WINDRV.md):**

- The card's registers and ROM were read: chip `0x194000a1` (AD104, revision
  A1), 12 282 MiB of usable VRAM, and a ROM that equals the copy GPU-Z saved,
  byte for byte over all four images.
- **FWSEC ran and succeeded on the first try** (`vi0os card fwsec --yes`, with
  NVIDIA's own driver disabled and the machine switched fully off and on first):
  247 code and 14 data blocks moved, both mailboxes 0, FRTS status 0, 109 ms.
  The protected region is where VO asked for it: WPR2 reads lo `0x02ff8000`,
  hi `0x02ff8e00`, that is from `0x2ff800000`, the FRTS start, to the 128 KiB
  block that ends the megabyte.
- What the card taught that the fake card had not: the GSP firmware fuse reads
  1, so the ROM's second signature is the one used; before FWSEC, WPR2's low
  register reads `0x1ffffe00` with the high one 0; and registers the host may
  not read answer `0xbadf5620` (the GSP's core-select and RISC-V control
  registers, SEC2's CPUCTL).
- With NVIDIA's own driver active, WPR2 reads the same "not set", so the plan
  cannot tell that another driver holds the card. FWSEC must not be run then.

- **GSP-RM started and said it is ready** (`vi0os card boot --yes`, fourth run,
  from a cold start; the log is `logs/hw/boot-run4.txt`): FWSEC, the firmware
  (38.9 MB with its tables) into memory the card reads, the GSP reset into
  RISC-V mode, the two first commands queued, NVIDIA's booter on SEC2 (halted
  with mailbox 0 = 0), the RISC-V core active, then the conversation: the
  firmware's sequencer program of 425 commands run on the card (a core reset,
  318 register writes that load code into the GSP by DMA, start, halt, resume
  with the hand-off bit after 2 ms), two prints from the firmware, and
  `GSP_INIT_DONE` 764 ms after the conversation began.
- What the three runs before it stopped at, each named by the run itself: the
  driver's memory was too small in one piece (32 MiB, 39 needed); the
  sequencer's core resume was not written; and the sequencer's core reset
  lacked the two writes that let the GSP fetch from system memory (FBIF_CTL
  bit 7, DMACTL 0), so the core halted with 0xfe and never handed over.

- **The firmware answers VO's requests** (fifth run, `logs/hw/boot-run5.txt`, at
  the first try): asked what the card is, it said "NVIDIA GeForce RTX 4070",
  gave its internal handles and its five memory regions (11 985 MiB of them
  for a driver's own use, from `0x31d0000`); then it made the client
  (`0xc1d00000`), the device and the subdevice VO asked for, each with status
  NV_OK, each answer within a millisecond or two. The last region it reports
  starts at `0x2f5300000`: where VO's layout put the reserved top of VRAM.

- **VO writes the card's own memory and has an address space in the firmware**
  (sixth run, `logs/hw/boot-run6.txt`, at the first try): a pattern written
  through the window in the registers (0x1700 chooses, 0x700000 shows) at
  `0x31d0000`, the start of the region the firmware gives a driver, read back
  whole; three page tables built and written there and read back; then a
  client and a device of its own, a `FERMI_VASPACE_A` and the control that
  hands the firmware our tables for the part it manages, each with status 0.

- **VO has a channel, and the card took a job from it** (seventh run,
  `logs/hw/boot-run7.txt`, at the first try). The firmware listed the card's
  engines and run lists (GR0, five copy engines, NVDEC, NVENC, OFA, SEC2) and
  a method buffer of 20 480 bytes. VO put an instance block, a USERD, a GPFIFO
  and a pushbuffer in the card's memory, mapped the last two at `0x100000` and
  `0x101000` in its own page tables, and pointed the instance block at them.
  The firmware made the channel (`AMPERE_CHANNEL_GPFIFO_A`, channel 0 on
  COPY0, run list 0), bound it and let it run, each with status 0. Then one
  GPFIFO entry for an empty command, GP_PUT = 1, the doorbell (`0xbb0090`):
  the card's own GP_GET went from 0 to 1, and the firmware reported no fault.
  To read that entry the card had to walk VO's page tables.

- **The card did work for VO: its copy engine copied a page** (thirteenth run,
  `logs/hw/boot-run13.txt`). A page with a pattern and a zeroed page, both in
  the card's memory and mapped in VO's address space; the copy engine's object
  (`AMPERE_DMA_COPY_B`) on the channel; twelve command words as Linux sends
  them; after the doorbell the destination held the pattern, all 4096 bytes,
  within a millisecond, and the source was unchanged.
- It took five runs, and what was wrong was found in this order. The channel
  was on COPY0, which shares the graphics engine's run list and serves it
  (Linux leaves those out: now COPY2, on a run list of its own). The address
  space was made on the function's other path (now externally owned, its page
  directory set with `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY`, as nouveau does
  for every channel). Neither removed the MMU fault. The cause was that **VO
  never flushed the card's translation cache after a mapping** (nouveau's
  `tu102_vmm_flush`: registers 0xb830a0, 0xb830a4, 0xb830b0). The run that
  showed it was an experiment in two parts on one channel: pages mapped and
  flushed, the copy ran; fresh pages mapped and not flushed, the copy faulted.
- What could not be had: the address of a fault. Under GSP-RM the registers
  nouveau reads it from hold nothing useful, and the firmware sent no error
  log; it says only that an MMU fault is queued and that it stopped the channel.

- **The graphics engine took VO's context and a compute object was made**
  (fourteenth run, `logs/hw/boot-run14.txt`, at the first try): a second
  channel on GR0; the firmware named nine context buffers (41.7 MB in all, the
  largest 38.8 MB); VO put them in the card's memory, mapped them privileged in
  its address space and promoted them (`NV2080_CTRL_CMD_GPU_PROMOTE_CTX`,
  NV_OK); then the 3D object (`ADA_A`), on which the firmware builds its golden
  context, and the compute object (`ADA_COMPUTE_A`), both NV_OK.
- **The first compute kernel did not store its value.** The card took the
  eleven launch command words, the firmware reported no fault and stopped
  nothing, and the result page stayed zero. Which part is at fault (the launch
  descriptor, the commands, or the five instructions) the run could not say.
  The next run is an experiment with a completion mark in the descriptor.
- **An instruction of VO's own ran on the card (run 15).** Two launches, each
  with a completion mark (`RELEASE0` in the launch descriptor). Launch 1, a
  kernel of one instruction (EXIT, `0000794d 00000000 03800000 000ffe00`):
  the card wrote the mark `0xd0e00001`, so the descriptor, the commands and
  the context launch a job and the job ends. Launch 2, the store kernel (three
  MOVs, a store, EXIT): the firmware stopped the channel with "Xid 13:
  Graphics SM Warp Exception on (GPC 1, TPC 0, SM 0): Illegal Instruction
  Encoding" (ESR `0x50c730=0x10009 0x50c734=0x0 0x50c728=0xf81eb60
  0x50c72c=0x1174`); neither the mark nor the value was written. Which of the
  four instructions before EXIT is illegal the report does not say. The next
  run separates them in four launches: EXIT; one MOV and EXIT; the store
  kernel; the store kernel with another scheduling word (the last word of an
  instruction: delay, yield, barriers). The scheduling words in launches 2
  and 3 (`0x000fe200`, EXIT `0x000fea00`) are written from memory of
  NVIDIA's compiler output, not from a source on disk.
- **One MOV and EXIT was stopped the same way (run 16).** Launch 1 (EXIT) ran
  again; launch 2 (`00007802 12345678 00000f00 000fe200`, then EXIT with
  `000fea00`) got the same Xid 13, Illegal Instruction Encoding. This does not
  yet show the MOV is wrong: in runs 15 and 16 the stopped kernel was also
  written into the code page (at +0x100) after the card had run code from that
  page, so a cache of fetched code (the class has a method
  `INVALIDATE_SHADER_CACHES`, 0x021c, which VO does not send) would explain
  both runs as well. The next run writes three kernels before any launch and
  a fourth (a plain EXIT) after them, and reads the SM's exception registers.
- **The card runs the code it fetched before; a MOV runs; a store stores the
  wrong word (run 17).** Three kernels were written before any launch: EXIT
  ran, one MOV and EXIT ran, and the store kernel ran to its end with no
  exception. A fourth kernel, the EXIT known to be legal, written into the
  same code page after those launches, was stopped with Illegal Instruction
  Encoding (ESR `0x50c730=0x30009`). So the failures of runs 15 and 16 were
  stale fetched code, not the instructions. After the store kernel the word
  at its target (zero before) read `0xce68ad2b`, not `0x600dc0de`: something
  was stored at the right address, but not the data register's value. The
  SM's exception registers read zero from the host. The next run stores a
  tagged register at an offset, dumps the page, and tries
  `INVALIDATE_SHADER_CACHES` before a kernel written late.
- **The minions' diagnosis of the wrong word** (`swarm/diagnose-store.txt`,
  four reviewers against NAK's encoder and the log of run 17; not yet
  confirmed on the card): every field of MOV, STG and EXIT matches NAK. The
  fault is the scheduling word `0x000fe200` that the host program put in
  place of `sm70`'s own in runs 16 and 17, written from memory: it is a delay
  of one cycle, so the store read R2 before the MOV's value had landed. The
  module's own word (`0x000ffe00`, delay 15) was never tried with code
  written before the launch. The next run launches the store kernel with it,
  and the delay-1 kernel as a control.
- **The delay was not the cause; the cache invalidation works (run 18).**
  The store kernel with the module's own scheduling word (delay 15) stored
  `0xda23efc9` at its target; the delay-1 kernel aimed at +4 stored
  `0xce68bd23` (run 17, at +0: `0xce68ad2b`). The neighbouring words stay
  zero. A kernel written late ran when `INVALIDATE_SHADER_CACHES` (0x021c,
  instruction) was sent before it. A second diagnosis by the minions
  (`swarm/diagnose-store-2.txt`) found every instruction field equal to NAK's
  and no cause. The next run tags the registers, stores the address register
  itself, moves the target, and tries a read barrier on the store.
- **A COMPUTE KERNEL OF VO'S OWN STORED ITS VALUE IN THE CARD'S MEMORY
  (run 19).** Six launches, all written before the first. A kernel that puts
  `0x7a600002` in R2 (tags in R2..R9) and stores R2 at its base + 8: the word
  was in memory at once. A kernel that stores its address register R0 at the
  base + 12: `0x00202000` was in memory. The kernels that store `0x600dc0de`
  at the base + 0 still wrote other words (`0x9a23efc9`; `0xebf9f7b7` at
  another base; `0xdff3e24f` with a read barrier on the store, so the barrier
  was not the cause). The stores that worked and those that did not differ in
  the value and in the offset (zero or not) at once; the next run takes the
  two apart.
- **Neither the value nor the offset decides (run 20).** Five stores, all of
  the form MOV R0, MOV R1, MOV R2, store, EXIT: all came out wrong
  (`0x7a600002` at base + 8, which worked in run 19 in another kernel, read
  `0xda23ebc9`; `0x00000001` left the word zero). What the two stores that
  worked in run 19 had and no failed store has had: the data register was
  written two or more instructions before the store. In every failed store
  the MOV of the data register is the instruction right before it, although
  its scheduling word asks for a delay of 15 cycles. The next run varies only
  what stands between that MOV and the store.
- **The rule held (run 21).** With the data register's MOV first (MOV R2,
  MOV R0, MOV R1, store) the value was in memory at once. With MOV R3 between
  MOV R2 and the store the value was in memory too; the card then stopped
  the channel with "Xid 13 ... Out Of Range Register" (ESR
  `0x50c730=0x2000d`): the launch gave a register count of 5, and two of
  those are the hardware's own, so R3 was out of range (a mistake in the
  experiment). Three launches were not tried. Over runs 17 to 21: a store
  wrote its value all four times an instruction stood between the data
  register's MOV and the store, and never (eleven times) when the MOV was
  right before it. Why the delay in the scheduling word does not cover it is
  not known. `sm70::store_program` now puts the value's MOV first.
- **THE WHOLE BOOT RAN TO ITS END, AND VO'S STORE KERNEL STORED ITS VALUE
  (run 22, exit code 0).** `sm70::store_program` as it now is (MOV R2, MOV
  R0, MOV R1, store, EXIT), launched by VO's own driver: `0x600dc0de` was in
  the card's memory at once. In the same run: the old form (MOV R2 right
  before the store) wrote `0xcee9bd0b`; MOV R2 twice, MOV R3 between
  (register count 6) and a NOP between each stored its value. So any one
  instruction between the data register's MOV and the store is enough, a NOP
  too, and NOP runs on the card. Tally over runs 17 to 22: 8 of 8 with an
  instruction between, 0 of 12 without. Why the scheduling word's delay does
  not cover it is still not known; a kernel compiler for VO must keep this
  rule (or find the cause) for every store.
- **Written after run 22, not yet run on the card:** the launch path as a
  module (`launch`: code, descriptor with completion mark, commands, and
  `INVALIDATE_SHADER_CACHES` for code written late), scheduling words by
  NAK's serial rule (`sm70sched`), more instructions (`sm70ops`: LDG, IADD3,
  SHL, S2R, ISETP, BRA, predicates) and two kernels (`kernels`: `add_arrays`,
  `loop_sum`), by a swarm (`swarm/gsp-kernels.txt`) and a mending run against
  Mesa's sources (`swarm/review-checks-kernels.txt`). The reviewers found no
  wrong bit; the kernels' tests run them in an interpreter written from the
  same reading, so only the card can say. `sm70sched` sets the store that
  read too early beside NAK's latency tables: a MOV before a store needs 5
  cycles there, 15 failed on the card, so the reference does not explain it.
  Step 23 of `vi0os card boot` is now six launches, from the known to the
  new: the store of run 22 through `launch`; a store with serial scheduling;
  IADD3, IADD3 with an immediate and SHL; a load; a loop summing 1..100; two
  arrays of 256 words added by 256 threads in 4 blocks.
- **REAL KERNELS RAN, ALL SIX AT THE FIRST TRY (run 23, exit code 0).**
  Through `launch`, with scheduling words by the serial rule from launch 2
  on: the store of run 22 (`0x600dc0de`); a store with serial scheduling
  (`0x005e01a1`); IADD3 of two registers, IADD3 with an immediate and SHL
  (12, `0x10c`, `0x10c0`, each stored as made); a load (`a[5]` =
  `0xa0000005` read from memory and stored); a loop with ISETP and a
  backward BRA summing 1..100 (5050); and `add_arrays`: 256 threads in 4
  blocks of 64, each reading its block and thread index (S2R), loading
  `a[i]` and `b[i]`, storing their sum: 256 of 256 words of `out` right. Not
  exercised in this run: `launch`'s cache invalidation for code written late
  (all code was written before the first launch), predicated execution other
  than a branch's condition, and a store without the NOP before it under
  serial scheduling.
- **Written after run 23, not yet run on the card:** floating point and the
  matrix product. `sm70fp` (FADD, FMUL, FFMA, IMAD with registers and with
  an immediate, ISETP of two registers, MOV of a register, the y indices)
  and `fpkernels` (`scale_add`: out[i] = alpha * x[i] + y[i] as one fused
  multiply-add; `matmul`: C = A * B, one thread an element of C, a loop over
  k of 29 instructions in all), by a swarm (`swarm/gsp-fp.txt`); the mending
  run against Mesa's sources (`swarm/review-checks-fp.txt`) reported no
  issue. Step 23 launches three more kernels after run 23's six: scale_add
  over 256 floats, a 4x3 times 3x8 product, and a 64x64 times 64x64 product
  by 4096 threads in 16 blocks. Each result is compared bit for bit with the
  same sums done on the processor with `f32::mul_add` in the same order.
- **FLOATING POINT AND THE MATRIX PRODUCT RAN, ALL NINE LAUNCHES RIGHT AT
  THE FIRST TRY (run 24, exit code 0).** After run 23's six integer kernels:
  `scale_add` (out[i] = 1.5 * x[i] + y[i], one FFMA a thread, 256 threads):
  256 of 256 floats bit for bit what the processor computes with
  `f32::mul_add`; `matmul` 4x3 times 3x8 (32 threads, IMAD for the indices,
  the y index, a loop of FFMA): 32 of 32; `matmul` 64x64 times 64x64 (4096
  threads in 16 blocks of 16x16, 64 rounds each): 4096 of 4096 bit for bit.
  Confirmed on the card by this: FFMA, IMAD with an immediate, S2R of the y
  indices. Encoded and tested on the host but not in any kernel that ran:
  FADD, FMUL, IMAD of three registers, ISETP of two registers, MOV of a
  register. No time was measured: the host waits in 50 ms steps, so the
  "after 61 ms" in the log says nothing about the card's speed.
- **The first speed measured: 8.8 teraflops (run 25, exit code 0).** After
  the nine kernels (all right again): 65536 threads (64 blocks of 1024), each
  doing acc = acc * 0.999999 + 0.5 as a fused multiply-add in a register, 16
  a round, for N rounds, no memory touched in the loop; every thread's final
  number compared with the processor's (right in all five launches). A fused
  multiply-add is counted as two operations. Time from the doorbell to the
  completion mark, the launch included:

  | rounds | operations | time | teraflops |
  |---|---|---|---|
  | 1 000 | 2.1e9 | 0.242 ms | 8.669 |
  | 10 000 | 2.1e10 | 2.385 ms | 8.792 |
  | 100 000 | 2.1e11 | 23.815 ms | 8.806 |
  | 1 000 000 | 2.1e12 | 238.107 ms | 8.808 |
  | 10 000 000 | 2.1e13 | 2156.360 ms | 9.725 |

  This is the kernels as VO schedules them now (NAK's serial rule: every
  instruction waits for the one before it), on a loop that is a chain (each
  multiply-add needs the one before it) with a counter, a compare and a
  branch every 16. Why the longest launch is a tenth faster is not known.
  Nothing was compared with CUDA.
- **Written after run 25, not yet run on the card: the speed work.**
  `sm70timed` gives a kernel the scheduling words NAK's real path would
  (delays from the latency tables, barriers only for loads and stores),
  decoding each instruction's registers from its words; for the multiply-add
  loop it gives a chain of FFMAs a delay of 4 each instead of 15 and
  barriers. `fpbench` builds the speed kernel with 1 to 8 chains that do not
  wait for each other, under either scheduling. By a swarm
  (`swarm/gsp-tune.txt`); the mending run (`swarm/review-checks-tune.txt`)
  found nothing in `sm70timed` and two things in `fpbench` (an unknown
  instruction silently scheduled as a NOP; a delay of 0 accepted, where the
  reference's smallest is 1), both mended. Step 23 now ends with eleven
  timed launches: the serial rule with delays 15, 4 and 1; the real
  scheduling with 1, 2, 4 and 8 chains; the serial rule with 8 chains; 64
  multiply-adds a round; 256 blocks of 256; and 262144 threads. Every
  chain's result is compared with the processor's, because a wrong
  scheduling word raises no exception.
- **Scheduling and shape measured (run 26, exit code 1: one variant gave a
  wrong result).** The nine kernels were right again. Then eleven timed
  launches of the multiply-add loop (16 a round, 1 000 000 rounds, a
  multiply-add counted as two operations, doorbell to completion mark, every
  chain's result compared with the processor's):

  | variant | threads | time | teraflops | results |
  |---|---|---|---|---|
  | serial rule, delay 15, 1 chain | 65536 (64 x 1024) | 225.981 ms | 9.280 | right |
  | serial rule, delay 1, 1 chain | 65536 | 94.883 ms | 22.102 | right |
  | serial rule, delay 4, 1 chain | 65536 | 92.600 ms | 22.647 | right |
  | NAK's real scheduling, 1 chain | 65536 | 190.290 ms | 11.021 | right |
  | NAK's real scheduling, 2 chains | 65536 | 194.989 ms | 10.755 | right |
  | NAK's real scheduling, 4 chains | 65536 | 193.574 ms | 10.834 | right |
  | NAK's real scheduling, 8 chains | 65536 | 193.871 ms | 10.817 | right |
  | serial rule, delay 1, 8 chains | 65536 | not measured | none | WRONG, all 8 chains |
  | NAK's real scheduling, 8 chains, 64 a round (250 000 rounds) | 65536 | 451.866 ms | 4.641 | right |
  | NAK's real scheduling, 8 chains | 65536 (256 x 256) | 150.264 ms | 13.956 | right |
  | NAK's real scheduling, 8 chains | 262144 (256 x 1024) | 583.691 ms | 14.372 | right |

  The wrong one finished (its completion mark was written) with every
  chain's word a little off (chain 0: `0x48d09485` for `0x48d0947d`); the
  host then waited its full 20 s for the right words, so its time is no
  measurement. Not explained: why the serial rule with a small delay is
  twice as fast as the real scheduling on one chain; why it is wrong with 8
  chains; why more chains change nothing under the real scheduling; why 64
  multiply-adds a round is less than half as fast as 16; why smaller blocks
  and more threads are faster.
- **Written after run 26, not yet run on the card: the baseline of the
  owner's "Disguised Bits" plan**, a matrix product in 32-bit floats on
  matrices big enough to time. `fpfill`: the card fills A and B itself by a
  rule the host can repeat (the host writes the card's memory a word at a
  time; 252 MiB would take minutes). `fpmatmul`: the product with 1, 2 or 4
  accumulators a thread and either scheduling, and `element`, by which the
  host computes any element of C in the kernel's own order. By a swarm
  (`swarm/gsp-baseline.txt`) and a mending run
  (`swarm/review-checks-baseline.txt`: the fill refuses a serial delay below
  15, because a too-early read there would store outside the region; the
  product refuses a block that does not divide the matrix). Step 23 now: the
  nine kernels, then for 1024, 2048 and 4096 square: A and B filled (42
  launches in all), and six timed products each (NAK's real scheduling with
  1, 2 and 4 accumulators; the serial rule with delay 15; with delay 4 and 1
  and 4 accumulators), blocks of 16 x 16 threads. Before each product the
  host overwrites 64 elements of C; after it, it compares them bit for bit
  with the processor's. The matrices lie at 0x10000000 upwards, between the
  graphics context's buffers and the range the firmware manages. The eleven
  variants of run 26 are no longer launched (they are in git: 7b9d521).
- **The baseline's first size measured; the run stopped at an MMU fault
  (run 27, exit code 1).** The nine kernels were right. The 252 MiB of
  matrices were mapped (129 page tables written) and the card filled A and B
  of the 1024 product itself (2 launches of 1048576 threads, the elements
  read back follow the rule). The 1024 x 1024 product, 1048576 threads in
  blocks of 16 x 16, 64 elements of C checked against the processor each
  time (2.1e9 operations, doorbell to completion mark):

  | scheduling | accumulators | time | teraflops | checked |
  |---|---|---|---|---|
  | NAK's real | 1 | 3.341 ms | 0.643 | 64 of 64 right |
  | NAK's real | 2 | 3.343 ms | 0.642 | 64 of 64 right |
  | NAK's real | 4 | 3.311 ms | 0.649 | 64 of 64 right |
  | serial, delay 15 | 1 | 3.926 ms | 0.547 | 64 of 64 right |
  | serial, delay 4 | 1 | none | none | MMU fault, channel stopped |

  FADD ran on the card for the first time here (2 and 4 accumulators) and
  was right. The fifth launch (serial rule, delay 4) raised
  MMU_FAULT_QUEUED and Xid 31, and the firmware stopped the channel; the 53
  launches after it (the 2048 and 4096 sizes) were not tried. The serial
  rule with a small delay has now failed twice (a wrong result in run 26, a
  fault here) and is taken out of the step.
- **THE BASELINE: the matrix product in 32-bit floats at three sizes (run
  28, exit code 0).** All 55 launches right: the nine kernels, 42 fills, and
  twelve timed products, each with 64 elements of C checked bit for bit
  against the processor. Blocks of 16 x 16 threads, one thread an element of
  C, doorbell to completion mark, a multiply-add counted as two operations,
  in the order launched:

  | size | scheduling | accumulators | operations | time | teraflops |
  |---|---|---|---|---|---|
  | 1024 | NAK's real | 1 | 2.1e9 | 3.331 ms | 0.645 |
  | 1024 | NAK's real | 2 | 2.1e9 | 3.348 ms | 0.641 |
  | 1024 | NAK's real | 4 | 2.1e9 | 3.295 ms | 0.652 |
  | 1024 | serial, delay 15 | 1 | 2.1e9 | 3.933 ms | 0.546 |
  | 2048 | NAK's real | 1 | 1.7e10 | 210.632 ms | 0.082 |
  | 2048 | NAK's real | 2 | 1.7e10 | 197.866 ms | 0.087 |
  | 2048 | NAK's real | 4 | 1.7e10 | 25.427 ms | 0.676 |
  | 2048 | serial, delay 15 | 1 | 1.7e10 | 30.686 ms | 0.560 |
  | 4096 | NAK's real | 1 | 1.4e11 | 405.267 ms | 0.339 |
  | 4096 | NAK's real | 2 | 1.4e11 | 188.347 ms | 0.730 |
  | 4096 | NAK's real | 4 | 1.4e11 | 181.878 ms | 0.756 |
  | 4096 | serial, delay 15 | 1 | 1.4e11 | 349.087 ms | 0.394 |

  The 1024 numbers repeat run 27's to within 1 %. Not explained, and not
  separated by this run: at 2048 the first two products took eight times as
  long as the next two, and at 4096 the first took twice as long as the
  second; the variants were launched in one fixed order, so the order (the
  first products at a new size) and the variant cannot be told apart. The
  loop that touches no memory reached 11 to 14 teraflops under the same
  scheduling (run 26); the product reaches 0.65 to 0.76.
- **The speed check of runs 25, 26 and 29 was too weak (run 29,
  `--scheduling`, exit code 1).** Fifteen launches of the one-chain
  multiply-add loop with varied scheduling words and thread counts. Two of
  them show that the check could not carry the numbers: the serial rule with
  delay 4 on 65536 threads as 256 blocks of 256 read 60.3 teraflops "with
  the right result", more than the card can do; and the same rule on 16384
  threads left the word `0x410fffaf` (about 9.0, what a few rounds of the
  loop give, not 1 000 000). In these kernels every thread stored its result
  at the same word, so the host saw only the last writer: threads that left
  the loop early were invisible whenever a later thread overwrote them.
  **So the teraflops of runs 25, 26 and 29 are not established**, the 22.6
  of the serial rule least of all; those of NAK's real scheduling (10 to 14)
  were never contradicted but were checked no better. As read in run 29, for
  the record only: real scheduling 10.4; serial delay 4 22.7, delay 8 22.7,
  delay 12 11.8; yield bit on: real 18.6, serial 19.0; serial barriers with
  real delays 11.0; 256 x 256: real 14.1, serial 60.3; 16384 threads: real
  5.5, serial wrong; 1048576 threads: real 13.8, serial 30.1; real with
  delays cut to 4: 22.2; real with all delays 1: 22.0. The matrix products
  of runs 27 and 28 are not touched by this: there 64 different threads'
  elements were checked. The study is rebuilt so that every thread stores at
  a word of its own, which the host overwrites before and reads after.
- **The scheduling study with every thread checked (run 30,
  `--scheduling`, exit code 1: nine variants computed wrongly, as the study
  was built to find out).** The multiply-add loop on registers, one chain,
  16 a round, 1 000 000 rounds, each thread storing at a word of its own;
  the host read every thread (every 16th of a million). In the order
  launched:

  | variant | threads | time | teraflops | threads right |
  |---|---|---|---|---|
  | NAK's real scheduling | 65536 (64 x 1024) | 512.960 ms | 4.088 | all 65536 |
  | serial rule, delay 15 | 65536 | 213.832 ms | 9.807 | all 65536 |
  | real, yield bit on every instruction | 65536 | no measurement | | 18432 of 65536 |
  | serial barriers, real delays | 65536 | 200.584 ms | 10.455 | all 65536 |
  | real | 65536 (256 x 256) | 155.571 ms | 13.480 | all 65536 |
  | real | 16384 (16 x 1024) | 100.204 ms | 5.232 | all 16384 |
  | real | 1048576 (1024 x 1024) | 2316.537 ms | 14.485 | all 65537 read |
  | real | 1048576 (4096 x 256) | 2261.511 ms | 14.837 | all 65537 read |
  | serial rule, delay 12 | 65536 | no measurement | | 20224 of 65536 |
  | serial rule, delay 8 | 65536 | no measurement | | 45312 of 65536 |
  | serial rule, delay 4 | 65536 | no measurement | | 17920 of 65536 |
  | serial, delay 4, yield bit | 65536 | no measurement | | 16146 of 65536 |
  | serial, delay 4 | 65536 (256 x 256) | no measurement | | 32798 of 65536 |
  | serial, delay 4 | 16384 | no measurement | | 8073 of 16384 |
  | real, delays above 4 cut to 4 | 65536 | no measurement | | 29376 of 65536 |
  | real, every delay 1 | 65536 | MMU fault, channel stopped | | 0 of 65536 |

  The wrong threads mostly stored `0x410fffaf` (8.999923), which is the
  number after exactly one round of 16 multiply-adds: they left the loop
  after its first round. Some stored nothing at all. Every variant that was
  wrong gives the compare (ISETP) a delay below the 13 cycles NAK's real
  scheduling puts between it and the branch, or sets the yield bit; every
  variant that keeps 13 or more there and no yield bit was right. Not
  explained: the first launch (4.1 teraflops) is the same kernel and rule as
  later ones that reach 10 to 15; as in run 28, the first timed launch of a
  kind was the slow one. Established by this run for the register loop:
  9.8 to 14.8 teraflops with every thread checked.
- **Written after run 30, not yet run on the card: the first run of the
  owner's "Disguised Bits"** (`vi0os card boot --yes --tickets`). The idea
  and its plan are the owner's: weights travel as tickets of 2 or 4 bits
  (indices into a codebook) in 128-bit bags of one fixed layout, one 128-bit
  load a bag, each ticket swapped for its value in registers right before
  the multiply, nothing decoded written back. Modules, by Bottle Box swarms
  from Mesa's NAK and mended: `sm70bits` (right shift, AND/OR/XOR, select,
  64- and 128-bit loads, shared-memory load and store, conversions), `bags`
  (packing, codebooks, the host's row sums, bytes moved), `ticketbase` (the
  bags and the plain weights made on the card, the plain product),
  `ticketmv` (way 4a: the codebook in each block's shared memory; way 4b:
  four values in registers chosen by selects, 2-bit tickets), `ticketlut`
  (way 4c: a table of x[j] times every codebook value, then only lookups and
  adds). The run: five probes that try the new instructions one at a time;
  then y = W * x for 65536 rows of 4096 weights, one thread a row, W made on
  the card by a word rule; for 4-bit and for 2-bit tickets: the bags decoded
  to plain floats (1 GiB), the plain product, 4a, (4b for 2 bits,) the table
  and 4c, each timed, each with 4097 rows (every 16th and the last)
  overwritten before and compared bit for bit with the processor after.
  Bytes of W moved for this matrix: plain 1024 MiB, 4-bit bags 128 MiB,
  2-bit bags 64 MiB. Instructions for one bag: 4a 142 (4-bit) and 278
  (2-bit), 4b 534, 4c 165 and 325; registers a thread: plain 24, 4a 58 and
  90, 4b 90, 4c 19. All scheduled by the serial rule with delay 15. The
  codebook is uniform from -1 to 1 and the tickets pseudo-random: this run
  measures speed and exactness of the decode, not a model's accuracy.
- **DISGUISED BITS, THE FIRST RUN (run 31, `--tickets`, exit code 0): all
  27 launches right.** The five probes: the 128-bit load, the right shift
  and AND/OR/XOR, shared-memory store and load, the select and FMUL all run
  on the card as `sm70bits` and `sm70fp` encode them. The card made x, the
  bags (128 MiB) and, from the bags, the plain weights (1 GiB). Then y = W *
  x, 65536 rows of 4096 weights, one thread a row in blocks of 256, 4
  accumulators, serial scheduling with delay 15, doorbell to completion
  mark; 4097 rows of each product (every 16th and the last) overwritten
  before and compared bit for bit with the processor after, all right every
  time. In the order launched:

  | tickets | way | W moved | time |
  |---|---|---|---|
  | (4-bit matrix) | plain 32-bit floats | 1024 MiB | 303.573 ms |
  | 4 bits | 4a, codebook in shared memory | 128 MiB | 7.542 ms |
  | 4 bits | 4c, the table made (4096 x 16 entries) | | 0.456 ms |
  | 4 bits | 4c, lookups and adds | 128 MiB | 24.112 ms |
  | (2-bit matrix) | plain 32-bit floats | 1024 MiB | 305.842 ms |
  | 2 bits | 4a, codebook in shared memory | 64 MiB | 0.900 ms |
  | 2 bits | 4b, four values in registers, selects | 64 MiB | 6.497 ms |
  | 2 bits | 4c, the table made (4096 x 4 entries) | | 0.363 ms |
  | 2 bits | 4c, lookups and adds | 64 MiB | 5.720 ms |

  What these numbers do not yet show. (1) The plain product here is very
  slow for what it does: 5.4e8 operations in 304 ms is 0.002 teraflops,
  where the matrix product of run 28 reached 0.65 to 0.76 under better
  scheduling and another layout (there the threads of a block read
  neighbouring addresses; here each thread streams a 16 KiB row of its own
  through 4 KiB pages). So the ratios to "plain" say as much about this
  plain kernel as about the tickets; a fair product to beat is not built
  yet. (2) The launch itself costs a few tenths of a millisecond (run 25:
  0.24 ms for a small job), which is a large part of the 0.9 ms. (3) 4a at 4
  bits (7.5 ms) and at 2 bits (0.9 ms) execute about the same number of
  instructions a row; why they differ eightfold is not known, and in runs 28
  and 30 the first timed launch of a kind was the slow one. (4) The tickets
  are pseudo-random and the codebook uniform: nothing here is about a
  model's accuracy.
- **Written after run 31, not yet run on the card: the proper run of
  Disguised Bits** (`vi0os card boot --yes --proper`), to say what each way
  sustains. Three changes from run 31. (1) Every way is launched as 8
  kernels with one doorbell, each writing a y of its own and each checked;
  the time runs to the last one's completion mark, so the launch's own cost
  is spread over eight products. The launch loop of step 23 can now do
  this; kernels with the same words share a code slot. (2) Every way is
  done three times and all three are reported. (3) The owner's "many roads":
  `roads` (by a swarm, `swarm/gsp-roads.txt`; the mending run found no
  issue) builds the plain product, the shared-memory ticket product (4a) and
  the decode on an interleaved layout, where the 32 threads of a warp read
  one unbroken 512 bytes at each step instead of 16 bytes each from 32 rows;
  both layouts run on the very same matrix. Of every product 1025 rows
  (every 64th and the last) are overwritten before and compared bit for bit
  after. 281 launches in all; 4-bit and 2-bit tickets; rows: plain, 4a, (4b
  at 2 bits,) 4c; interleaved: plain, 4a.
- **DISGUISED BITS, THE PROPER RUN (run 32, `--proper`, exit code 0): all
  281 launches right, every product checked.** Several kernels with one
  doorbell work. y = W * x, 65536 rows of 4096 weights, one thread a row in
  blocks of 256, 4 accumulators, serial rule with delay 15. Each figure is 8
  products launched with one doorbell (4.3e9 operations at two a weight),
  timed to the last completion mark; 8 x 1025 rows compared bit for bit with
  the processor each time, all right. Three times each, in the order run:

  | tickets | layout | way | time 1 | time 2 | time 3 | teraflops (1, 2, 3) |
  |---|---|---|---|---|---|---|
  | (4-bit matrix) | rows | plain 32-bit floats | 1637.8 ms | 1507.1 ms | 1507.4 ms | 0.003, 0.003, 0.003 |
  | 4 bits | rows | 4a, shared-memory codebook | 53.1 ms | 60.2 ms | 128.5 ms | 0.081, 0.071, 0.033 |
  | 4 bits | rows | 4c, lookups and adds | 171.1 ms | 14.7 ms | 21.9 ms | 0.025, 0.291, 0.196 |
  | (4-bit matrix) | interleaved | plain 32-bit floats | 270.7 ms | 17.4 ms | 36.9 ms | 0.016, 0.246, 0.116 |
  | 4 bits | interleaved | 4a | 110.7 ms | 106.4 ms | 106.5 ms | 0.039, 0.040, 0.040 |
  | (2-bit matrix) | rows | plain 32-bit floats | 1633.2 ms | 1507.8 ms | 1507.3 ms | 0.003, 0.003, 0.003 |
  | 2 bits | rows | 4a | 5.064 ms | 4.984 ms | 4.980 ms | 0.848, 0.862, 0.862 |
  | 2 bits | rows | 4b, selects | 39.1 ms | 47.4 ms | 81.6 ms | 0.110, 0.091, 0.053 |
  | 2 bits | rows | 4c | 89.3 ms | 94.7 ms | 94.8 ms | 0.048, 0.045, 0.045 |
  | (2-bit matrix) | interleaved | plain 32-bit floats | 277.5 ms | 214.6 ms | 17.4 ms | 0.015, 0.020, 0.247 |
  | 2 bits | interleaved | 4a | 5.048 ms | 4.974 ms | 16.337 ms | 0.851, 0.864, 0.263 |

  Stable over the three times (within 2 % after the first): the plain
  product in rows (0.003), 4a at 2 bits in rows (0.86), 4a at 4 bits
  interleaved (0.040), 4c at 2 bits (0.045). The other seven change by a
  factor of 2 to 16 between identical launches of identical kernels; why is
  not known, and nothing in this run separates causes (the host's polling,
  the card's own clocks or power states, what ran before). So this run does
  not give one stable figure for every way. What it does establish: every
  way computes rightly under a sustained load; the plain product at its best
  time is 86 times faster interleaved than in rows (17.4 ms against 1507
  ms); the fastest stable way is 4a with 2-bit tickets in rows, 4.98 ms for
  eight products (0.62 ms a product), 3.5 times faster than the plain
  product's best time and 300 times faster than the plain product in rows.
- **THE BENCHMARK (run 33, `--bench`, exit code 0): the float product and
  the ticket product side by side, by the card's own clock.** Every way is
  104 launches with one doorbell; the completion mark of each is asked for
  as four words (`RELEASE0_STRUCTURE_SIZE_SEMAPHORE_FOUR_WORDS`), and the
  card writes the word, a zero, and a 64-bit time in nanoseconds (it rises
  from mark to mark, and the 103 differences add up to the host's own
  measure of the whole chain to within 2 %: 19084 ms against 19532 ms). The
  time of a launch is its mark's time minus the one before; the figure is
  the median of the 103. The launches write in turn to 4 results (matrix
  product) or 8 (vector product); the elements the host reads were
  overwritten before the chain and are bit for bit the processor's after it
  in every result (256 elements, or 8200 rows), so the last launch into each
  result is checked and all 104 run the same code. W is the same matrix for
  the float and the ticket product: made on the card as bags, decoded on the
  card for the float product. A multiply-add counts as two operations.

  Matrix product C = W * X, 4096 x 4096 x 4096, blocks of 16 x 16 threads:

  | way | scheduling | median | teraflops | fastest to slowest |
  |---|---|---|---|---|
  | float, tuned (4 accumulators) | NAK's real | 185.274 ms | 0.742 | 182.574 to 188.702 ms |
  | float (4 accumulators) | serial, delay 15 | 332.699 ms | 0.413 | 332.536 to 332.832 ms |
  | tickets, 4 bits (W is 8 MiB, not 64) | serial, delay 15 | 248.510 ms | 0.553 | 248.406 to 249.033 ms |
  | tickets, 2 bits (W is 4 MiB) | serial, delay 15 | 246.681 ms | 0.557 | 246.554 to 247.191 ms |

  Matrix times vector y = W * x, 65536 rows of 4096 weights, one thread a row:

  | way | scheduling | median | teraflops | fastest to slowest |
  |---|---|---|---|---|
  | float, interleaved (W is 1024 MiB) | serial, delay 15 | 2.267 ms | 0.237 | 1.179 to 2.672 ms |
  | tickets, 2 bits (W is 64 MiB) | serial, delay 15 | 0.615 ms | 0.872 | 0.569 to 0.658 ms |
  | tickets, 4 bits (W is 128 MiB) | serial, delay 15 | 0.982 ms | 0.547 | 0.757 to 2.025 ms |

  The ticket kernels can only be scheduled by the serial rule so far
  (`sm70timed` does not know the instructions of `sm70bits`), so the tuned
  float product has a scheduling the ticket product does not have yet.
- **Written after run 33, not yet run on the card: the full benchmark**
  (`vi0os card boot --yes --full`). Square matrix products of 4096 and 8192
  for three kernels: PLAIN (the float product as first written: one
  accumulator, serial rule), TUNED (several accumulators, NAK's real
  scheduling) and GLADIATOR (the owner's Disguised Bits on top of the tuned
  product: tickets, codebook in shared memory, NAK's real scheduling, which
  `sm70timed` can now give the ticket kernels: it asks `sm70bits` for the
  registers of the instructions it did not know; for the 4-bit ticket
  product the delays then add up to 596 cycles where the serial rule has
  3615). Best settings: each kernel is launched 12 times in each of its
  settings (block shapes 16x16, 32x8, 32x32, 8x32; 2 or 4 accumulators; 2-
  or 4-bit tickets) on the 4096 matrices, and for each size the 104-launch
  chain uses the setting whose median was best and whose result was right
  (a launch can now choose its kernels by what earlier launches measured).
  Timed by the card's clock, medians of 103, four results checked a chain,
  and each figure also as a share of 29 teraflops. The gladiator with the
  real scheduling has never run, so it goes last, after the gladiator with
  the serial rule has been measured the same way. 1212 launches.
- **THE FULL BENCHMARK (run 34, `--full`): square matrix products of 4096
  and 8192, plain, tuned and gladiator.** The program was ended from outside
  (exit code 0xC000013A, a closed window or Ctrl+C) during the last chain,
  the gladiator with the real scheduling at 8192, so that one figure is
  missing and the log has no closing summary; the 31 chains before it all
  finished and every checked element was bit for bit the processor's.
  Timed by the card's own clock, medians of 103 launches (settings: of 11),
  a multiply-add counted as two operations, shares of 29 teraflops:

  | size | kernel | best setting | median | teraflops | of 29 |
  |---|---|---|---|---|---|
  | 4096 | PLAIN float | blocks 32 x 8 | 342.428 ms | 0.401 | 1.38 % |
  | 4096 | TUNED float | 4 accumulators, blocks 16 x 16 | 184.175 ms | 0.746 | 2.57 % |
  | 4096 | GLADIATOR, serial rule | 2-bit tickets, blocks 16 x 16 | 246.590 ms | 0.557 | 1.92 % |
  | 4096 | GLADIATOR on the tuned product (real scheduling) | 2-bit tickets, blocks 16 x 16 | 228.118 ms | 0.602 | 2.08 % |
  | 8192 | PLAIN float | blocks 32 x 8 | 3745.272 ms | 0.294 | 1.01 % |
  | 8192 | TUNED float | 4 accumulators, blocks 16 x 16 | 1925.139 ms | 0.571 | 1.97 % |
  | 8192 | GLADIATOR, serial rule | 2-bit tickets, blocks 16 x 16 | 2894.716 ms | 0.380 | 1.31 % |
  | 8192 | GLADIATOR on the tuned product | | not measured (the program was ended) | | |

  Every chain's fastest and slowest launch lie within 1 % of its median.
  The gladiator with NAK's real scheduling ran for the first time and was
  right in all six of its settings and in its 4096 chain. The settings
  tried on 4096 (medians of 11): plain 0.393 (16x16), 0.402 (32x8), 0.261
  (32x32), 0.381 (8x32); tuned with 4 accumulators 0.749, 0.650, 0.580,
  0.494 and with 2 accumulators 0.723, 0.648, 0.510, 0.491 in the same
  order of shapes; gladiator serial 2-bit 0.557, 0.539, 0.353 and 4-bit
  0.554, 0.535, 0.351 (16x16, 32x8, 32x32); gladiator real scheduling 2-bit
  0.602, 0.580, 0.381 and 4-bit 0.598, 0.576, 0.378.
- **THE STEADY RUN (run 35, `--steady`, exit code 0): stable throughput at
  8192 x 8192, each kernel without a pause.** The product cut into 8 bands
  of 1024 rows, each a launch; one doorbell a kernel (170, 330 and 340
  launches: 78.9 s, 79.3 s and 115.3 s by the card's clock); throughput in
  60 one-second windows after 10 s of warm-up, from the card's time in every
  mark; 64 elements of C compared bit for bit with the processor after each
  chain, all right. A multiply-add counts as two operations.

  | kernel | median | lowest | highest | counter rate | of 29.15 | of the peak at that rate |
  |---|---|---|---|---|---|---|
  | PLAIN float (blocks 32 x 8) | 0.2943 | 0.2933 | 0.2951 | 2739.5 MHz | 1.01 % | 0.91 % of 32.26 |
  | TUNED float (4 accumulators, 16 x 16, real scheduling) | 0.5700 | 0.5694 | 0.5712 | 2731.0 MHz | 1.96 % | 1.77 % of 32.16 |
  | GLADIATOR (2-bit tickets on the tuned product) | 0.4042 | 0.4031 | 0.4043 | 2735.0 MHz | 1.39 % | 1.25 % of 32.21 |

  (teraflops.) The counter rate: a launch of one thread before and after
  each chain stored the 64-bit cycle counter read with CS2R (system value
  0x50; the instruction ran on the card for the first time and as NAK
  encodes it); the rate is the counter's advance divided by the card's own
  time between those launches' marks (80.3 s, 80.2 s, 117.2 s). It comes out
  above the 2475 MHz that 29.15 teraflops stands for (5888 cores x 2 x
  2475.4 MHz), so either the card's cores run faster than that here or the
  counter does not tick once a core clock cycle; which, this run cannot say.
  At the first probe the counter stood at what 0.54 s of that rate gives, so
  it does not run from power-on. The figures agree with run 34's chains at
  8192 (plain 0.294, tuned 0.571). The gladiator on the tuned product, not
  measured at 8192 before, is slower than the tuned float product there.
- **BENCH_STABLE, first run (run 36, `scripts/bench_stable.ps1`, exit code 1):
  every figure flagged "not a measurement" by the run's own end check; the
  clock not measured.** All 14 verification launches before timing and all
  14 comparisons after the 70 s were bit for bit the processor's (64 of 64
  words each). The end check also demands that every completion mark's card
  time is greater than the one before; no other term of it can have failed
  (no trouble reported, all launches done, the words right), so two marks
  carried times that were not increasing. Which two, the log does not hold;
  the samples are tight, so it is not among the kernel's own launches in the
  measured window. Because of the flag the cycle counter was not read.

  | kernel (one launch = the whole kernel) | 4096: median (lowest..highest) | 8192: median (lowest..highest) |
  |---|---|---|
  | PLAIN float matmul | 0.4007 (0.3990..0.4024) | 0.2938 (0.2935..0.2942) |
  | TUNED float matmul | 0.7589 (0.7575..0.7613) | 0.5677 (0.5670..0.5688) |
  | GLADIATOR matmul, 2-bit on tuned | 0.6013 (0.6001..0.6016) | 0.4019 (0.4019..0.4023) |
  | GLADIATOR matmul, 4-bit on tuned | 0.5986 (0.5974..0.5994) | 0.3997 (0.3993..0.4001) |
  | FMA loop on registers, 1 chain | 14.8409 (14.8325..14.9758) | 14.8987 (14.8975..14.9000) |
  | FMA loop on registers, 4 chains | 16.4222 (16.4172..16.5748) | 16.4931 (16.4917..16.4946) |
  | FMA loop + tickets, 1 chain | 4.0116 (4.0099..4.0127) | 4.0087 (4.0083..4.0090) |

  (teraflops; samples are whole launches after 10 s of warm-up: 16 to 450 a
  row. For the gladiators real and effective operations are the same number.)
  The loop with tickets ran on the card for the first time and was right.
- **LIGHTNING step 1, one kernel at one size (run 37, `scripts/lightning_one.ps1`):
  the register-tiled float product (`tilemm`), tile 8 x 8 a thread, blocks of
  16 x 16, 8192 x 8192 x 8192: median 2.8253 teraflops (2.8145..2.8403; 155
  whole launches over 60 s after 10 s of warm-up), 9.69 % of 29.15; the cycle
  counter's rate 2764.3 MHz (8.68 % of the 32.55 that rate gives).** The tuned
  product (one element a thread) gave 0.5677 at this size in run 36. One launch
  before timing and the same 64 elements after the 70 s were bit for bit the
  processor's.
  The flag of run 36 diagnosed with values: of 185 pairs of marks one was not
  in order, the last: the closing clock probe's mark (226831892480 ns) is 5.7 ms
  EARLIER than the mark of the kernel launch sent before it (226837587968 ns).
  So a launch can end before the one sent before it: the card starts the next
  launch while the last blocks of the one before still run. Every mark of the
  kernel's own launches rose. The end check now leaves the closing probe out
  (nothing measured uses its order); the figure above carried the old flag.
- **The gladiator on the 4-chain loop (run 38, `scripts/fed_one.ps1`, exit
  code 0): `fedloop`, 4-bit tickets, each weight opened once a tile and used
  64 times, the next bag asked ahead, 8192 x 8192 threads: median 13.5455
  teraflops (13.5449..13.6816; 370 whole launches over 60 s after 10 s of
  warm-up), 46.47 % of 29.15; the champion (the 4-chain loop alone) is 16.49,
  so 2.94 below it (17.9 %).** Real and effective operations are the same
  number. The cycle counter's rate 2733.8 MHz. One launch before timing and
  the same 64 threads after the 70 s were bit for bit the processor's; the
  run was not flagged (the end check without the closing probe, whose mark
  was again the one out of order, 0.1 ms early). The kernel of run 36 that
  opened a ticket before every multiply-add gave 4.01.
- **The lossless gladiator, first try on the card (run 39,
  `scripts/lossless_one.ps1`, exit code 1): the verification launch was
  wrong and the card stopped the channel; nothing was timed.** BF16 weights
  of 8192 x 8192 (test weights: random sign and mantissa, exponents of a bell
  shape) coded to 10.566 bits a weight; the host wrote the 21.5 MB stream,
  the offsets and the table into the card's memory in 4.5 s. The kernel's
  launch did not finish in 60 s; the firmware reported Xid 13, "Graphics SM
  Warp Exception: Misaligned Address", on every SM; all 64 rows checked
  differed from the processor's. The kernel's only load whose address is not
  always a multiple of its size was the 64-bit load of two stream words at
  4 * (bit position / 32): a multiple of 4, of 8 only half the time. So the
  card demands that a 64-bit load's address is a multiple of 8 (inferred from
  the exception's name and that one load; the exception does not name the
  instruction). Fixed: two 32-bit loads; the interpreter now refuses a load
  of n words at an address that is not a multiple of 4 n bytes.
- **The lossless gladiator on the card (run 40, `scripts/lossless_one.ps1`):
  BIT-EXACT, and slow: 5.36 ms a product of 8192 x 8192 times a vector
  (median of 11016 launches over 60 s after 10 s of warm-up; by counting,
  183.6 products a second = 5.45 ms), 0.0250 teraflops, 0.09 % of 29.15.**
  One launch before timing and the same 64 rows after the 70 s were bit for
  bit the processor's sum over the UNCOMPRESSED BF16 weights. 10.566 bits a
  weight on the test weights (random sign and mantissa, exponents of a bell
  shape: not a model's). Weights really loaded: 16.5 GB/s (stream and plane);
  as uncompressed BF16: 25.0 GB/s (5.0 % of 504). The cycle counter's rate
  2756.0 MHz. The funnel shift by a register, the OR of two registers and the
  kernel with two 32-bit stream loads ran right on the card for the first
  time. The run's end check flagged it: of 12826 pairs of marks three were
  not in order, launches 2 and 3 (0.3 ms and 0.9 ms EARLIER than the launch
  before them, in the first 0.2 s, inside the warm-up) and the closing probe;
  with 8 launches waiting the card ends launches out of order now and then.
  The samples range from 0.0134 to 0.0618 teraflops for the same reason (a
  sample is the time between two marks); the count over the 60 s does not
  depend on the order and agrees with the median within 2 %.
- **LIGHTNING on the card (run 42, `scripts/lightning.ps1`; run 41 had
  stopped before any launch, the launch regions running into the graphics
  context's addresses): the Lightning matmul (`lightmm`: shared-memory tiles
  in two buffers, a fetch crew and workers, one barrier a tile) at 8192 x
  8192 x 8192, best right setting: median 8.6754 teraflops (8.6247..8.6782;
  473 whole launches over 60 s after 10 s of warm-up), 29.76 % of 29.15; the
  champion (the 4-chain loop on registers) is 16.49, so 7.81 below it
  (47.4 %).** The setting: tile 8 x 8 a worker, workers 16 x 8, 32 fetchers,
  depth 16, a block for each block of C. Bit for bit the processor's in its
  12 sweep launches and after the 70 s; not flagged; the cycle counter's rate
  2654.4 MHz. THE BLOCK BARRIER RAN ON THE CARD FOR THE FIRST TIME AND WORKS
  as the reference encodes it (barrier count 1 in the launch descriptor):
  all six settings without a queue were right. Their sweeps (teraflops, 11
  launches each): 8 x 8 / 8 x 8 / 32 / 16: 8.30; 8 x 8 / 8 x 4 / 32 / 16:
  6.46; 4 x 4 / 16 x 8 / 32 / 16: 5.88; 8 x 8 / 8 x 8 / 32 / depth 32: 6.89;
  8 x 4 / 16 x 8 / 64 / 16: 8.18; 8 x 8 / 16 x 8 / 32 / 16: 8.76.
  ALL TWELVE SETTINGS WITH THE WORK QUEUE WERE WRONG (elements of C wrong or
  never written; no exception from the card): the persistent kernel does not
  do its work on the card, so the times of those launches measure nothing.
  What it uses and the others do not: the atomic add, instructions with an
  execution predicate (the atomic add, a NOP, a shared store, EXIT), and the
  jump back to the item loop; which of them fails, this run does not say.
- **The work queue's parts asked one by one (run 43, `scripts/queue_probe.ps1`,
  16 blocks of 64 threads each, every word read back):** RIGHT on the card,
  1024 of 1024 words each: (1) the atomic add (every thread got a different
  number 0..1023, the counter ended at 1024); (2) a global store with an
  execution predicate; (3) a shared store with a predicate, a barrier, and
  all threads reading it; (4) EXIT with a predicate; (5) the atomic add with
  a predicate (the counter ended at 16). WRONG: (6) the queue's loop in
  small: the counter ended right (28 = 12 numbers + 16 blocks), threads
  0..31 of every block stored every number's word, threads 32..63 of every
  block stored NOTHING (384 words untouched, none wrong): the second warp
  left the loop before its first store. So no single instruction is at
  fault; what differs from probe 3 is the atomic add before the barrier, the
  exit check and the jump back.
- **The queue's loop varied (run 44, `scripts/queue_probe.ps1`): the fault
  is not in the loop's instructions but in the BARRIER, and it is a race.**
  Probes 1 to 5 right again, probe 6 wrong again in the same way. Of eight
  variants of probe 6 (one pass or the loop; the taker's instructions and the
  exit by predicates or by branches; the item's register set to 0 first or
  not) three were right and five wrong, with no pattern in what was varied:
  the very loop that was wrong as probe 6 was right as a variant. What every
  thread read as the item on its first pass after the barrier was logged: in
  the wrong runs the two warps of a block read DIFFERENT words (block 0:
  threads 0..31 read 2, threads 32..63 read 0x12; with one pass only 16
  numbers exist, so 0x12 is a word left in shared memory by an earlier
  launch): the second warp read shared memory before the first warp's store,
  so it had passed the barrier before the first warp arrived. The barrier
  as VO writes it (the reference's bare opcode, yield, wait for every
  scoreboard barrier) does not always hold a warp back. That the Lightning
  product without a queue was right in run 42 then rests on its timing.
- **THE BARRIER'S SCHEDULING WORD (run 45, `scripts/queue_probe.ps1`): a
  barrier holds a warp back only with the right scheduling word.** A test
  luck cannot pass (one warp of each block stores a marker, counts to 20000
  and stores the good word; the other warp waits at the barrier; all 1024
  threads read the word after it), eight launches: with the word "delay 6,
  yield, nothing written, read or waited on" all 1024 threads read the good
  word in 4 of 4 launches (the slow warp the first or the second, bit 80 of
  the instruction set or not); with VO's word until now (the delay NAK's
  scheduling gave, yield, and "wait for every scoreboard barrier", mask
  0x3F) the 512 threads of the warp that arrived first read the MARKER in 4
  of 4 launches: they were not held. Bit 80 makes no difference. Which of
  the two (the wait mask or the delay) breaks it, the run does not separate;
  `sm70sync::finish` now gives every barrier exactly the word that held.
  The Lightning product of run 42 was built with the word that does not
  hold.
- **LIGHTNING with the barrier that holds (run 46, `scripts/lightning.ps1`,
  exit code 0): ALL 18 SETTINGS RIGHT, the work queue included; the best,
  measured as bench_stable measures: median 8.6279 teraflops (8.5779..8.6311;
  471 whole launches over 60 s after 10 s of warm-up) for 8192 x 8192 x 8192,
  29.60 % of 29.15; the champion is 16.49, so 7.86 below it (47.7 %).** The
  setting: tile 8 x 8 a worker, workers 16 x 8, 32 fetchers, depth 16, a
  block for each block of C. Bit for bit the processor's in all 12 sweep
  launches of every setting and after the 70 s; the cycle counter's rate
  2642.6 MHz. The sweeps (teraflops, median of 11 launches; a block for each
  block of C / 184 persistent blocks / 368): 8 x 8, 8 x 8 workers: 8.30 /
  8.21 / 8.22; 8 x 8, 8 x 4: 6.47 / 5.96 / 5.66; 4 x 4, 16 x 8: 5.88 / 5.92 /
  5.89; 8 x 8, 8 x 8, depth 32: 6.87 / 6.87 / 6.87; 8 x 4, 16 x 8, 64
  fetchers: 8.14 / 7.94 / 7.95; 8 x 8, 16 x 8: 8.73 / 8.71 / 8.71. The work
  queue (the persistent kernel) neither gains nor loses beyond 3 % except
  with 32 workers a block, where it loses 8 to 13 %. The figure is the same
  as run 42's (8.68) within 0.6 %: the barrier's word changed correctness
  with the queue, not the speed.
- **The gladiators DECODING on the 4-chain loop (run 47,
  `scripts/fed_decode.ps1`, exit code 0): every weight from a ticket loaded
  from memory and used once; 8192 x 8192 threads, 16384 multiply-adds a
  thread; medians over 60 s after 10 s of warm-up:** 2-bit tickets 3.8911
  teraflops (3.8647..3.9127, 106 launches), 13.35 % of 29.15; 4-bit 3.6772
  (3.6770..3.6773, 101), 12.61 %; 8-bit 2.4893 (2.4891..2.4895, 68), 8.54 %.
  The champion (the loop alone) is 16.49. All bit for bit the processor's
  before and after. The kernel that opened a ticket before every multiply-add
  from registers (run 36, no memory) gave 4.01. Bytes of tickets asked for by
  the loads: 486, 919 and 1245 GB/s; the last two are above the card's memory
  bandwidth (504 GB/s), so most of these loads are served from the card's
  caches (the threads go round the same 128 MiB of bags): they are not memory
  traffic. The cycle counter's rate read 2715.0 and 2608.3 MHz for the first
  two and 7934.8 MHz for the 8-bit run: that last value is not believable
  (nothing else has read above 2765) and is unexplained.
- **THE PRODUCT ON THE CHAMPION LOOP (run 48, `scripts/champmm.ps1`, exit
  code 0): `champmm` at 8192 x 8192 x 8192, the best setting measured as
  bench_stable measures: median 9.6196 teraflops (9.5884..9.6636; 525 whole
  launches over 60 s after 10 s of warm-up), 33.00 % of 29.15; the champion
  (the loop alone) is 16.49, so 6.87 below it (41.7 %). The fastest real
  matrix product so far (Lightning: 8.63).** The setting: tile 4 x 4 a
  thread, 16 x 16 threads a block (a block of C of 64 x 64), shared tiles 16
  steps deep, 8 steps a run of multiply-adds. All 8 settings were bit for
  bit the processor's in their 12 sweep launches, and the best after the 70
  s. The 128-bit shared load ran on the card for the first time and is
  right. Sweeps (teraflops, median of 11 launches): 8 x 8, 16 x 16, depth
  16: 9.39; 8 x 8, 16 x 16, depth 8, groups of 4: 8.44; 8 x 8, 8 x 16: 9.24;
  8 x 8, 8 x 8: 8.21; 8 x 4, 16 x 16, depth 16: 8.22; 4 x 4, 16 x 16, depth
  16: 9.77; 4 x 8, 16 x 16, depth 16: 6.85 (the first setting's sweep line is
  in the log). The cycle counter's rate 2511.9 MHz.
- **WHERE THE TIME GOES in the gladiator feeding the loop (run 49,
  `scripts/feed_time.ps1`), counted inside the kernel (every thread reads its
  SM's cycle counter at the end of each stage; thread 0 of 256 blocks added
  up): 2-bit tickets as before (a shift, an AND and a shared lookup a
  ticket), every weight used once, 8192 x 8192 threads: FEEDING (the bag
  asked from memory and its 64 tickets opened) 84.9 % of a thread's cycles,
  the multiply-adds 15.1 %, setup 0.04 %, the store 0.01 %** (444053 and
  78725 of 523072 cycles a thread; the same within 0.1 % in the launch
  before timing and after the 70 s). With the timing in it the kernel gave
  3.8584 teraflops (3.89 without, run 47): 0.570 s a launch, of which 0.484 s
  feeding and 0.086 s multiply-adds. Bit for bit the processor's.
  The kernel WITH THE BYTE TABLE (four tickets opened by one 128-bit shared
  lookup) was wrong and the card stopped the channel: Xid 13, "Misaligned
  Register". Its 128-bit shared loads wrote four registers from R30 on; every
  128-bit load that had run right before wrote registers from a multiple of 4.
  So a load of n words needs destination registers that start at a multiple
  of n (inferred from the exception's name and that one difference). Fixed:
  the weights start at R32; the interpreter refuses a wide load into
  registers that are not aligned. The two kernels with weights used 64 times
  were not reached.
- **The 2-bit gladiator on the 4-chain loop, timed inside the kernel (run 50,
  `scripts/feed_time.ps1`, exit code 0), 8192 x 8192 threads, all four bit
  for bit the processor's:**

  | kernel | teraflops (median) | feeding | multiply-adds | setup |
  |---|---|---|---|---|
  | as before, each weight used once | 3.8584 | 84.80 % | 15.14 % | 0.05 % |
  | byte table, each weight used once | 3.1925 | 80.14 % | 19.24 % | 0.61 % |
  | as before, each weight used 64 times | 13.7010 | 8.99 % | 90.29 % | 0.66 % |
  | byte table, each weight used 64 times | 13.8491 | 4.16 % | 93.88 % | 1.90 % |

  (shares of a thread's cycles, thread 0 of 256 blocks.) THE BYTE TABLE MADE
  THE DECODE CASE SLOWER, 3.19 against 3.86: a thread's cycles rose from
  522417 to 663112, in feeding (442999 to 531414) and in the multiply-adds
  (79119 to 127611; the multiply-adds are the first to use the looked-up
  weights, so the lookups' wait lands there). Not measured, inferred: the old
  way looks up 4 codebook words, which all threads of a warp share (one
  broadcast); the table's 128-bit lookups go to 256 different 16-byte
  entries, spread over all 32 banks, so a warp's lookup is served in several
  passes (bank conflicts). With weights used 64 times feeding is 4 to 9 % and
  the multiply-adds 90 to 94 %, and the kernel still gives 13.7 to 13.8
  against the loop alone's 16.49: the gap is in the multiply-adds' own stage,
  not in feeding. Not measured, inferred: the kernel uses 98 registers a
  thread (the loop alone 21), so fewer warps fit an SM to hide each
  multiply-add's latency.
- **Fewer registers and the nibble table (run 51, `scripts/feed_time.ps1`,
  exit code 0), the 2-bit gladiator on the 4-chain loop, 8192 x 8192
  threads, all six bit for bit the processor's:**

  | kernel | registers | teraflops, each weight once | teraflops, 64 times |
  |---|---|---|---|
  | as in run 50 (64 weights in registers, a lookup a ticket) | 105 | 3.8584 | 13.7614 |
  | groups of 16 weights, a lookup a ticket | 57 | 3.8216 | 13.0206 |
  | groups of 16 + the nibble table (two tickets a 64-bit lookup) | 57 | **5.3895** | 12.9951 |

  (registers with the stage timing in.) THE NIBBLE TABLE GAVE THE DECODE CASE
  +40 % (3.86 to 5.39); feeding fell from 84.8 % to 51.4 % of a thread's
  cycles. FEWER REGISTERS GAVE NOTHING: 3.82 against 3.86 once, and LESS with
  weights used 64 times (13.02 against 13.76), so the guess of run 50 (the
  98 registers keep warps out and hide less latency) is refuted for this
  kernel. With groups the setup stage grew to 11 to 20 % of a thread's
  cycles; a thread's cycles are not comparable across kernels with other
  numbers of warps on an SM (more warps, each slower), the teraflops are.
- **The lossless and decode fixes, first try (run 52, `scripts/lossless_fix.ps1`,
  exit code 1, stopped by its own rule):** (1) the lossless gladiators on the
  4-chain loop (`lossloop`, segments of 64 decoded once a tile, the table in
  shared memory), 8192 x 8192 threads, each weight used once: BIT-EXACT (64
  of 64 threads, the words of the uncompressed BF16 weights) and very slow:
  0.0682 teraflops, 32 s a launch; the stage timing: FEEDING 99.85 % of a
  thread's cycles. 10.811 bits a weight + 0.5 for the segments' offsets on
  the test weights. (2) The GEMV 8192 x 8192 times a vector as before (one
  thread a row, 32 blocks of 256): FP32 23.3 ms a product (11.5 GB/s);
  2-bit gladiators 61.4 us (273 GB/s of tickets; their 16 MiB stay in the
  card's 36 MiB L2 cache from launch to launch, so this is not DRAM
  bandwidth: inferred); both flagged by the end check (three marks out of
  order with 16 launches waiting), the counts agree with the medians; all
  8192 rows bit for bit the processor's. (3) The FIXED FP32 GEMV was never
  started: blocks of 1024 threads of 72 registers need 73728 registers, more
  than an SM's 65536; the card stopped the channel (Xid 13) and the run
  stopped there, nothing after it ran. My error: the computed occupancy in
  its own label said 0 blocks. gemvseg now refuses such a block; the fixed
  rows use 512 threads (64 rows a block).
- **SNIPER GUN, steps 1 and 3 (run 53, `scripts/sniper.ps1`, exit code 0),
  8192 x 8192 x 8192, every result bit for bit the processor's:**

  | kernel | teraflops | registers | warps an SM (computed) | firing (FMA) | waiting: shared reads / VRAM asked / barriers / shared stores / other |
  |---|---|---|---|---|---|
  | the champion (fmaloop, 4 chains) | 16.4871 | 21 | 48 | 83.8 % (its loop) | setup 16.1 % |
  | the champion WITH TIMING | 16.7117 | 49 | 32 | | |
  | champmm (run 48's setting) | 9.6176 | 114 | 16 | 24.3 % | 57.2 / 3.7 / 10.9 / 3.6 / 0.3 % |
  | SNIPER GUN, best: tile 8 x 8, 8 x 16 threads (128 x 64), depth 16, groups of 8, 2 stages, pad 4 | **10.1798** | 242 | 8 | 41.5 % | 33.7 / 15.3 / 5.8 / 3.0 / 0.7 % |

  (firing and waiting: shares of a thread's cycles in the timed kernels.) The
  Sniper Gun is the fastest real matrix product so far (34.9 % of 29.15;
  champmm 9.62), 6.31 below the champion. The sweep: 3 stages never beat 2
  (8.19 against 8.24 with tile 8 x 4); the padding gave 0.2 to 0.6 %; depth
  16 beat 8 by 10 to 20 %; tile 8 x 8 with blocks of 128 x 64 was best
  (10.31 in the sweep). THE CHAMPION WITH THE STAGE TIMING WAS FASTER THAN
  THE CHAMPION, 16.71 against 16.49 (both ranges apart: 16.7102..16.8426
  against 16.4855..16.4889): the same multiply-adds with 15 instructions more
  and 49 registers instead of 21, so 32 warps an SM instead of 48. Why, this
  run cannot say; it is not taken as a new champion until the same loop with
  49 registers and no timing is measured.
- **The Sniper Gun's two fixes (run 54, `scripts/sniper_split.ps1`, exit code
  0), run 53's best setting at 8192 x 8192 x 8192, every result bit for bit
  the processor's:**

  | kernel | teraflops | firing (FMA) | shared reads | VRAM asked | barriers |
  |---|---|---|---|---|---|
  | as in run 53 | 10.2074 | 41.45 % | 33.82 % | 15.39 % | 5.69 % |
  | split columns (no B bank conflict) | 10.5907 | 44.86 % | 30.65 % | 16.46 % | 5.05 % |
  | split columns + interleaved loads | **11.1925** | 66.32 % | 7.95 % | 18.02 % | 4.43 % |

  (shares of a thread's cycles in the timed kernels; their teraflops 10.04,
  10.23, 10.98.) Both fixes help: +3.8 % and +5.7 %, +9.6 % together; 38.4 %
  of 29.15; the champion is 16.49, so 5.30 below it. Interleaving cut the
  wait on shared reads from 33.8 % to 8.0 % and lifted firing from 41.5 % to
  66.3 %; asking the card's memory for the next tile is now the biggest wait
  (18.0 %). The fastest real matrix product so far.

- **The register-bank diagnosis's three fixes (run 55, `scripts/sniper_fix.ps1`,
  commit 2a1184e, exit code 0), run 54's kernel (split columns, interleaved
  loads) at 8192 x 8192 x 8192, each fix added in turn, every result bit for
  bit the processor's:**

  | kernel | teraflops | cycles a multiply-add a thread (timed) | FMA issue an SM (of 4) | firing | shared reads | VRAM asked |
  |---|---|---|---|---|---|---|
  | run 54 | 11.2391 | 3.657 | 2.188 (54.7 %) | 66.13 % | 8.02 % | 18.15 % |
  | + banks | 11.0448 | 3.556 | 2.250 (56.2 %) | 63.11 % | 8.76 % | 20.27 % |
  | + banks + reuse | 11.0096 | 3.549 | 2.254 (56.4 %) | 63.00 % | 8.83 % | 20.31 % |
  | + banks + reuse + pinned scoreboards | **12.1260** | 2.735 | 2.925 (73.1 %) | 55.96 % | 2.12 % | 32.71 % |

  (static counts: same-bank multiply-adds 256 -> 0 of 512 with banks, by the
  reg mod 2 model not measured on this card; reuse 0 -> 448 of 512; shared
  loads waiting 17 -> 0 of 32 with the pin. Timed teraflops 10.95, 10.84,
  10.84, 11.99.) Banks and reuse did not help on the card (-1.7 %, -0.3 %);
  the pinned scoreboards did (+10.1 %). 12.1260 is 41.6 % of 29.15, 4.36
  below the champion's 16.49. Asking the card's memory for the next tile is
  now the biggest wait (32.7 %).
  The full report, with the conflicts counted and the suspected problems:
  [SNIPER_RUN55.md](SNIPER_RUN55.md).
- **Small loop bodies (run 56, `scripts/sniper_body.ps1`, commit 387ddf5, exit
  code 0), run 55's kernel with the group loop's body cut to 1, 2 or 4 steps,
  the registers held at 242 (8 warps an SM, as in run 55), every result bit for
  bit the processor's:**

  | loop body | instructions a lap | laps a tile | teraflops | clock (measured) | of 29.15 |
  |---|---|---|---|---|---|
  | 64 FFMA | 73 | 16 | 10.4182 | 2661.6 MHz | 35.74 % |
  | 128 FFMA | 141 | 8 | 11.4594 | 2581.2 MHz | 39.31 % |
  | 256 FFMA | 277 | 4 | 11.8026 | 2533.8 MHz | 40.49 % |
  | 512 FFMA (run 55) | 549 | 2 | 12.1260 | 2491.1 MHz | 41.60 % |

  The smaller the body, the slower: the long loop did not cost. All below the
  champion's 16.49 (64 FFMA: 6.07 below).
- **In-kernel trace of every tile and round (run 57, `scripts/trace_tile.ps1`,
  commit 6cb6e03, exit code 0), every result bit for bit the processor's:**

  | kernel | teraflops | clock | of 29.15 |
  |---|---|---|---|
  | Sniper Gun (run 55's best) | 12.2321 | 2515.8 MHz | 41.96 % |
  | Sniper Gun, traced (11 readings a tile) | 11.9008 (-2.71 %) | 2515.3 MHz | 40.83 % |
  | the champion (4-chain FMA loop) | 16.5159 | 2742.9 MHz | 56.66 % |
  | the champion, traced (2 readings a round) | 14.7084 (-10.94 %) | 2715.4 MHz | 50.46 % |

  Sniper Gun, 256 warps x 512 tiles, cycles a tile (mean / min / max, share):
  VRAM loads asked 1553.3 / 29 / 5434 (30.49 %), LDS of step 0 51.3 / 38 / 4210
  (1.01 %), FFMA block 2814.3 / 2236 / 8292 (55.25 %), shared stores 191.6 / 19 /
  4312 (3.76 %), barrier 254.8 / 36 / 4732 (5.00 %), loop overhead 228.4 / 115 /
  4656 (4.48 %). 2.748 cycles a multiply-add a warp in the FFMA block. Median tile
  4816 cycles; tiles 0 to 2 the slowest (6585, 6134, 5834: their FFMA blocks 1200
  to 1350 above the median); the last tile (no VRAM loads, no stores) 2828.
  The champion, 512 warps x 1024 rounds: FFMA block 123.8 / 40 / 16026 (57.08 %),
  overhead 93.2 / 48 / 2094 (42.92 %, the trace's pointer step in it); 7.740
  cycles a multiply-add a warp in the FFMA block.

Not done on the real card: a boot of
the bare-metal kernel. The modules that made the boot were written by Bottle Box swarms from
nouveau's sources and have been compared with those sources only where a run
stopped.

**Hosted (Windows).** Models run. VO calls NVIDIA's driver through its own
binding, `src/engine/cuda.rs`: `nvcuda.dll` and the kernel compiler NVRTC are
loaded at run time and 27 driver functions are called directly. No binding
crate is in between. Every compute kernel is ours.

**Bare metal.** There is no GPU driver. The kernel can find the card and ask
it who it is:

- `devices` lists the PCI bus.
- `gpu` shows each graphics device with its memory windows (BARs) and their
  measured sizes.
- For an NVIDIA card `gpu` reads the first register behind BAR0
  (`NV_PMC_BOOT_0`) and names the chip. The read happens only when the page
  tables in use map the register, so the command cannot fault the kernel.

Before the kernel takes the machine over it also writes a **boot report** to the
boot disk, through the firmware's file system (`kernel/src/report.rs`):

- `\VO\REPORT.TXT`: the PCI bus, the graphics devices, and for the NVIDIA card the
  registers that tell how far it has started itself (`vi0_arch::nvidia::STATE`)
  and its firmware-version fuses;
- `\VO\VBIOS.ROM`: the card's ROM, one mebibyte read at BAR0 + 0x300000 as
  nouveau reads it. If no image shows, bit 0 of BAR0 + 0x88050 (the hiding bit)
  is cleared for the read and put back;
- NVIDIA's firmware files are read from `\VO\FW` into memory of their own, and
  the report says what each one holds.

`scripts/usb.ps1` puts the kernel and the firmware files on a FAT32 stick and
collects the report afterwards. The `report` command shows the same text.

The report also holds **FWSEC's plan**: what running the first program on the
card's GSP processor would do, worked out from reads alone
(`vi0_arch::falcon::plan`). The run itself (`kernel/src/fwsec.rs`) is the first
thing that changes the card, so it happens only when the file `\VO\FWSEC.GO` is
on the boot disk (`scripts/usb.ps1 -Fwsec` puts it there); its outcome, with
the register values of the step that failed, goes into the report. In QEMU the
run has only been seen to stop at its first check, on a card that is not
NVIDIA's.

The card's real ROM (saved from Windows with GPU-Z, in `logs/hw`, not in the
repository) goes through `vi0_arch::vbios`: four images, VBIOS version
95.04.3E.48.BF as the card itself reports, FWSEC with a version 3 descriptor and
two signatures.

Four more modules for step 3 were written by a Bottle Box swarm from nouveau's
sources (`swarm/gsp-rpc.txt`): `msgq`, `rpc`, `wprlayout`, `sequencer`. They are
tested on bytes built by hand only, and nothing uses them yet.

What is parsed, with tests on files built by hand:

- `vi0_arch::vbios`: the ROM's images, the BIT table, the FWSEC application with
  its descriptor and signatures, and the command (FRTS) patched into its data.
  The card's real ROM passes.
- `vi0_arch::falcon`: step 2b as pure code: where the FRTS region goes at the top
  of VRAM, the reset of the GSP processor, the transfer of FWSEC into it from DMA
  memory, the start, and the check of the result (`run_fwsec_frts`), plus `plan`,
  which lists what a run would do and writes no register. Its tests run it on a
  fake card built from the same reading of the sources, with the real ROM too.
  **It has not run on the real card.**
- `vi0_arch::gspfw`: the booter files, the bootloader, the GSP image (ELF
  sections), the radix-3 page table over it, and the structures the host fills
  for the boot. NVIDIA's real 535.113.01 files pass its checks, and the kernel in
  QEMU reads the real 38 MB image from the boot disk and finds its parts.

In QEMU this is tested end to end on the emulated display card
(`tools/qemu_test.py`): the bus is read, the windows are measured, and a
register is read from the device. The NVIDIA part is tested only against
hand-built register values (`vi0_arch::nvidia`, `vi0_arch::pci`), because QEMU
has no NVIDIA card. One more boot in that test runs a kernel that takes QEMU's
display card for the NVIDIA card, so the reading of the state and the ROM and
the saving of the ROM have run, on plain memory. It has never run on the real
machine.

The card in this machine is `10DE:2786` revision A1 (GeForce RTX 4070), next
to the processor's own AMD graphics (`1002:164E`).

- **The CCommander (run 58, `scripts/ccommander.ps1`, commit `86a1b93`, log
  `logs/hw/ccommander-20261128-205512.txt`).** Run 55's Sniper Gun with fix 4, free VRAM
  loads (no global load of a tile waits on scoreboard 5, the tile's other global loads; 2 of
  the tile loop's 6 did), and fix 5, stay (bit 109 set on the groups' 512 multiply-adds).
  Verified against the processor: RIGHT, 64 of 64 elements bit for bit. bench_stable,
  8192 x 8192 x 8192: median **14.4427** teraflops (lowest 13.8038, highest 15.2804, 789
  samples), measured clock 2432.9 MHz, 49.55 % of 29.15, 2.05 below the champion's 16.49.
  The two fixes were run together only; their shares are not measured.

## What a driver of our own must do

The sources, read from fresh checkouts:

- Linux, `drivers/gpu/drm/nouveau` and `drivers/gpu/nova-core`
  (https://github.com/torvalds/linux);
- NVIDIA's open-gpu-kernel-modules
  (https://github.com/NVIDIA/open-gpu-kernel-modules);
- Mesa's NVK driver and its NAK compiler
  (https://gitlab.freedesktop.org/mesa/mesa);
- linux-firmware (https://gitlab.com/kernel-firmware/linux-firmware).

The open path exists from power-on to a running compute kernel: nouveau
starts the card, and Mesa's NVK compiles and launches compute shaders on Ada
with no NVIDIA software in user space. NVK is a conformant Vulkan 1.4 driver
on the RTX 4000 series (Mesa `docs/drivers/nvk.rst`).

### 1. The card does nothing without NVIDIA's signed firmware

- An Ada chip is run by its GSP processor, and the GSP runs NVIDIA's firmware
  (GSP-RM). nouveau has no way round it on Ada
  (`nvkm/subdev/gsp/ad102.c`).
- The firmware is checked by the chip's own boot ROM. Code of ours cannot run
  there.
- The files are in linux-firmware under `nvidia/ad102/gsp/` (`ad104` is a link
  to it, and the GSP image a link to `ga102`). nouveau loads four:

  | file | bytes |
  |---|---:|
  | `gsp-535.113.01.bin` | 38 061 600 |
  | `booter_load-535.113.01.bin` | 55 928 |
  | `booter_unload-535.113.01.bin` | 39 800 |
  | `bootloader-535.113.01.bin` | 32 876 |

  nouveau also knows a newer set, 570.144, and prefers it. VO pins 535.113.01:
  the structures of 570 differ and are not written here.
- **The licence** (`LICENSES/LICENCE.nvidia` in linux-firmware, read whole on
  2026-11-26). Its clause 2.1.2 allows copying and redistribution "solely for
  use on operating systems distributed under the terms of an OSI-approved open
  source license", "provided that the binary files thereof are not modified,
  and Customer provides a copy of this license with the SOFTWARE". It forbids
  reverse engineering the files and running them on anything but NVIDIA's
  processors. So: the files stay unmodified, separate from the kernel binary,
  with the licence beside them, and VO only reads their container headers
  (layouts NVIDIA published under MIT). Whether that is enough for a public VO
  is a judgement we are not lawyers for. The files are in `firmware/`, which
  git ignores; they are not in the repository.

- One more piece, FWSEC, is not a file: it is taken out of the card's own
  VBIOS ROM.

**So "everything is ours" stops here.** The driver, the scheduler, the memory
manager, the engine and the kernels can be ours. The firmware inside the card
is NVIDIA's.

**The owner's decision (2026-11-26): only if there is no other way.** On this
card there is none, so VO loads NVIDIA's firmware files and nothing else of
NVIDIA's. If a way to run the card without them is ever found, the firmware
goes. The firmware is not put into the repository before its licence text has
been read.

### 2. Starting the card

The host's part, as nouveau does it (`nvkm/subdev/gsp/tu102.c`,
`gsp/rm/r535/`):

1. Read the VBIOS.
2. Lay out the top of VRAM (the protected region the firmware lives in).
3. Run FWSEC on the GSP processor.
4. Reset the GSP into its RISC-V mode and run the booter on the second
   processor (SEC2). The booter loads GSP-RM.
5. Talk to GSP-RM over two message queues in shared memory.

nouveau spends about 11–14 thousand lines on this path. The message layouts
change with the firmware version, so one version has to be pinned.

### 3. Memory, a channel, and work

After that, everything is a message to GSP-RM:

- **Objects.** Client, device, subdevice, address space, channel group,
  channel. All their structures are in NVIDIA's MIT-licensed headers
  (open-gpu-kernel-modules, `src/common/sdk/nvidia/inc/class/`).
- **Memory.** The driver manages VRAM and the GPU's page tables itself and
  tells the firmware where the page directory is.
- **Work.** Entries are written into the channel's queue and a doorbell
  register is written.

### 4. Running a compute kernel without CUDA

- **Launching** is documented. The compute class for Ada is `0xC9C0`, and the
  structure that describes a launch (the QMD) is in a public NVIDIA header.
- **The instruction set is not documented by NVIDIA.** Mesa's NAK compiler has
  a reverse-engineered encoder for it (`sm70_encode.rs`, about 5 thousand
  lines), checked against NVIDIA's own disassembler.
- **PTX cannot be turned into machine code by any open tool** that the search
  found. NVIDIA's `ptxas` is closed. Our kernels are compiled to PTX today, so
  on bare metal they need another route:
  1. compile them elsewhere and carry the machine code in VO as data;
  2. write our own assembler for the few instructions a matrix product needs,
     after NAK's encoder;
  3. port the whole of NAK (large).

### 5. The order of work

| step | what | risk |
|---|---|---|
| 1 | find the card, read `BOOT_0` | done in the kernel; untested on the real card |
| 2a | read the VBIOS and the card's state, find FWSEC in it, read the firmware files | written; the reading waits for the first boot on the real machine, the parser for a real ROM |
| 2b | load FWSEC onto the GSP processor and run it | written (`vi0_arch::falcon`), tested against a fake card only; the kernel does not call it yet. High cost: a failure shows only as the step's error text |
| 3 | boot GSP-RM, message queues | **the highest**: it stands on NVIDIA's blobs, and on bare metal we must supply what Linux gives nouveau (DMA memory, ACPI data, interrupts) |
| 4 | objects, address space, our page tables | medium |
| 5 | a channel; a first job that needs no kernel (a memory copy by the GPU) | medium |
| 6 | one compute kernel from machine code carried as data | depends on the reverse-engineered instruction set |
| 7 | our own assembler for the matrix kernels | large |

The researcher's own estimate for steps 1–6 is 15–25 thousand lines of Rust.
That is an estimate and not a number from a source.

### What was not checked

- Where nouveau and NVIDIA's own driver disagree, the parsers follow NVIDIA's
  (which signature the fuses select is one such place). Only the card can say.
- Which chip is behind each PCI device id. The id table in NVIDIA's README
  does not say, which is why VO reads `BOOT_0`.
- Whether the firmware's page tables map the card's registers on the real
  machine. If they do not, `gpu` says so and reads nothing.
- Nothing here was run on hardware by us.
