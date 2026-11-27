# VI0OS architecture

**VI0OS** ("Sixty OS", *always on the clock*) is an operating system built only
for running AI models. It is not an app or a serving layer on someone else's
stack: the kernel, memory manager, scheduler and inference engine are ours, in
Rust, with CUDA C only for GPU kernels. Licence: AGPL-3.0.

One codebase, two ways to run:

1. **Bare metal**: VI0OS boots from UEFI with its own kernel and its own drivers.
2. **Hosted**: VI0OS runs on top of Windows or Linux, either as a VM image
   (QEMU / Hyper-V) or as a hosted runtime process for fast development. It
   still uses its own scheduler, memory manager and engine. The host only lends
   it hardware (CPU time, RAM, files, sockets, the GPU driver).

## 1. Layers

```
┌──────────────────────────────────────────────────────────────────────┐
│ API            OpenAI-compatible HTTP (/v1/chat/completions, SSE)    │
├──────────────────────────────────────────────────────────────────────┤
│ Model scheduler   what lives in VRAM · fair priority queues ·        │
│                   eviction (LRU + predicted demand) · decision log   │
├──────────────────────────────────────────────────────────────────────┤
│ Engine         GGUF loader · tokenizer · Llama/Qwen2/Phi-3 graphs ·  │
│                CUDA kernels + CPU reference for every op             │
├──────────────────────────────────────────────────────────────────────┤
│ AI memory manager   tiers VRAM / pinned RAM / disk · weights and KV  │
│                     caches as pages · swapping between tiers         │
├──────────────────────────────────────────────────────────────────────┤
│ Kernel core    tasks (models and requests are first-class tasks) ·   │
│                memory map + frame allocator · interrupts · timers    │
├───────────────────────────────┬──────────────────────────────────────┤
│ HAL: bare metal               │ HAL: hosted                          │
│ UEFI boot, serial/framebuffer,│ host threads, files, sockets, child  │
│ NVMe, NIC, own GPU driver     │ processes as isolation domains, the  │
│ (later milestone)             │ host's GPU driver (CUDA driver API)  │
└───────────────────────────────┴──────────────────────────────────────┘
```

Everything above the HAL line is shared code. The two HALs are the only places
where the bare-metal and hosted builds differ.

## 2. Crates

| crate | `no_std`? | holds |
|---|---|---|
| `vi0-core` | yes (`alloc`) | GGUF reader, tokenizer, tier and page accounting, model-scheduler policy as a pure state machine, CPU reference ops, metric types |
| `vi0-engine` | yes (`alloc`) | model graphs written against the `Device` trait; the CUDA kernel source (`kernels.cu`) |
| `vi0-hal` | yes | the traits below |
| `vi0-hosted` | no (std) | HAL for Windows, the runtime process (daemon + workers) |
| `vi0-kernel` | yes, `x86_64-unknown-uefi` | UEFI entry, console, memory map, interrupts, task switching, the bare-metal HAL |

Milestone-1 code lives in one crate (`src/`). It is split along these lines as
each part is made `no_std`: the policy and the engine first, because the
bare-metal kernel needs them unchanged.

### HAL traits (the seam)

```rust
trait Clock    { fn now_ns(&self) -> u64; }
trait Console  { fn write(&self, s: &str); }
trait Storage  { fn len(&self, f: FileId) -> u64; fn read_at(&self, f: FileId, off: u64, buf: &mut [u8]); }
trait HostMem  { fn alloc_pinned(&self, bytes: usize) -> PinnedBuf; }          // DMA-able host RAM
trait Device   { fn alloc(&self, bytes: usize) -> DevPtr; fn upload(&self, dst: DevPtr, src: &PinnedBuf);
                 fn launch(&self, k: Kernel, grid: Dim3, block: Dim3, args: &[Arg]); fn free_bytes(&self) -> u64; }
trait Domain   { fn spawn(&self, model: ModelId) -> DomainId; fn kill(&self, d: DomainId); fn status(&self, d: DomainId) -> Status; }
trait Net      { fn listen(&self, port: u16) -> Listener; }                    // byte streams; HTTP is ours, above
```

* **Hosted**: `Device` calls NVIDIA's user-mode driver through our own binding
  (`src/engine/cuda.rs`): `nvcuda.dll` and the kernel compiler NVRTC are loaded
  at run time, and the few driver functions the engine needs are called
  directly, with no binding crate in between. `Domain` is a host child process, so
  a model that crashes is an exited child. `Storage` is files, `Net` is host
  sockets.
* **Bare metal**: `Device` is our own GPU driver (later milestone; NVIDIA's
  open-gpu-kernel-modules is the reference for how the GPU is driven: GSP
  firmware boot, channels, memory management). `Domain` is a user-mode task with
  its own address space. `Storage` is NVMe, `Net` is our own TCP/IP on our NIC
  driver.

## 3. Kernel core

* **Boot**: a UEFI application (`x86_64-unknown-uefi`). It takes the memory map,
  exits boot services, and jumps into the kernel. Its output goes to the serial
  port and the GOP framebuffer.
* **Memory**: physical frames from the UEFI memory map in a frame allocator, then
  kernel paging. DMA-able host memory (the pinned RAM tier) is a separate pool
  that the memory manager owns.
* **Interrupts**: an IDT with exception handlers. An exception in a model task
  kills that task and never the kernel. APIC timer for preemption.
* **Tasks**: one scheduler for every kind of work. A *model task* owns a model's
  pages and its GPU context. A *request task* is one inference request, bound to
  a model task. Request tasks carry priority and tenant, and the model scheduler
  (section 6) chooses which runs. CPU time slices are cheap; GPU time is the
  resource being scheduled.

Hosted, the kernel core is not booted: the host OS gives threads and processes,
and the same task and scheduler code runs on top of them.

**What the kernel does today** (`kernel/`, tested by `tools/qemu_test.py`):

* It boots from UEFI, reads the memory map and the framebuffer, and leaves boot
  services.
* It loads its own GDT and IDT. The two 8259 controllers are moved to vectors
  32..48. The timer runs at 100 Hz and the PS/2 keyboard sends interrupts.
* A CPU exception names itself, prints where it happened and halts the
  machine. Nothing yet runs as a task that could be killed in its place.
* The kernel heap gives freed blocks out again, so the shell can run for days.
* Uptime and the time of day come from the real-time clock. The timer interrupt
  is for scheduling and can lose ticks (QEMU without acceleration delivers about
  70 of the 100 a second).
* It ends in the VO shell (section 7b), on the screen and on the serial line.
* `shutdown` and `reboot` go through the firmware's runtime service.

Not there yet: kernel paging (the firmware's page tables are still in use), the
task scheduler on real tasks, storage, network, and a GPU driver. Without the
GPU driver the bare-metal build cannot run a model.

## 4. AI memory manager

Three tiers: **VRAM** (hot), **pinned host RAM** (warm, DMA-able), **disk** (cold).

* **Weight pages**: a model's tensors are grouped into pages (one transformer
  layer per page, plus embeddings and output). A model is resident when all its
  pages are in VRAM. Pages move as units: disk → pinned RAM by large sequential
  reads, pinned RAM → VRAM by asynchronous DMA, double-buffered so that the next
  read overlaps the current upload.
* **KV pages**: the KV cache is paged in fixed blocks of tokens per layer, so
  requests of different lengths share VRAM without fragmentation. A paused
  conversation's KV pages can drop to pinned RAM and come back without being
  recomputed.
* **Accounting**: every page has a tier, a size, and a last-use time; every move
  is timed. Swap time per tier is measured, never assumed.
* **Hosted today**: the warm tier is the model file mapped and `VirtualLock`ed /
  `mlock`ed in RAM; the worker reads it from RAM. Next comes the engine uploading
  through pinned staging buffers instead of pageable copies.

## 5. Engine

* **GGUF loader**: metadata, tensor table, alignment; tensors stay in their
  quantised layout (Q4_K, Q5_K, Q6_K, Q8_0, F16, F32).
* **Tokenizer**: byte-level BPE (Llama 3, Qwen2) and SentencePiece (Phi-3), read
  from the GGUF; control tokens are matched whole.
* **Graphs**: decoder layers for Llama, Qwen2 (QKV bias) and Phi-3 (fused QKV
  and gate/up). Rotary embeddings use adjacent pairs or NeoX halves, with optional
  frequency factors.
* **Kernels** (CUDA C, compiled by NVRTC at start, so no host compiler is needed):
  quantised matrix-vector product per type, embedding row lookup, RMSNorm, RoPE,
  softmax-attention over the KV cache, SiLU·mul, add, argmax.
* **CPU reference**: every kernel has a plain Rust twin. `vi0os check` runs both
  on real tensors of a model and reports the largest difference per op, so a
  kernel bug is found by a number, not by noticing bad text.
* **Order**: correct first (reference agreement, coherent text), then fast
  (batched prefill, better matvec memory access, f16 KV cache, CUDA graphs).

## 6. Model scheduler

One actor owns all state. Events go in (request, done, loaded, exited, warmed,
tick), and after each event the scheduler runs dispatch, placement and warming.

* **Queue**: `score = waited_s + 10·priority − 5·(tenant's running requests)`.
  It is fair across tenants and starvation-free (waiting time ages every job).
* **Placement and eviction**: `keep = predicted_rate × reload_cost`. The rate is
  a 30 s half-life frequency estimate, so recency is built in. Victims are the
  idle models with the lowest keep, until the newcomer fits. Busy models are
  drained only for a newcomer that has waited over 2 s or has high priority.
* **Stability**: each model runs in its own isolation domain. A failed load
  retries with backoff and is then marked failed. Its requests get an error, and
  the OS keeps running.
* **Log**: every load, evict, drain, warm and failure is logged with its numbers,
  for example `evict qwen2.5-7b (idle 14.2s, rate 0.010/s, reload 1.1s from RAM,
  keep 0.011) to fit phi3.5-mini (needs 4.3 GB, free 1.9 GB, 3 waiting)`.

## 7. API

OpenAI-compatible: `POST /v1/chat/completions` (streaming SSE and plain JSON,
routed by `"model"`), `GET /v1/models`, `GET /metrics`. Priority comes from the
`x-vi0os-priority` header, and the tenant from `x-vi0os-tenant` or `"user"`.
Hosted, HTTP rides on the host's sockets. On bare metal the same request
handling runs on our TCP/IP stack.

## 7b. Shell

VO starts into its shell (`src/shell.rs`): the banner, a prompt, and the
commands to add, load, unload, talk to and watch models (QUICKSTART.md). The
shell asks the scheduler directly for state, loads and unloads. Chat
requests go through the HTTP API on loopback, the same door other programs
use, so the shell is one more client of the scheduler and not a way round it.
A failure of a model or a command ends as one line on the screen.

The line editor (`vi0_core::line`: keys, history, Tab completion) is pure
state with no console calls, and both builds use the same one:

* **Hosted**, a small module puts the Windows console in raw mode and feeds
  the editor bytes. `tools/console_test.py` drives that shell in a real
  pseudoconsole (Tab, arrows, Ctrl+C), which a pipe cannot do.
* **On bare metal**, the PS/2 keyboard driver (`vi0_arch::kbd`) turns scancodes
  into the bytes a terminal would send, and the serial port gives such bytes as
  they are. The line is drawn on the framebuffer console (`vi0_arch::fbcon`) and
  as VT sequences on the serial line, so VO can be used from either.
  `kernel/src/shell.rs` has the commands that need no GPU: `status`, `help`,
  `clear`, `reboot`, `shutdown`. The others say that this build has no GPU
  driver. `tools/qemu_test.py` types on QEMU's emulated keyboard and over the
  serial line.

## 8. Scale-out (later)

* **Many GPUs**: the memory manager has one VRAM tier per device. Placement
  chooses a `(model, device)` pair. Large models are split by layers across
  devices (pipeline), or by tensor across devices of one node. Hot models get
  replicas.
* **Many machines**: each node runs the full OS, and a cluster scheduler routes
  requests by expected time to first token
  (`queue wait + reload cost from that node's tier`). It also gives placement
  hints ("prefetch X", "keep Y"). Tokens stream node → client directly. A lost
  cluster scheduler degrades to independent nodes. Peer-to-peer weight transfer
  becomes a tier between RAM and disk.

## 9. MVP status (2026-11-25)

| step | state |
|---|---|
| 1. this document | done |
| 2. hosted runtime + own engine, correct text on a 1B Llama | done: Llama-3.2-1B, Llama-3.1-8B, Qwen2.5-3B/7B and Phi-3.5 answer correctly on the RTX 4070, and `vi0os check` holds every GPU op and the whole model to the CPU reference |
| 3. scheduler + tier swapping + benchmark table | done: BENCHMARKS.md (against NVIDIA Dynamo and vLLM's own switching) |
| 4. bare-metal kernel booting in QEMU with the banner | done: boots from UEFI in QEMU (`scripts/qemu.ps1`), banner on serial and on the framebuffer in our own font, memory map read, boot services exited, own GDT and IDT, timer and keyboard interrupts, real-time clock; next paging and the task scheduler |
| 5. usable by a person: the VO shell (2026-11-26) | done hosted: shell with history and Tab completion, `add` from a path or URL, the API alongside; QUICKSTART.md. On bare metal the same shell runs from the keyboard and the serial line, without models (no GPU driver yet) |

## 10. The GPU driver: what is generic and what belongs to a generation

The long-term goal is that VO's own driver runs every CUDA-capable NVIDIA GPU.
Today it runs one, an RTX 4070 (Ada, AD104), and that card is finished first.
But the driver is laid out so that Ampere, Hopper, Blackwell and the rest are
added beside Ada and not by rewriting the core: what differs between
generations sits in `vi0_arch::gpu`, one module a generation (`gpu::ada`), as
one `Generation` value the core asks.

**Generic: the same for every generation that runs GSP-RM** (`crates/vi0-arch`):

| part | modules |
|---|---|
| the card's registers, time and card-readable memory as traits | `nvidia::Mmio`, `falcon::{Clock, Dma}` |
| messages to and from the firmware | `msgq`, `rpc`, `bootloop` |
| RM requests: objects, controls, the first conversation | `rmalloc`, `rmctrl`, `rmobjects`, `rmsession`, `staticinfo` |
| the card's own memory through its registers | `vram` |
| engines, run lists, channels, submission | `fifoinfo`, `chanalloc`, `chansession`, `chansubmit` |
| pushbuffer words | `pushbuf` |
| the firmware's sequencer programs | `sequencer` |
| PCI, the ROM's images, firmware file containers | `pci`, `vbios`, `gspfw` (the container formats) |

**Per generation: asked of `gpu::Generation`, or to be moved behind it:**

| what differs | where it is now |
|---|---|
| how the firmware is started (FWSEC on the GSP then the booter on SEC2; Hopper and Blackwell use FSP instead) | `falcon`, `booter`, `gspcore`; the choice is `gpu::Boot` |
| firmware version, files and signature section; the RM structures of that version (`GspFwWprMeta`, `GspSystemInfo`, the static info) | `gspfw`, `sysinfo`, `staticinfo`, `bootmem`, `wprlayout`; named in `gpu::Firmware` |
| class numbers (address space, channel, copy, 3D, compute) | `gpu::Classes`; the older modules still carry Ada's as constants |
| the launch descriptor's version | `qmd` builds 03_00; the choice is `gpu::Qmd` |
| the instruction set of kernels | `sm70`, `sm70ops`, `sm70fp`, `sm70bits` (encoders), `sm70sched`, `sm70timed` (scheduling words), `kernels`, `fpkernels`, `fpbench`, `fpfill`, `fpmatmul`, `ticketbase`, `ticketmv`, `ticketlut`, `roads` (whole kernels); `bags` (the packing of tickets, generation-free); the choice is `gpu::Instructions` |
| the launch of a kernel | `launch` (code, descriptor with completion mark, commands, cache invalidation) over `qmd` and `dispatch` |
| page-table format and the translation-cache flush | `gmmu`, `chanmem` (the same from Pascal to Ada); the flush registers are in `gpu::Registers` |
| register offsets: doorbell, falcon bases, the boot-state registers | `gpu::Registers`; `nvidia::STATE` and `falcon` still carry Ada's |
| the copy engine's methods, the graphics context's buffer table | `cecopy`, `grinfo`, `grpromote` (unchanged over several generations) |

**Rules for new code:** a number that would differ on another generation is not
written into a generic module; it goes into `gpu::Generation` and is asked for.
A test (`gpu::tests`) holds the table and the older modules' constants to the
same values, so that moving a module behind the table is a small, checked
step. Nothing is moved for its own sake while the RTX 4070 is not finished.

What "every CUDA-capable GPU" will take beyond a table: Hopper and Blackwell
boot through FSP and use newer descriptors and RM structure versions; cards
before Turing have no GSP-RM at all and would need a driver of another kind.
