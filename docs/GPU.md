# The GPU on bare metal

What VO does with the GPU today, and what a driver of our own for the RTX 4070
has to do. The second part comes from reading the open sources on
2026-11-26. None of it has been run by us yet.

## Where VO stands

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

In QEMU this is tested end to end on the emulated display card
(`tools/qemu_test.py`): the bus is read, the windows are measured, and a
register is read from the device. The NVIDIA part is tested only against
hand-built register values (`vi0_arch::nvidia`, `vi0_arch::pci`), because QEMU
has no NVIDIA card. It has never run on the real machine.

The card in this machine is `10DE:2786` revision A1 (GeForce RTX 4070), next
to the processor's own AMD graphics (`1002:164E`).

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
- The files are in linux-firmware, marked "Redistributable" in its `WHENCE`
  file. We have not read the licence text itself.

  | file | size |
  |---|---:|
  | `gsp-535.113.01.bin` | 38 MB |
  | `booter_load-535.113.01.bin` | 56 KB |
  | `bootloader-535.113.01.bin` | 33 KB |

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
| 2 | read the VBIOS, load code onto the card's processors, run FWSEC | high cost: failures are silent |
| 3 | boot GSP-RM, message queues | **the highest**: it stands on NVIDIA's blobs, and on bare metal we must supply what Linux gives nouveau (DMA memory, ACPI data, interrupts) |
| 4 | objects, address space, our page tables | medium |
| 5 | a channel; a first job that needs no kernel (a memory copy by the GPU) | medium |
| 6 | one compute kernel from machine code carried as data | depends on the reverse-engineered instruction set |
| 7 | our own assembler for the matrix kernels | large |

The researcher's own estimate for steps 1–6 is 15–25 thousand lines of Rust.
That is an estimate and not a number from a source.

### What was not checked

- The licence text of the firmware (`LICENCE.nvidia`).
- Which chip is behind each PCI device id. The id table in NVIDIA's README
  does not say, which is why VO reads `BOOT_0`.
- Whether the firmware's page tables map the card's registers on the real
  machine. If they do not, `gpu` says so and reads nothing.
- Nothing here was run on hardware by us.
