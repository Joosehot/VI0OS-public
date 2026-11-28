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

## Not yet seen

None of this has run on the card yet. Not known until it does: whether NVIDIA's driver
accepts the cubin (cuModuleLoad), whether VO's global loads and stores (no memory descriptor
like ptxas's `c[0x0][0x118]`) work under it, and whether the card comes up cleanly on NVIDIA's
driver after VO has used it (step 1 is there for that).
