# VO's own Windows driver

The hosted build of VO runs models through NVIDIA's driver today. To drive the
card with VO's own driver code instead, something in the Windows kernel has to
touch the card's registers for it: Windows lets nothing else do that. That
something is `vogpu.sys` (`windrv/`), written by us in Rust with no helper
crate.

It is deliberately small. At load it finds the NVIDIA display card on the PCI
bus, maps its registers (BAR0, 16 MiB) and takes one piece of memory below 4 GiB
that the card can read from (64 MiB if Windows has such a piece, else less). Then it answers requests from `\\.\VoGpu`, which
only administrators may open: read or write a register, read or write the card's
PCI configuration, read or write that memory. What the card is told to do is
decided in VO, in user mode, by the same `vi0_arch` code the bare-metal kernel
uses. `vi0os card` is the first user of it.

**It has been built and signed. It has not been loaded yet**: that needs
test-signing mode.

## What it costs

- Windows loads a driver that Microsoft has not signed only in **test-signing
  mode**, and test-signing mode can only be turned on with **Secure Boot off**.
- While it is on, Windows accepts any test-signed kernel driver: the machine is
  less protected. A watermark shows in the corner of the desktop.
- Some games' anti-cheat refuses to run without Secure Boot or in test mode.
- A fault in a kernel driver stops Windows with a blue screen. This driver
  checks every offset and length it is given, but it has never run.
- Whoever can open `\\.\VoGpu` (administrators) can write any register of the
  card.

## Turning it on

1. In the PC's firmware setup, turn Secure Boot off.
2. In PowerShell as administrator: `bcdedit /set testsigning on`
3. Restart Windows.
4. `powershell -File scripts/windrv.ps1 -Build` (needs the Windows Driver Kit:
   `winget install Microsoft.WindowsWDK.10.0.26100`).
5. As administrator: `powershell -File scripts/windrv.ps1 -Load`
6. As administrator: `target\release\vi0os.exe card`

`vi0os card` only reads (a hidden ROM is shown while it is read, as nouveau does
it). It prints the card's state registers, what its ROM holds and what running
FWSEC would do, and saves the same under `logs\hw`.

## Running FWSEC from Windows

FWSEC can run once after power-on, and NVIDIA's own driver runs it when Windows
starts. So before `vi0os card fwsec --yes`:

1. Put the monitor on the motherboard's output (the AMD graphics): the NVIDIA
   card's picture goes when its processor is reset.
2. In Device Manager, disable the NVIDIA card (Display adapters).
3. Switch the PC fully off and on (not a restart), so the card starts untouched.
4. Load VO's driver and run `vi0os card`: its plan must say that WPR2 is not set
   and that a run would go ahead.

## Turning it off

As administrator: `powershell -File scripts/windrv.ps1 -Unload`, then
`bcdedit /set testsigning off`, restart, and turn Secure Boot back on in the
firmware setup. Enable the NVIDIA card again in Device Manager if it was
disabled.
