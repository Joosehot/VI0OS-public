# Third-party notices

VI0OS is licensed under the GNU AGPL-3.0 (see `LICENSE`) or under a separate commercial licence.
Parts of it are adapted from the permissively licensed works below. Their copyright notices and
licence terms are kept here as those licences require. Each adapted file names its source in a
comment at the top.

## Adapted code (MIT)

| Work | Copyright | Used in VI0OS |
|---|---|---|
| Mesa NAK compiler, `src/nouveau/compiler/nak/sm70_encode.rs`, `sm70.rs`, `calc_instr_deps.rs` | Copyright (c) 2022 Collabora, Ltd. | `crates/vi0-arch/src/sm70.rs`, `sm70bits.rs`, `sm70ops.rs`, `sm70fp.rs`, `sm70sync.rs`, `sm70sched.rs`, `sm70timed.rs` (instruction fields, scheduling-word layout, the dependency and delay algorithm) |
| Mesa NAK `sm80_instr_latencies.rs` | Copyright (c) 2025 Red Hat | `crates/vi0-arch/src/sm70timed.rs` (latency tables) |
| Mesa NAK `qmd.rs` | Copyright (c) 2024 Collabora, Ltd. | `crates/vi0-arch/src/qmd.rs` |
| Mesa NVK `nvk_cmd_dispatch.c` | Copyright (c) 2022 Collabora Ltd. and Red Hat Inc. | `crates/vi0-arch/src/dispatch.rs` |
| ggml (llama.cpp), `ggml-quants.c` `get_scale_min_k4` | Copyright (c) 2023-2026 The ggml authors | `src/engine/kernels.cu` (`scale_min_k4`) |

Mesa: https://gitlab.freedesktop.org/mesa/mesa. ggml / llama.cpp: https://github.com/ggml-org/llama.cpp.

The MIT licence of these works:

```
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Facts and layouts (MIT sources, no code taken)

- Linux nouveau (`drivers/gpu/drm/nouveau`): Copyright Red Hat Inc. and contributors, MIT. The
  sequences and layouts for GSP boot, RPC, channels, GMMU and VBIOS.
- NVIDIA open-gpu-kernel-modules 535.113.01 (https://github.com/NVIDIA/open-gpu-kernel-modules):
  Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES, MIT. Structure layouts and register facts.
- NVIDIA open-gpu-doc class headers (https://github.com/NVIDIA/open-gpu-doc): Copyright (c) NVIDIA
  CORPORATION, MIT. The QMD and class method layouts.

## Techniques only (no code taken)

- maxas (https://github.com/NervanaSystems/maxas, SGEMM wiki), Copyright (c) 2014 Scott Gray, MIT.
  The techniques taken: shared loads interleaved with the FFMAs, register-bank allocation, the
  "swirl" FFMA order, and operand reuse.
- CUTLASS (https://github.com/NVIDIA/cutlass), Copyright (c) 2017-2024 NVIDIA CORPORATION &
  AFFILIATES, BSD-3-Clause. The techniques taken: the multistage copy pipeline and its barrier
  order, XOR and crosswise shared-memory swizzles, tile shapes, and the serpentine warp-level mma
  order.
- Papers: Ozaki, Uchino and Imamura, "Ozaki Scheme II" (arXiv:2504.08009); Huerta et al.
  (arXiv:2503.20481); Jia et al. (arXiv:1804.06826, arXiv:1903.07486).

## Used as a library in a benchmark tool only

`tools/cutlasshost` is compiled against CUTLASS v3.5.1's headers (BSD-3-Clause). It is a comparison
tool, not part of VI0OS, and CUTLASS is not included in this repository.

## Not included

- NVIDIA GSP firmware is not part of VI0OS. It is loaded unmodified from linux-firmware under
  NVIDIA's own licence (LICENCE.nvidia).
- cuBLAS, cuBLASLt, cudart and NVRTC are linked at run time by the comparison tools only. They are
  not redistributed.
