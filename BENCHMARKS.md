# Benchmarks

RTX 4070 12 GB (504 GB/s memory bandwidth), Windows 11. Every number here was
measured on this machine. The commands that give them are in each section.

## Decoding one token: bytes read and the bandwidth ceiling

`vi0os check <model.gguf>` (commit 38963ba). One sequence decodes one token
at a time, and every weight is read from VRAM for every token. The ceiling is
504 GB/s divided by the bytes a token reads.

| model (Q4_K_M) | weight bytes a token | matrix products | step | ceiling | of the ceiling |
|---|---:|---:|---:|---:|---:|
| Llama 3.2 1B | 0.82 GB | 298 GB/s | 283 tok/s | 615 tok/s | 46% |
| Qwen 2.5 3B | 1.96 GB | 319 GB/s | 115 tok/s | 257 tok/s | 45% |
| Phi 3.5 mini | 2.36 GB | 403 GB/s | 142 tok/s | 214 tok/s | 66% |
| Qwen 2.5 7B | 4.45 GB | 326 GB/s | 61 tok/s | 113 tok/s | 54% |
| Llama 3.1 8B | 4.70 GB | 338 GB/s | 64 tok/s | 107 tok/s | 60% |

- "Matrix products" runs every weight matrix of one step once, with nothing
  else, so the bytes come from VRAM and not from the cache.
- **The practical ceiling is lower than 504 GB/s.** A kernel that only reads
  the same bytes, 16 at a time, and computes nothing gets these speeds:

  | model | same bytes, only read | one large buffer, only read |
  |---|---:|---:|
  | 1B | 321 GB/s | up to 475 GB/s |
  | 3B | 336 GB/s | up to 383 GB/s |
  | Phi | 356 GB/s | up to 480 GB/s |
  | 7B | 382 GB/s | up to 422 GB/s |
  | 8B | 361 GB/s | up to 415 GB/s |

  The matrix products run at 85–94% of the read-only speed on the same bytes.
- **Loading weights ahead did not help.** A kernel that loads the next
  super-block into registers while it computes the current one, with
  streaming loads, measured no faster. It was taken out again.
- The rest of a step is other kernels and launches: 1.7 ms of the 8B's 15.6 ms.
- Measurements vary by up to about 20% from one run to the next.

## "Strike the weights": can lossless compression make a token read fewer bytes?

The idea (the owner): keep the weights compressed in VRAM, decompress them inside
the matrix kernel, and so read fewer bytes per token.

### How much there is to win

`vi0os entropy <model.gguf>`. This splits every block into its fields and
takes the quants as the symbols they are: 4 bits in Q4_K, 6 bits in Q6_K and
8 bits in Q8_0. It reports:
- their entropy, with one histogram per tensor;
- the bits a Huffman code over that histogram would spend;
- the entropy given the previous quant of the same row.

| model | type | GB | bits now | entropy | Huffman | given the previous quant | scale bytes (entropy / 8 bits) | at best, fewer bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1B Q4_K_M | Q4_K | 0.47 | 4 | 3.864 | 3.902 | 3.856 | 0.918 | 4.1% |
| 1B Q4_K_M | Q6_K | 0.33 | 6 | 5.774 | 5.807 | 5.767 | 0.920 | 4.2% |
| 8B Q4_K_M | Q4_K | 3.66 | 4 | 3.866 | 3.904 | 3.859 | 0.911 | 4.1% |
| 8B Q4_K_M | Q6_K | 1.26 | 6 | 5.786 | 5.821 | 5.781 | 0.902 | 4.2% |
| 1B Q8_0 | Q8_0 | 1.31 | 8 | 7.661 | 7.685 | 7.651 | 0.706 | 5.8% |
| 8B Q8_0 | Q8_0 | 8.53 | 8 | 7.673 | 7.698 | 7.668 | 0.694 | 5.7% |

Whole files:
- 1B Q4_K_M: 0.800 → 0.767 GB, 4.2% fewer bytes.
- 8B Q4_K_M: 4.913 → 4.710 GB, 4.1% fewer bytes.
- 1B Q8_0: 1.313 → 1.237 GB, 5.8% fewer bytes.
- 8B Q8_0: 8.533 → 8.046 GB, 5.7% fewer bytes.

The quantizer already spreads each block's values over its whole range: every
32-quant group uses all 4, 6 or 8 bits. Knowing the previous quant saves less
than 0.01 bit. Quantized weights look like noise to a compressor, and an ideal
coder could take only 4–6% off them.

### Our three compressors on the same weights

Every test below uses the largest layer matrix of each type, the kind of
matrix that is read for every token:
- 1B Q4_K_M: `blk.13.ffn_down` (Q4_K) and `blk.4.ffn_down` (Q6_K);
- 8B Q4_K_M: `blk.2.ffn_gate` (Q4_K) and `blk.16.ffn_down` (Q6_K);
- 1B Q8_0: `blk.5.ffn_gate`.

The ratio is the size before over the size after (1.0 means no gain). Decode
speed is for one CPU thread.

**Strike (ArcStrike / Nimbus).** The owner meant Strike for moving the bytes
faster between the GPU and its memory, not for finding repeats. Two things
were measured:
- **Fewer bytes on the move.** The table above settles this for any lossless
  way of doing it: at most 4–6% fewer.
- **Repeats.** As a side check, ArcStrike's dedup idea finds none: 0 of
  65 536 to 524 288 super-blocks repeat, and 0 of the 64 KiB chunks.

The part of ArcStrike that does apply is that it keeps many transfers going
at once (several streams). On the GPU that means many loads in flight. See
the next section.

**Frame Bottle's packer (guess from a neighbour, then deflate, zstd or xz).**

| input | best coder | 1B Q4_K | 1B Q6_K | 8B Q4_K | 8B Q6_K | 1B Q8_0 | decode |
|---|---|---:|---:|---:|---:|---:|---:|
| bytes as stored | zstd-19 | 1.0225 | 1.0046 | 1.0221 | 1.0047 | 1.0388 | ~1300 MB/s |
| quants, no guess | zstd-19 | 1.0233 | 1.0305 | 1.0222 | 1.0291 | 1.0384 | ~700–1300 MB/s |
| quants, guess left / up / paeth / med | zstd-19 | 0.998 | 0.999 | 0.998 | 0.999 | 1.000 | |
| quants, guess left / up / paeth / med | xz-9 | 0.953–0.958 | 0.980 | 0.953–0.957 | 0.980 | 1.000 | ~30 MB/s |

- deflate-9 gives 1.02 (Q4_K) and 1.0025 (Q6_K) on the stored bytes and
  decodes at about 400 MB/s.
- xz-9 is below zstd everywhere and decodes at about 30 MB/s.
- Every guess makes things worse. A weight is not predicted by its neighbour
  in the row or in the next row: the residual has a wider spread than the
  value itself.

**Gloria's enwik8 compressor (StrikeLearn's Bit Bush with its mixer).**
`chatval` grows the bush on 4 M quants and measures it on the next 1 M, with
depth 12 and all parts.
- **8B Q4_K quants:** 3.874 bits a quant, ratio 1.033. That is the same as
  the entropy with no context at all (3.866).
- **1B Q8_0 quants**, as two 4-bit symbols each, as the enwik8 pipeline
  takes bytes: 7.821 bits a quant, ratio 1.023. That is worse than the
  entropy with no context (7.661).
- **Speed:** about 0.15 MB/s on one CPU thread. Each prediction waits for
  the previous symbol, so it cannot be split across GPU threads.

**Simple schemes for a GPU (bit-plane packing, a bit width per 32 quants).**
Ratio 0.977 (Q4_K), 0.985 (Q6_K), 0.988 (Q8_0). This always loses: every
group needs its full width, and stating the width costs bits.

### What the winner could give

The best was an order-0 table coder over the quants: one static table per
tensor, with no context, no guess and no dictionary.
- **Huffman** codes, which a GPU can decode without branches from small
  tables: 2.4% fewer bytes on Q4_K, 3.0% on Q6_K, 3.9% on Q8_0.
- **tANS / rANS** comes within about 0.1% of the entropy: 3.4%, 3.8% and 4.2%.
  Each lane then needs a decoder state that carries from one symbol to the next.

The kernel now runs at 54–66% of the bandwidth ceiling on 3B–8B. Bytes are
not yet what limits it. Even a decoder that cost nothing would save at most
4% of a token's time. A real decoder needs extra instructions per quant, for
the table lookups and for reading variable-length codes, in a kernel that is
already short of loads in flight.

### Result

- **Not built.** Steps 3–4 of the plan (the fused decompress-and-multiply
  kernel and its tokens/s) were not done. Lossless compression of these
  weights can take off at most 4.1% (Q4_K_M) to 5.8% (Q8_0) of the bytes.
- **Strike's dedup and Frame Bottle's guesses find nothing to take off.**
- **Bit Bush reaches only what no context gives**, at a speed no GPU can use.
- **The cheaper win is the kernel itself.** It reads 34–55% below the
  bandwidth ceiling, which is about ten times what compression could give.
- **Lossless compression would pay for itself only once the kernel is at the
  ceiling, and then by at most 4–6%.**

## Loading weights into VRAM

Llama 3.1 8B Q4_K_M, with the file already in RAM (the OS cache).
`VI0OS_TRACE=1 vi0os run` gives the parts of a load. A probe (since removed)
gave the speed of each way of moving the bytes.

| way | 4.6 GB of weights |
|---|---:|
| our pinned staging (4 threads read the file, the DMA copies) | 0.86–0.93 s, 5.6 GB/s |
| a copy straight from the file's mapping (the driver stages it) | 1.70 s, 2.9 GB/s |
| the mapping's pages registered with the driver, then the DMA alone | 0.62 s, 7.9 GB/s |
| already pinned memory to VRAM: the bus itself on this machine | 10.5 GB/s |

- **Where the time goes.** The staged load of 1.46 s:
  - 0.93 s reading the file into the pinned buffers;
  - 0.14 s padding Q6_K;
  - 0.11 s waiting for copies;
  - about 0.17 s building the tokenizer.

  The bus is not what limits it.
- **More reader threads (16) gave 0.80–0.84 s of reading**, against 0.93 s.
- **Loading struck from the file's own pages was no faster.** The pages were
  registered and every tensor was copied straight out of them, with Q6_K
  padded on the GPU. Whole loads took 1.43–1.52 s, against 1.49 s staged.
  This was not kept.

## Model switching: VI0OS against vLLM's own ways

`bench/vllm_swap.py`, run in the Dynamo container (vLLM 0.31) on the same
AWQ models as the Dynamo benchmark:
- cold starts, with the default settings and with `--enforce-eager`;
- three rounds of sleep mode level 1 (the weights go to CPU RAM), then a wake
  up;
- every time runs until the model answers a one-token request.

VI0OS's numbers are from `vi0os swapbench`.

| | vLLM | VI0OS |
|---|---:|---:|
| 1B cold start, default / eager | 84.8 s / 34.5 s | from disk 1.6 s |
| 1B wake up to first answer | **0.44–0.46 s** (first round 1.23 s) | RAM → VRAM 1.05 s |
| 1B put away (sleep / evict) | 0.66–1.12 s | **0.04 s** |
| 8B cold start, default / eager | 78.0 s / 55.8 s | from disk 4.2 s |
| 8B wake up to first answer | 1.57–1.87 s (eager 1.76–2.64 s) | RAM → VRAM 1.59 s |
| 8B put away (sleep / evict) | 4.2–18.9 s | **0.06 s** |

- vLLM's sleep mode brings a small model back faster than VI0OS does: 0.44 s
  against 1.05 s for the 1B. For the 8B the two are even.
- Most of VI0OS's RAM → VRAM is starting a new worker process and its CUDA
  context, which vLLM keeps alive while it sleeps.
- VI0OS puts a model away 15–300 times faster.

## Where one request's time goes

`vi0os profile <model.gguf>`, commit after ef5b704. One request runs as the
worker runs it, timed on the wall clock. It then runs again with a CUDA event
after every op, which gives the GPU's own time per op. The rest of the wall
clock goes to launches, waits and the CPU.

| | prefill | decode, a step |
|---|---:|---:|
| 1B, 1 request, 21-token prompt | 15.3 ms | 3.6 ms (280 tok/s) |
| 1B, 1 request, 456-token prompt | 247 ms | 4.2 ms |
| 1B, 8 requests | 82.5 ms | 8.4 ms (956 tok/s) |
| 8B, 1 request, 21-token prompt | 82.1 ms | 14.8 ms (67 tok/s) |
| 8B, 1 request, 456-token prompt | 1682 ms (271 tok/s of prompt) | 17.5 ms |
| 8B, 8 requests | 577 ms | 39.8 ms (201 tok/s) |

- **The GPU is busy for the whole wall clock**, within the events' own
  overhead (for example −0.7 ms on the 8B's 14.8 ms step).
  - Launches, syncs, copies and the CPU each take under 1% of a step.
  - The CPU builds a step in 0.03–0.15 ms.
  - CUDA graphs, polling and pinned cores have under 1% of the time to win
    here.
- **The matrix products take 85–95% of prefill and of batched decoding.** In
  the 8B's prefill, gate + up take 44–56% and down 25–34%.
  - The kernels compute in f32 on the ordinary cores, at about 4–5 TFLOPS.
    This is where TTFT is lost: 0.55 s against Dynamo's 0.06 s.
- **Attention grows with the context.** At 456 tokens it takes 42% of the
  1B's decode step and 22% of the 8B's (a plain kernel).

## Prefill on the Tensor Cores

Commit after cad010d. Batches of 9 rows or more (prompts, many sequences)
run their matrix products on the Tensor Cores with our own kernel:
- a block dequantizes 64 weight rows into shared memory as f16;
- it takes 32 or 128 columns of x as f16;
- it multiplies with `mma.sync` m16n8k16 and adds up in f32.

One token and batches of 2–8 stay in f32 on the ordinary cores.

`vi0os check` holds the kernel to a CPU reference that rounds the weights
and x to f16 the same way (within 3e-5). A 20-token prompt through the
whole model agrees with the f32 CPU model within 4e-3, with the same argmax
at every position, on all five models.

`vi0os profile`, prefill before → after:

| | 1B | 8B |
|---|---:|---:|
| 1 request, 21-token prompt | 15.3 → 11.4 ms | 82.1 → 49.2 ms |
| 1 request, 456-token prompt | 247 → 101 ms | 1682 → 529 ms |
| 8 requests, 21-token prompts | 82.5 → 32.2 ms | 577 → 183 ms |

- Decoding is unchanged: one token and 8 sequences at once (8 rows) do not
  use this kernel.
- The load test against Dynamo was not run again after this change.
- Not done from the same plan: fused attention, fusing the small ops, CUDA
  graphs. The profile above shows launches and the CPU at under 1% of a
  step, so the last two have little to give.
