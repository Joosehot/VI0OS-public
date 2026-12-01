// VI0OS engine kernels. Compiled at runtime with NVRTC, so no host compiler is needed.
// Matrices are GGUF row-major: a row of `cols` values is `cols / block_values` blocks.
typedef unsigned char u8;
typedef unsigned short u16;

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// Q4_K / Q5_K 6-bit scale and min of sub-block j (0..7). Adapted from ggml (llama.cpp,
// ggml-quants.c get_scale_min_k4, https://github.com/ggml-org/llama.cpp), MIT, Copyright (c) 2023-2026
// The ggml authors. See THIRD_PARTY_NOTICES.md.
__device__ __forceinline__ void scale_min_k4(int j, const u8* q, float* sc, float* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Matrix types, as the template argument T of the matmul.
#define T_Q4K 0
#define T_Q5K 1
#define T_Q6K 2
#define T_Q8_0 3
#define T_F32 4
#define T_F16 5

// Bytes of one 256-value super-block of type T in VRAM. Every row is a whole number of
// them (checked when loading). Q6_K's 210-byte blocks are padded to 224 when loaded,
// so that every block starts on 16 bytes.
#define Q6K_BYTES 224
template <int T> __device__ __forceinline__ int sb_bytes() {
    return T == T_Q4K ? 144 : T == T_Q5K ? 176 : T == T_Q6K ? Q6K_BYTES : T == T_Q8_0 ? 272 : T == T_F32 ? 1024 : 512;
}

// A warp reads a super-block whole and once: each lane takes a 2-, 4- or 16-byte
// piece and makes its 8 weights w[], and xat() fetches the 8 values of x they
// multiply, in the same order. b is the super-block, x its 256 values of x.
template <int T> __device__ __forceinline__ void deq(const u8* b, int lane, float* w) {
    if (T == T_Q4K || T == T_Q5K) {
        // Lane: 4 bytes of quants = 4 values of sub-block 2j (low nibbles) and 4 of 2j + 1 (high).
        const int j = lane >> 3, o = (lane & 7) * 4;
        float sc0, m0, sc1, m1;
        scale_min_k4(2 * j, b + 4, &sc0, &m0);
        scale_min_k4(2 * j + 1, b + 4, &sc1, &m1);
        const float d = h2f(*(const u16*)b), dmin = h2f(*(const u16*)(b + 2));
        const float d0 = d * sc0, d1 = d * sc1, n0 = dmin * m0, n1 = dmin * m1;
        if (T == T_Q4K) {
            const unsigned q = *(const unsigned*)(b + 16 + j * 32 + o);
            for (int k = 0; k < 4; ++k) {
                w[k] = d0 * ((q >> (8 * k)) & 0xF) - n0;
                w[4 + k] = d1 * ((q >> (8 * k + 4)) & 0xF) - n1;
            }
        } else {
            const unsigned q = *(const unsigned*)(b + 48 + j * 32 + o), h = *(const unsigned*)(b + 16 + o);
            for (int k = 0; k < 4; ++k) {
                w[k] = d0 * (((q >> (8 * k)) & 0xF) | (((h >> (8 * k + 2 * j)) & 1) << 4)) - n0;
                w[4 + k] = d1 * (((q >> (8 * k + 4)) & 0xF) | (((h >> (8 * k + 2 * j + 1)) & 1) << 4)) - n1;
            }
        }
    } else if (T == T_Q6K) {
        // Lane: positions l0, l0 + 1 of each quarter of its 128-value half n.
        const int n = lane >> 4, l0 = (lane & 15) * 2;
        const u8* ql = b + n * 64;
        const signed char* sc = (const signed char*)(b + 192 + n * 8 + l0 / 16);
        const float d = h2f(*(const u16*)(b + 208));
        const unsigned a = *(const u16*)(ql + l0), c = *(const u16*)(ql + 32 + l0), h = *(const u16*)(b + 128 + n * 32 + l0);
        const float d0 = d * sc[0], d1 = d * sc[2], d2 = d * sc[4], d3 = d * sc[6];
        for (int i = 0; i < 2; ++i) {
            const unsigned la = (a >> (8 * i)) & 0xFF, lc = (c >> (8 * i)) & 0xFF, hh = (h >> (8 * i)) & 0xFF;
            w[i] = d0 * ((int)((la & 0xF) | ((hh & 3) << 4)) - 32);
            w[2 + i] = d1 * ((int)((lc & 0xF) | (((hh >> 2) & 3) << 4)) - 32);
            w[4 + i] = d2 * ((int)((la >> 4) | (((hh >> 4) & 3) << 4)) - 32);
            w[6 + i] = d3 * ((int)((lc >> 4) | (((hh >> 6) & 3) << 4)) - 32);
        }
    } else if (T == T_Q8_0) {
        // Lane: 8 values of 32-value block lane / 4.
        const u8* q = b + (lane >> 2) * 34;
        const float d = h2f(*(const u16*)q);
        const u16* p = (const u16*)(q + 2 + (lane & 3) * 8);
        for (int k = 0; k < 4; ++k) {
            const unsigned v = p[k];
            w[2 * k] = d * (signed char)(v & 0xFF);
            w[2 * k + 1] = d * (signed char)(v >> 8);
        }
    } else if (T == T_F32) {
        const float4* p = (const float4*)(b + lane * 32);
        const float4 a = p[0], c = p[1];
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
        w[4] = c.x; w[5] = c.y; w[6] = c.z; w[7] = c.w;
    } else {
        const uint4 v = *(const uint4*)(b + lane * 16);
        const unsigned u[4] = {v.x, v.y, v.z, v.w};
        for (int k = 0; k < 4; ++k) {
            w[2 * k] = h2f(u[k] & 0xFFFF);
            w[2 * k + 1] = h2f(u[k] >> 16);
        }
    }
}

template <int T> __device__ __forceinline__ void xat(const float* x, int lane, float* xv) {
    if (T == T_Q4K || T == T_Q5K) {
        const int j = lane >> 3, o = (lane & 7) * 4;
        const float4 a = *(const float4*)(x + j * 64 + o), c = *(const float4*)(x + j * 64 + 32 + o);
        xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
        xv[4] = c.x; xv[5] = c.y; xv[6] = c.z; xv[7] = c.w;
    } else if (T == T_Q6K) {
        const float* p = x + (lane >> 4) * 128 + (lane & 15) * 2;
        for (int q = 0; q < 4; ++q) {
            const float2 v = *(const float2*)(p + 32 * q);
            xv[2 * q] = v.x;
            xv[2 * q + 1] = v.y;
        }
    } else {
        const float4 a = *(const float4*)(x + lane * 8), c = *(const float4*)(x + lane * 8 + 4);
        xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
        xv[4] = c.x; xv[5] = c.y; xv[6] = c.z; xv[7] = c.w;
    }
}

// Y[c][r] = (acc ? Y[c][r] : 0) + W[r] . X[c]  for the n columns c (token rows of a batch).
// A warp takes R weight rows and C columns, 8 warps a block (blockIdx.x: 8 R rows,
// blockIdx.y: C columns). Every weight is read once per C columns and every value of
// x once per R rows: x would otherwise cost the caches far more traffic than the
// weights do. X rows are ldx floats apart, Y rows ldy.
template <int T, int R, int C>
__device__ __forceinline__ void matmul(const u8* w, const float* x, float* y, int rows, int cols,
                                       long long row_bytes, int n, int ldx, int ldy, int acc) {
    const int r0 = (blockIdx.x * 8 + threadIdx.y) * R, c0 = blockIdx.y * C, lane = threadIdx.x;
    if (r0 >= rows) return;
    const int nr = min(R, rows - r0), nc = min(C, n - c0), nsb = cols / 256;
    float s[R][C], wv[R][8], xv[8];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < C; ++c) s[i][c] = 0.f;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
#pragma unroll
        for (int i = 0; i < R; ++i)
            if (i < nr) deq<T>(w + (r0 + i) * row_bytes + sb * sb_bytes<T>(), lane, wv[i]);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            if (c < nc) {
                xat<T>(x + (long long)(c0 + c) * ldx + sb * 256, lane, xv);
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    float d = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) d += wv[i][k] * xv[k];
                    s[i][c] += d;
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (c < nc && i < nr) {
                const float v = warp_sum(s[i][c]);
                if (lane == 0) {
                    float* o = y + (long long)(c0 + c) * ldy + r0 + i;
                    *o = acc ? *o + v : v;
                }
            }
        }
    }
}

// mm8: batches (2 rows, 8 columns a warp: 2-3x faster than 1 or 4 rows, measured on
// every model); mv4 and mv1: one column, 4 rows or 1 row a warp (mv1 for matrices
// too small to fill the GPU with mv4).
#define MATMUL(SUFFIX, T)                                                                            \
    extern "C" __global__ void mm8_##SUFFIX(const u8* w, const float* x, float* y, int rows, int cols, \
                                            long long rb, int n, int ldx, int ldy, int acc) {      \
        matmul<T, 2, 8>(w, x, y, rows, cols, rb, n, ldx, ldy, acc);                                  \
    }                                                                                                \
    extern "C" __global__ void mv4_##SUFFIX(const u8* w, const float* x, float* y, int rows, int cols, \
                                            long long rb, int n, int ldx, int ldy, int acc) {      \
        matmul<T, 4, 1>(w, x, y, rows, cols, rb, n, ldx, ldy, acc);                                  \
    }                                                                                                \
    extern "C" __global__ void mv1_##SUFFIX(const u8* w, const float* x, float* y, int rows, int cols, \
                                            long long rb, int n, int ldx, int ldy, int acc) {      \
        matmul<T, 1, 1>(w, x, y, rows, cols, rb, n, ldx, ldy, acc);                                  \
    }
MATMUL(q4k, T_Q4K)
MATMUL(q5k, T_Q5K)
MATMUL(q6k, T_Q6K)
MATMUL(q8_0, T_Q8_0)
MATMUL(f32, T_F32)
MATMUL(f16, T_F16)

// Q4_K / Q5_K / Q6_K rows with wide reads: 8 lanes take a super-block (16 bytes of
// quants each, 32 values), so a warp covers 4 super-blocks a pass. A lane makes its 32
// weights once and uses them for every column. They are two runs of 16 positions in
// the super-block: w[0..16] at run0, w[16..32] at run1.
template <int T> __device__ __forceinline__ void runs(int part, int* run0, int* run1) {
    if (T == T_Q6K) {
        const int base = (part >> 2) * 128 + ((part & 3) >> 1) * 32 + (part & 1) * 16;
        *run0 = base;
        *run1 = base + 64;
    } else {
        const int base = (part >> 1) * 64 + (part & 1) * 16;
        *run0 = base;
        *run1 = base + 32;
    }
}

__device__ __forceinline__ unsigned byte_of(const unsigned* q, int i) { return (q[i >> 2] >> (8 * (i & 3))) & 0xFF; }

template <int T> __device__ __forceinline__ void deq32(const u8* b, int part, float* w) {
    if (T == T_Q6K) {
        const int n = part >> 2, hq = (part & 3) >> 1, l0 = (part & 1) * 16;
        const uint4 a = *(const uint4*)(b + n * 64 + hq * 32 + l0), h4 = *(const uint4*)(b + 128 + n * 32 + l0);
        const unsigned ql[4] = {a.x, a.y, a.z, a.w}, qh[4] = {h4.x, h4.y, h4.z, h4.w};
        const signed char* sc = (const signed char*)(b + 192 + n * 8 + (part & 1) + 2 * hq);
        const float d = h2f(*(const u16*)(b + 208)), d0 = d * sc[0], d1 = d * sc[4];
        const int slo = 2 * hq, shi = 2 * hq + 4;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned l = byte_of(ql, i), h = byte_of(qh, i);
            w[i] = d0 * ((int)((l & 0xF) | (((h >> slo) & 3) << 4)) - 32);
            w[16 + i] = d1 * ((int)((l >> 4) | (((h >> shi) & 3) << 4)) - 32);
        }
    } else {
        const int j = part >> 1, o = (part & 1) * 16;
        float sc0, m0, sc1, m1;
        scale_min_k4(2 * j, b + 4, &sc0, &m0);
        scale_min_k4(2 * j + 1, b + 4, &sc1, &m1);
        const float d = h2f(*(const u16*)b), dmin = h2f(*(const u16*)(b + 2));
        const float d0 = d * sc0, d1 = d * sc1, n0 = dmin * m0, n1 = dmin * m1;
        const uint4 a = *(const uint4*)(b + (T == T_Q4K ? 16 : 48) + j * 32 + o);
        const unsigned q[4] = {a.x, a.y, a.z, a.w};
        if (T == T_Q4K) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const unsigned v = byte_of(q, i);
                w[i] = d0 * (v & 0xF) - n0;
                w[16 + i] = d1 * (v >> 4) - n1;
            }
        } else {
            const uint4 h4 = *(const uint4*)(b + 16 + o);
            const unsigned qh[4] = {h4.x, h4.y, h4.z, h4.w};
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const unsigned v = byte_of(q, i), h = byte_of(qh, i);
                w[i] = d0 * ((v & 0xF) | (((h >> (2 * j)) & 1) << 4)) - n0;
                w[16 + i] = d1 * ((v >> 4) | (((h >> (2 * j + 1)) & 1) << 4)) - n1;
            }
        }
    }
}

// Like matmul<T, 1, C> (one weight row a warp, C columns), with the wide reads. Used for
// one column: for batches the wide lanes spend more on loading x than they save
// (measured), so batches take matmul<T, 2, 8>.
template <int T, int C>
__device__ __forceinline__ void matmul_wide(const u8* w, const float* x, float* y, int rows, int cols,
                                            long long row_bytes, int n, int ldx, int ldy, int acc) {
    const int r = blockIdx.x * 8 + threadIdx.y, c0 = blockIdx.y * C, lane = threadIdx.x, part = lane & 7;
    if (r >= rows) return;
    const int nc = min(C, n - c0), nsb = cols / 256;
    int run0, run1;
    runs<T>(part, &run0, &run1);
    const u8* row = w + r * row_bytes;
    float s[C], wv[32];
#pragma unroll
    for (int c = 0; c < C; ++c) s[c] = 0.f;
#pragma unroll 2
    for (int sb = lane >> 3; sb < nsb; sb += 4) {
        deq32<T>(row + sb * sb_bytes<T>(), part, wv);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            if (c < nc) {
                const float* xb = x + (long long)(c0 + c) * ldx + sb * 256;
                float d = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 a = *(const float4*)(xb + run0 + 4 * k), b = *(const float4*)(xb + run1 + 4 * k);
                    d += wv[4 * k] * a.x + wv[4 * k + 1] * a.y + wv[4 * k + 2] * a.z + wv[4 * k + 3] * a.w;
                    d += wv[16 + 4 * k] * b.x + wv[17 + 4 * k] * b.y + wv[18 + 4 * k] * b.z + wv[19 + 4 * k] * b.w;
                }
                s[c] += d;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
        if (c < nc) {
            const float v = warp_sum(s[c]);
            if (lane == 0) {
                float* o = y + (long long)(c0 + c) * ldy + r;
                *o = acc ? *o + v : v;
            }
        }
    }
}

#define MATMUL_WIDE(SUFFIX, T)                                                                       \
    extern "C" __global__ void mw_##SUFFIX(const u8* w, const float* x, float* y, int rows, int cols,  \
                                           long long rb, int n, int ldx, int ldy, int acc) {       \
        matmul_wide<T, 1>(w, x, y, rows, cols, rb, n, ldx, ldy, acc);                                \
    }
MATMUL_WIDE(q4k, T_Q4K)
MATMUL_WIDE(q5k, T_Q5K)
MATMUL_WIDE(q6k, T_Q6K)

// Tensor Cores for big batches (prompts, many sequences): a block of 8 warps takes 64
// weight rows by 128 columns of x, half a super-block (128 values) at a time. The
// rows are dequantized into shared memory as f16 (deq<T>, so every type works), the
// columns come in already as f16 (to_f16), and each warp multiplies 32 rows by 32
// columns with mma.sync m16n8k16, adding up in f32. A weight is dequantized once per
// 128 columns.
#define TC_M 64
#define TC_KP (128 + 8)  // a row of 128 halves, padded so a warp's reads hit different banks

__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}

// o[i] = x[i] as f16, for the columns the Tensor Cores read.
extern "C" __global__ void to_f16(const float* x, u16* o, long long n) {
    const long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 v = *(const float4*)(x + i);
        *(uint2*)(o + i) = make_uint2(f2h(v.x) | ((unsigned)f2h(v.y) << 16), f2h(v.z) | ((unsigned)f2h(v.w) << 16));
    } else {
        for (long long k = i; k < n; ++k) o[k] = f2h(x[k]);
    }
}

// Where in its super-block value k (0..7) of a lane's deq<T> lies.
template <int T> __device__ __forceinline__ int pos8(int lane, int k) {
    if (T == T_Q4K || T == T_Q5K) return (lane >> 3) * 64 + (lane & 7) * 4 + (k & 3) + (k >> 2) * 32;
    if (T == T_Q6K) return (lane >> 4) * 128 + (lane & 15) * 2 + (k & 1) + (k >> 1) * 32;
    return lane * 8 + k;
}

__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// NB: the block's columns, 128 for long batches or 32 for short ones (a wide block
// would be mostly empty, and too few blocks would fill the GPU).
template <int T, int NB>
__device__ __forceinline__ void matmul_tc(const u8* w, const u16* xh, float* y, int rows, int cols,
                                          long long row_bytes, int n, int ldx, int ldy, int acc) {
    extern __shared__ __align__(16) u16 smem[];
    u16(*as)[TC_KP] = (u16(*)[TC_KP])smem;
    u16(*bs)[TC_KP] = (u16(*)[TC_KP])(smem + TC_M * TC_KP);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int NI = NB / 32;  // n8 tiles a warp
    const int r0 = blockIdx.x * TC_M, c0 = blockIdx.y * NB, wr = (warp >> 2) * 32, wc = (warp & 3) * (NB / 4);
    float c[2][NB / 32][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NI; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) c[i][j][e] = 0.f;
    for (int kb = 0; kb < cols / 128; ++kb) {
        const int sb = kb >> 1, h = kb & 1;
        for (int k = tid; k < TC_M * 16; k += 256) {
            const int rr = k >> 4, ln = h * 16 + (k & 15);
            float wv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (r0 + rr < rows) deq<T>(w + (r0 + rr) * row_bytes + sb * sb_bytes<T>(), ln, wv);
#pragma unroll
            for (int e = 0; e < 8; ++e) as[rr][pos8<T>(ln, e) - h * 128] = f2h(wv[e]);
        }
        for (int k = tid; k < NB * 16; k += 256) {
            const int cc = k >> 4, v = (k & 15) * 8;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (c0 + cc < n) val = *(const uint4*)(xh + (long long)(c0 + cc) * ldx + kb * 128 + v);
            *(uint4*)&bs[cc][v] = val;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            unsigned a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r = wr + mi * 16 + g;
                a[mi][0] = *(const unsigned*)&as[r][kk + 2 * t];
                a[mi][1] = *(const unsigned*)&as[r + 8][kk + 2 * t];
                a[mi][2] = *(const unsigned*)&as[r][kk + 2 * t + 8];
                a[mi][3] = *(const unsigned*)&as[r + 8][kk + 2 * t + 8];
            }
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int col = wc + ni * 8 + g;
                const unsigned b0 = *(const unsigned*)&bs[col][kk + 2 * t], b1 = *(const unsigned*)&bs[col][kk + 2 * t + 8];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) mma16816(c[mi][ni], a[mi], b0, b1);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = r0 + wr + mi * 16 + g + (e >= 2 ? 8 : 0), col = c0 + wc + ni * 8 + 2 * t + (e & 1);
                if (row < rows && col < n) {
                    float* o = y + (long long)col * ldy + row;
                    *o = acc ? *o + c[mi][ni][e] : c[mi][ni][e];
                }
            }
        }
    }
}

#define MATMUL_TC(SUFFIX, T) \
    extern "C" __global__ void tc_##SUFFIX(const u8* w, const u16* xh, float* y, int rows, int cols, long long rb, int n, int ldx, int ldy, int acc) { \
        matmul_tc<T, 128>(w, xh, y, rows, cols, rb, n, ldx, ldy, acc); \
    } \
    extern "C" __global__ void tcs_##SUFFIX(const u8* w, const u16* xh, float* y, int rows, int cols, long long rb, int n, int ldx, int ldy, int acc) { \
        matmul_tc<T, 32>(w, xh, y, rows, cols, rb, n, ldx, ldy, acc); \
    }
MATMUL_TC(q4k, T_Q4K)
MATMUL_TC(q5k, T_Q5K)
MATMUL_TC(q6k, T_Q6K)
MATMUL_TC(q8_0, T_Q8_0)
MATMUL_TC(f32, T_F32)
MATMUL_TC(f16, T_F16)

// One value of a row, for embedding lookups.
__device__ float val_q4k(const u8* row, int i) {
    const u8* b = row + (i / 256) * 144;
    int v = i % 256, j = v / 64, o = v % 64, hi = o >= 32;
    float sc, m;
    scale_min_k4(2 * j + hi, b + 4, &sc, &m);
    u8 q = b[16 + j * 32 + o % 32];
    return h2f(*(const u16*)b) * sc * (hi ? q >> 4 : q & 0xF) - h2f(*(const u16*)(b + 2)) * m;
}
__device__ float val_q5k(const u8* row, int i) {
    const u8* b = row + (i / 256) * 176;
    int v = i % 256, j = v / 64, o = v % 64, hi = o >= 32, l = o % 32, bit = 2 * j + hi;
    float sc, m;
    scale_min_k4(bit, b + 4, &sc, &m);
    u8 q = b[48 + j * 32 + l];
    int qv = (hi ? q >> 4 : q & 0xF) | (((b[16 + l] >> bit) & 1) << 4);
    return h2f(*(const u16*)b) * sc * qv - h2f(*(const u16*)(b + 2)) * m;
}
__device__ float val_q6k(const u8* row, int i) {
    const u8* b = row + (i / 256) * Q6K_BYTES;
    int v = i % 256, n = v / 128, r = v % 128, qd = r / 32, l = r % 32;
    u8 ql = b[n * 64 + l + (qd & 1) * 32], qh = b[128 + n * 32 + l];
    int q = (((qd >= 2) ? (ql >> 4) : (ql & 0xF)) | (((qh >> (2 * qd)) & 3) << 4)) - 32;
    return h2f(*(const u16*)(b + 208)) * (signed char)b[192 + n * 8 + l / 16 + 2 * qd] * q;
}
__device__ float val_q8_0(const u8* row, int i) {
    const u8* b = row + (i / 32) * 34;
    return h2f(*(const u16*)b) * (signed char)b[2 + i % 32];
}
__device__ float val_f32(const u8* row, int i) { return ((const float*)row)[i]; }
__device__ float val_f16(const u8* row, int i) { return h2f(((const u16*)row)[i]); }

// out[r] = row toks[r] of W, for embedding lookups (blockIdx.y = r).
#define GETROW(NAME, VAL)                                                                         \
    extern "C" __global__ void NAME(const u8* w, float* out, const int* toks, int cols, long long row_bytes) { \
        int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;                            \
        if (i < cols) out[(long long)r * cols + i] = VAL(w + toks[r] * row_bytes, i);             \
    }
GETROW(getrow_q4k, val_q4k)
GETROW(getrow_q5k, val_q5k)
GETROW(getrow_q6k, val_q6k)
GETROW(getrow_q8_0, val_q8_0)
GETROW(getrow_f32, val_f32)
GETROW(getrow_f16, val_f16)

__device__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? sh[threadIdx.x] : 0.f;
    if (w == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

__device__ float block_max(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? sh[threadIdx.x] : -1e30f;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

// out = x / rms(x) * w, one block per row of n (in place is fine).
extern "C" __global__ void rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
    __shared__ float sh[32];
    x += (long long)blockIdx.x * n;
    out += (long long)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    float inv = rsqrtf(block_sum(s, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv * w[i];
}

// Rotary embedding in place on `heads` vectors of `head_dim` in each row (rows ld floats
// apart, row r at position pos[r]), rotating the first `rot_dim` values.
// neox: pairs (i, i + rot_dim/2); otherwise adjacent pairs (2i, 2i+1).
// factors: optional per-pair frequency divisors (llama3 rope_freqs, phi3 rope factors).
extern "C" __global__ void rope(float* v, int heads, int head_dim, int rot_dim, const int* pos, int ld,
                                float theta, const float* factors, int neox, float mscale) {
    int half = rot_dim / 2;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= heads * half) return;
    int h = t / half, i = t % half;
    float freq = powf(theta, -2.f * i / rot_dim);
    if (factors) freq /= factors[i];
    float a = pos[blockIdx.y] * freq, c = cosf(a) * mscale, s = sinf(a) * mscale;
    float* p = v + (long long)blockIdx.y * ld + h * head_dim;
    int i0 = neox ? i : 2 * i, i1 = neox ? i + half : 2 * i + 1;
    float x0 = p[i0], x1 = p[i1];
    p[i0] = x0 * c - x1 * s;
    p[i1] = x0 * s + x1 * c;
}

// The KV cache is a pool of pages of PAGE positions; a cache row is [kv_heads * head_dim].
// Row r's key and value go to cache row slot[r].
#define PAGE 16
extern "C" __global__ void kv_store(const float* k, const float* v, float* kc, float* vc, const int* slot,
                                    int kv_dim, int ld) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= kv_dim) return;
    long long d = (long long)slot[r] * kv_dim + i;
    kc[d] = k[(long long)r * ld + i];
    vc[d] = v[(long long)r * ld + i];
}

// Attention of row r (blockIdx.y) at position pos[r] over positions 0..pos[r] of its
// sequence, whose pages are table[r * maxp ..]; one block per query head (blockIdx.x).
// Query rows are ldq floats apart. Scores live in dynamic shared memory.
extern "C" __global__ void attention(const float* q, const float* kc, const float* vc, float* out,
                                     int heads, int kv_heads, int head_dim, const int* pos,
                                     const int* table, int maxp, int ldq, float scale) {
    extern __shared__ float s[];
    __shared__ float sh[32];
    int h = blockIdx.x, r = blockIdx.y, kvh = h / (heads / kv_heads), kv_dim = kv_heads * head_dim;
    int len = pos[r] + 1;
    const int* tb = table + (long long)r * maxp;
    const float* qh = q + (long long)r * ldq + h * head_dim;
    float mx = -1e30f;
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        const float* k = kc + (long long)(tb[t / PAGE] * PAGE + t % PAGE) * kv_dim + kvh * head_dim;
        float d = 0.f;
        for (int i = 0; i < head_dim; ++i) d += qh[i] * k[i];
        s[t] = d * scale;
        mx = fmaxf(mx, s[t]);
    }
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        s[t] = __expf(s[t] - mx);
        sum += s[t];
    }
    sum = block_sum(sum, sh);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float o = 0.f;
        for (int t = 0; t < len; ++t) o += s[t] * vc[(long long)(tb[t / PAGE] * PAGE + t % PAGE) * kv_dim + kvh * head_dim + i];
        out[((long long)r * heads + h) * head_dim + i] = o / sum;
    }
}

// out[r][i] = silu(g[r][i]) * u[r][i]; inputs ld floats per row, out n.
extern "C" __global__ void silu_mul(const float* g, const float* u, float* out, int n, int ld) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    long long r = blockIdx.y;
    if (i < n) {
        float a = g[r * ld + i];
        out[r * n + i] = a / (1.f + __expf(-a)) * u[r * ld + i];
    }
}

// x[r][i] += b[i] for every row r (rows ld floats apart).
extern "C" __global__ void add_rows(float* x, const float* b, int n, int ld) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[(long long)blockIdx.y * ld + i] += b[i];
}

// o[r] = x[idx[r]], rows of n.
extern "C" __global__ void gather(const float* x, float* o, const int* idx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[(long long)blockIdx.y * n + i] = x[(long long)idx[blockIdx.y] * n + i];
}

// out[r] = argmax of the first n values of row r of x (rows ld apart), one block per row.
extern "C" __global__ void argmax(const float* x, int n, int ld, int* out) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    x += (long long)blockIdx.x * ld;
    float v = -1e30f;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (x[i] > v) { v = x[i]; idx = i; }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = idx;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st && bv[threadIdx.x + st] > bv[threadIdx.x]) {
            bv[threadIdx.x] = bv[threadIdx.x + st];
            bi[threadIdx.x] = bi[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}

// Reads n 16-byte words and folds them into one word per block: the read speed of
// VRAM with nothing else, the ceiling the matrix kernels are measured against.
extern "C" __global__ void read_only(const uint4* p, long long n, unsigned* out) {
    unsigned acc = 0;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678) out[blockIdx.x] = acc;
}
