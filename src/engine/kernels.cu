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

// Q4_K / Q5_K 6-bit scale and min of sub-block j (0..7).
__device__ __forceinline__ void scale_min_k4(int j, const u8* q, float* sc, float* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Each lane owns 8 consecutive values of every 256-value super-block.
// Returns the lane's partial dot product of one row with x.
__device__ float dot_q4k(const u8* row, const float* x, int cols, int lane) {
    float acc = 0.f;
    const int v0 = lane * 8, j = v0 / 64, o = v0 % 64, hi = o >= 32, qoff = j * 32 + (o % 32);
    for (int sb = 0; sb < cols / 256; ++sb) {
        const u8* b = row + sb * 144;
        float d = h2f(*(const u16*)b), dmin = h2f(*(const u16*)(b + 2)), sc, m;
        scale_min_k4(2 * j + hi, b + 4, &sc, &m);
        const u8* qs = b + 16 + qoff;
        const float* xv = x + sb * 256 + v0;
        float sq = 0.f, sx = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int q = hi ? (qs[k] >> 4) : (qs[k] & 0xF);
            sq += q * xv[k];
            sx += xv[k];
        }
        acc += d * sc * sq - dmin * m * sx;
    }
    return acc;
}

__device__ float dot_q5k(const u8* row, const float* x, int cols, int lane) {
    float acc = 0.f;
    const int v0 = lane * 8, j = v0 / 64, o = v0 % 64, hi = o >= 32, l = o % 32, bit = 2 * j + hi;
    for (int sb = 0; sb < cols / 256; ++sb) {
        const u8* b = row + sb * 176;
        float d = h2f(*(const u16*)b), dmin = h2f(*(const u16*)(b + 2)), sc, m;
        scale_min_k4(bit, b + 4, &sc, &m);
        const u8* qh = b + 16 + l;
        const u8* qs = b + 48 + j * 32 + l;
        const float* xv = x + sb * 256 + v0;
        float sq = 0.f, sx = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int q = (hi ? (qs[k] >> 4) : (qs[k] & 0xF)) | (((qh[k] >> bit) & 1) << 4);
            sq += q * xv[k];
            sx += xv[k];
        }
        acc += d * sc * sq - dmin * m * sx;
    }
    return acc;
}

__device__ float dot_q6k(const u8* row, const float* x, int cols, int lane) {
    float acc = 0.f;
    const int v0 = lane * 8, n = v0 / 128, r = v0 % 128, qd = r / 32, l = r % 32;
    const int ql_off = n * 64 + l + (qd & 1) * 32, qh_off = n * 32 + l, shift = 2 * qd;
    const int sc_off = n * 8 + l / 16 + 2 * qd, high = qd >= 2;
    for (int sb = 0; sb < cols / 256; ++sb) {
        const u8* b = row + sb * 210;
        const u8* ql = b + ql_off;
        const u8* qh = b + 128 + qh_off;
        float d = h2f(*(const u16*)(b + 208)) * (signed char)b[192 + sc_off];
        const float* xv = x + sb * 256 + v0;
        float sq = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int q = ((high ? (ql[k] >> 4) : (ql[k] & 0xF)) | (((qh[k] >> shift) & 3) << 4)) - 32;
            sq += q * xv[k];
        }
        acc += d * sq;
    }
    return acc;
}

__device__ float dot_q8_0(const u8* row, const float* x, int cols, int lane) {
    float acc = 0.f;
    for (int bk = 0; bk < cols / 32; ++bk) {
        const u8* b = row + bk * 34;
        acc += h2f(*(const u16*)b) * (signed char)b[2 + lane] * x[bk * 32 + lane];
    }
    return acc;
}

__device__ float dot_f32(const u8* row, const float* x, int cols, int lane) {
    const float* w = (const float*)row;
    float acc = 0.f;
    for (int i = lane; i < cols; i += 32) acc += w[i] * x[i];
    return acc;
}

__device__ float dot_f16(const u8* row, const float* x, int cols, int lane) {
    const u16* w = (const u16*)row;
    float acc = 0.f;
    for (int i = lane; i < cols; i += 32) acc += h2f(w[i]) * x[i];
    return acc;
}

// y[r] = (acc ? y[r] : 0) + W[r] . x   -- one warp per row, 8 rows per block.
#define MATVEC(NAME, DOT)                                                                   \
    extern "C" __global__ void NAME(const u8* w, const float* x, float* y, int rows,        \
                                    int cols, long long row_bytes, int acc) {               \
        int r = blockIdx.x * 8 + threadIdx.y;                                               \
        if (r >= rows) return;                                                              \
        float s = warp_sum(DOT(w + r * row_bytes, x, cols, threadIdx.x));                   \
        if (threadIdx.x == 0) y[r] = acc ? y[r] + s : s;                                    \
    }
MATVEC(matvec_q4k, dot_q4k)
MATVEC(matvec_q5k, dot_q5k)
MATVEC(matvec_q6k, dot_q6k)
MATVEC(matvec_q8_0, dot_q8_0)
MATVEC(matvec_f32, dot_f32)
MATVEC(matvec_f16, dot_f16)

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
    const u8* b = row + (i / 256) * 210;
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

#define GETROW(NAME, VAL)                                                                         \
    extern "C" __global__ void NAME(const u8* w, float* out, int row, int cols, long long row_bytes) { \
        int i = blockIdx.x * blockDim.x + threadIdx.x;                                            \
        if (i < cols) out[i] = VAL(w + row * row_bytes, i);                                       \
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

// out = x / rms(x) * w   (one block)
extern "C" __global__ void rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
    __shared__ float sh[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    float inv = rsqrtf(block_sum(s, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv * w[i];
}

// Rotary embedding in place on `heads` vectors of `head_dim`, rotating the first `rot_dim`.
// neox: pairs (i, i + rot_dim/2); otherwise adjacent pairs (2i, 2i+1).
// factors: optional per-pair frequency divisors (llama3 rope_freqs, phi3 rope factors).
extern "C" __global__ void rope(float* v, int heads, int head_dim, int rot_dim, int pos,
                                float theta, const float* factors, int neox, float mscale) {
    int half = rot_dim / 2;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= heads * half) return;
    int h = t / half, i = t % half;
    float freq = powf(theta, -2.f * i / rot_dim);
    if (factors) freq /= factors[i];
    float a = pos * freq, c = cosf(a) * mscale, s = sinf(a) * mscale;
    float* p = v + h * head_dim;
    int i0 = neox ? i : 2 * i, i1 = neox ? i + half : 2 * i + 1;
    float x0 = p[i0], x1 = p[i1];
    p[i0] = x0 * c - x1 * s;
    p[i1] = x0 * s + x1 * c;
}

// Decode attention: one block per query head over `len` cached positions.
// Cache rows are [position][kv_heads * head_dim]. Scores live in dynamic shared memory.
extern "C" __global__ void attention(const float* q, const float* kc, const float* vc, float* out,
                                     int heads, int kv_heads, int head_dim, int len, float scale) {
    extern __shared__ float s[];
    __shared__ float sh[32];
    int h = blockIdx.x, kvh = h / (heads / kv_heads), kv_dim = kv_heads * head_dim;
    const float* qh = q + h * head_dim;
    float mx = -1e30f;
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        const float* k = kc + (long long)t * kv_dim + kvh * head_dim;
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
        for (int t = 0; t < len; ++t) o += s[t] * vc[(long long)t * kv_dim + kvh * head_dim + i];
        out[h * head_dim + i] = o / sum;
    }
}

// out[i] = silu(g[i]) * u[i]
extern "C" __global__ void silu_mul(const float* g, const float* u, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = g[i] / (1.f + __expf(-g[i])) * u[i];
}

// x[i] += y[i]
extern "C" __global__ void add(float* x, const float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// out[0] = argmax(x)   (one block)
extern "C" __global__ void argmax(const float* x, int n, int* out) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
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
    if (threadIdx.x == 0) out[0] = bi[0];
}
