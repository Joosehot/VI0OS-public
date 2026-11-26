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

// The weights a lane owns in super-block `sb`: values sb * 256 + lane * 8 .. + 8.
// Every row is a whole number of 256-value super-blocks (checked when loading).
__device__ __forceinline__ void deq_q4k(const u8* row, int sb, int lane, float* w) {
    const int v0 = lane * 8, j = v0 / 64, o = v0 % 64, hi = o >= 32;
    const u8* b = row + sb * 144;
    float sc, m;
    scale_min_k4(2 * j + hi, b + 4, &sc, &m);
    float d = h2f(*(const u16*)b) * sc, dm = h2f(*(const u16*)(b + 2)) * m;
    const u8* qs = b + 16 + j * 32 + o % 32;
    for (int k = 0; k < 8; ++k) w[k] = d * (hi ? qs[k] >> 4 : qs[k] & 0xF) - dm;
}

__device__ __forceinline__ void deq_q5k(const u8* row, int sb, int lane, float* w) {
    const int v0 = lane * 8, j = v0 / 64, o = v0 % 64, hi = o >= 32, l = o % 32, bit = 2 * j + hi;
    const u8* b = row + sb * 176;
    float sc, m;
    scale_min_k4(bit, b + 4, &sc, &m);
    float d = h2f(*(const u16*)b) * sc, dm = h2f(*(const u16*)(b + 2)) * m;
    const u8* qh = b + 16 + l;
    const u8* qs = b + 48 + j * 32 + l;
    for (int k = 0; k < 8; ++k) w[k] = d * ((hi ? qs[k] >> 4 : qs[k] & 0xF) | (((qh[k] >> bit) & 1) << 4)) - dm;
}

__device__ __forceinline__ void deq_q6k(const u8* row, int sb, int lane, float* w) {
    const int v0 = lane * 8, n = v0 / 128, r = v0 % 128, qd = r / 32, l = r % 32, shift = 2 * qd, high = qd >= 2;
    const u8* b = row + sb * 210;
    const u8* ql = b + n * 64 + l + (qd & 1) * 32;
    const u8* qh = b + 128 + n * 32 + l;
    float d = h2f(*(const u16*)(b + 208)) * (signed char)b[192 + n * 8 + l / 16 + 2 * qd];
    for (int k = 0; k < 8; ++k) w[k] = d * (((high ? ql[k] >> 4 : ql[k] & 0xF) | (((qh[k] >> shift) & 3) << 4)) - 32);
}

__device__ __forceinline__ void deq_q8_0(const u8* row, int sb, int lane, float* w) {
    const int v0 = lane * 8;
    const u8* b = row + (sb * 8 + v0 / 32) * 34;
    float d = h2f(*(const u16*)b);
    for (int k = 0; k < 8; ++k) w[k] = d * (signed char)b[2 + v0 % 32 + k];
}

__device__ __forceinline__ void deq_f32(const u8* row, int sb, int lane, float* w) {
    const float* p = (const float*)row + sb * 256 + lane * 8;
    for (int k = 0; k < 8; ++k) w[k] = p[k];
}

__device__ __forceinline__ void deq_f16(const u8* row, int sb, int lane, float* w) {
    const u16* p = (const u16*)row + sb * 256 + lane * 8;
    for (int k = 0; k < 8; ++k) w[k] = h2f(p[k]);
}

// Y[c][r] = (acc ? Y[c][r] : 0) + W[r] . X[c]  for the n columns c (token rows of a batch).
// One warp per weight row, 8 rows per block; blockIdx.y picks 8 columns, so each weight
// is read once per 8 columns. X rows are ldx floats apart, Y rows ldy.
#define MATMUL(NAME, DEQ)                                                                        \
    extern "C" __global__ void NAME(const u8* w, const float* x, float* y, int rows, int cols,   \
                                    long long row_bytes, int n, int ldx, int ldy, int acc) {     \
        int r = blockIdx.x * 8 + threadIdx.y, c0 = blockIdx.y * 8, lane = threadIdx.x;           \
        if (r >= rows) return;                                                                   \
        int nc = min(8, n - c0);                                                                 \
        const u8* row = w + r * row_bytes;                                                       \
        float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, wv[8];                            \
        for (int sb = 0; sb < cols / 256; ++sb) {                                                \
            DEQ(row, sb, lane, wv);                                                              \
            for (int c = 0; c < 8; ++c) {                                                        \
                if (c >= nc) break;                                                              \
                const float4* xv = (const float4*)(x + (long long)(c0 + c) * ldx + sb * 256 + lane * 8); \
                float4 a = xv[0], b = xv[1];                                                     \
                s[c] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w +                  \
                        wv[4] * b.x + wv[5] * b.y + wv[6] * b.z + wv[7] * b.w;                   \
            }                                                                                    \
        }                                                                                        \
        for (int c = 0; c < 8; ++c) {                                                            \
            if (c >= nc) break;                                                                  \
            float v = warp_sum(s[c]);                                                            \
            if (lane == 0) {                                                                     \
                float* o = y + (long long)(c0 + c) * ldy + r;                                    \
                *o = acc ? *o + v : v;                                                           \
            }                                                                                    \
        }                                                                                        \
    }
MATMUL(matmul_q4k, deq_q4k)
MATMUL(matmul_q5k, deq_q5k)
MATMUL(matmul_q6k, deq_q6k)
MATMUL(matmul_q8_0, deq_q8_0)
MATMUL(matmul_f32, deq_f32)
MATMUL(matmul_f16, deq_f16)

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
