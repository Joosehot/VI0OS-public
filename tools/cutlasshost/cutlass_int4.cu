// cutlasshost: CUTLASS's INT4 Tensor Core GEMM (s4 x s4 -> s32) on the same data and with the same
// checks and timing as tools/tcprobe tcgemm --s4, for the release's INT2/4 comparison (2026-12-01).
//
// CUTLASS (https://github.com/NVIDIA/cutlass, v3.5.1, BSD-3-Clause, Copyright (c) 2017 - 2024
// NVIDIA CORPORATION & AFFILIATES) is used as a library through its headers; it is not part of
// VI0OS. The kernel configuration follows CUTLASS's own unit test
// test/unit/gemm/device/gemm_s4t_s4n_s32t_tensor_op_s32_sm80.cu (128 x 256 block, 64 x 64 warp,
// 16 x 8 x 64 instruction), with the depth cut from 256 to 128 so that its shared memory fits the
// RTX 4070's 99 KB a block.
//
//   cutlass_int4 [--n N] [--int2] [--stages3] [--seconds S] [--launches L] [--save-c FILE]
//
// A row-major, B column-major (= tcgemm's Bt), C row-major int32; two int4 a byte, low nibble first
// (CUTLASS's int4b_t packing). Values from value(i, salt): -8 .. 7, or with --int2 -2 .. 1.
// Checks before timing: 4096 words against the CPU's int32 sums; a second launch equal word for word.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination_clamp.h"

template <int Stages>
using GemmS4 = cutlass::gemm::device::Gemm<
    cutlass::int4b_t, cutlass::layout::RowMajor, cutlass::int4b_t, cutlass::layout::ColumnMajor,
    int32_t, cutlass::layout::RowMajor, int32_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 256, 128>, cutlass::gemm::GemmShape<64, 64, 128>,
    cutlass::gemm::GemmShape<16, 8, 64>,
    cutlass::epilogue::thread::LinearCombinationClamp<int32_t, 128 / cutlass::sizeof_bits<int32_t>::value, int32_t, int32_t>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, Stages>;

static float value(uint64_t i, uint32_t salt) {
    uint32_t x = (uint32_t)i * 0x9E3779B1u ^ salt;
    x ^= x >> 15;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    return ((float)x / (float)UINT32_MAX) * 4.0f - 2.0f;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "cutlass_int4: %s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

template <int Stages>
static int run(uint64_t n, bool int2, double seconds, int launches, const char* save_c) {
    using Gemm = GemmS4<Stages>;
    auto small = [&](float v) -> int8_t {
        double d = int2 ? std::floor(v + 2.0) : std::floor((v + 2.0) * 4.0);
        d = std::min(std::max(d, 0.0), int2 ? 3.0 : 15.0);
        return (int8_t)d - (int2 ? 2 : 8);
    };
    size_t nn = n * n, kb = n / 2;
    std::vector<int8_t> ha(nn), hbt(nn);
    for (uint64_t i = 0; i < nn; i++) ha[i] = small(value(i, 0x1111));
    for (uint64_t k = 0; k < n; k++)
        for (uint64_t j = 0; j < n; j++) hbt[j * n + k] = small(value(k * n + j, 0x2222));
    auto pack = [&](const std::vector<int8_t>& v) {
        std::vector<uint8_t> p(n * kb, 0);
        for (size_t i = 0; i < nn; i++) {
            size_t r = i / n, k = i % n;
            p[r * kb + k / 2] |= (uint8_t)((v[i] & 15) << (4 * (k & 1)));
        }
        return p;
    };
    std::vector<uint8_t> pa = pack(ha), pb = pack(hbt);
    printf("cutlass_int4: CUTLASS v3.5.1 s4 GEMM, block 128x256x128, warp 64x64x128, %d stages; %llu x %llu x %llu, values %s\n",
           Stages, (unsigned long long)n, (unsigned long long)n, (unsigned long long)n, int2 ? "-2 .. 1 (INT2)" : "-8 .. 7 (INT4)");
    void *da, *db, *dc;
    CK(cudaMalloc(&da, n * kb));
    CK(cudaMalloc(&db, n * kb));
    CK(cudaMalloc(&dc, nn * 4));
    CK(cudaMemcpy(da, pa.data(), n * kb, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, pb.data(), n * kb, cudaMemcpyHostToDevice));
    int m = (int)n;
    typename Gemm::Arguments args({m, m, m},
                                  {(cutlass::int4b_t*)da, m}, {(cutlass::int4b_t*)db, m},
                                  {(int32_t*)dc, m}, {(int32_t*)dc, m}, {1, 0});
    Gemm gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) { fprintf(stderr, "cutlass_int4: can_implement failed\n"); return 1; }
    size_t ws = Gemm::get_workspace_size(args);
    void* dws = nullptr;
    if (ws) CK(cudaMalloc(&dws, ws));
    cutlass::Status st = gemm.initialize(args, dws);
    if (st != cutlass::Status::kSuccess) { fprintf(stderr, "cutlass_int4: initialize failed: %s\n", cutlassGetStatusString(st)); return 1; }
    auto launch = [&]() {
        cutlass::Status s = gemm();
        if (s != cutlass::Status::kSuccess) { fprintf(stderr, "cutlass_int4: launch failed: %s\n", cutlassGetStatusString(s)); exit(1); }
    };
    CK(cudaMemset(dc, 0xA5, nn * 4));
    launch();
    CK(cudaDeviceSynchronize());
    std::vector<int32_t> c1(nn), c2(nn);
    CK(cudaMemcpy(c1.data(), dc, nn * 4, cudaMemcpyDeviceToHost));
    std::vector<uint64_t> places = {0, 1, n - 1, n, nn / 2 + 7, nn - 1};
    uint32_t seed = 0x9E3779B9u;
    while (places.size() < 4096) {
        seed = seed * 1664525u + 1013904223u;
        places.push_back(((uint64_t)seed * 0x10001ull) % nn);
    }
    int bad = 0;
    for (uint64_t p : places) {
        uint64_t r = p / n, c = p % n;
        int64_t want = 0;
        for (uint64_t k = 0; k < n; k++) want += (int64_t)ha[r * n + k] * hbt[c * n + k];
        if ((int64_t)c1[p] != want) {
            if (bad < 4) fprintf(stderr, "cutlass_int4: word %llu: card %d, CPU %lld\n", (unsigned long long)p, c1[p], (long long)want);
            bad++;
        }
    }
    if (bad) { fprintf(stderr, "cutlass_int4: WRONG, %d of %zu words\n", bad, places.size()); return 1; }
    printf("cutlass_int4: RIGHT, %zu of %zu checked words equal the CPU's int32 sums\n", places.size(), places.size());
    if (save_c) {
        FILE* f = fopen(save_c, "wb");
        if (!f || fwrite(c1.data(), 4, nn, f) != nn) { fprintf(stderr, "cutlass_int4: cannot write %s\n", save_c); return 1; }
        fclose(f);
        printf("cutlass_int4: C saved to %s (%zu bytes)\n", save_c, nn * 4);
    }
    CK(cudaMemset(dc, 0xA5, nn * 4));
    launch();
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(c2.data(), dc, nn * 4, cudaMemcpyDeviceToHost));
    size_t differ = 0;
    for (size_t i = 0; i < nn; i++) differ += c1[i] != c2[i];
    printf("cutlass_int4: a second launch differs in %zu of %zu words\n", differ, nn);
    if (differ) return 1;
    CK(cudaProfilerStart());
    launch();
    CK(cudaDeviceSynchronize());
    CK(cudaProfilerStop());
    printf("cutlass_int4: the measured launch done\n");
    if (seconds > 0 || launches > 0) {
        std::vector<cudaEvent_t> ev(1);
        CK(cudaEventCreate(&ev[0]));
        CK(cudaEventRecord(ev[0]));
        size_t done = 0;
        for (;;) {
            cudaEvent_t x;
            CK(cudaEventCreate(&x));
            launch();
            CK(cudaEventRecord(x));
            ev.push_back(x);
            if (launches > 0) {
                if ((int)ev.size() > launches) break;
                continue;
            }
            size_t before = done;
            while (done + 1 < ev.size() && cudaEventQuery(ev[done + 1]) == cudaSuccess) done++;
            if (done > before) {
                float t = 0;
                CK(cudaEventElapsedTime(&t, ev[0], ev[done]));
                if (t >= seconds * 1e3) break;
            }
        }
        size_t L = ev.size() - 1;
        CK(cudaEventSynchronize(ev[L]));
        std::vector<double> ms(L);
        double total = 0;
        for (size_t i = 0; i < L; i++) {
            float t = 0;
            CK(cudaEventElapsedTime(&t, ev[i], ev[i + 1]));
            ms[i] = t;
            total += t;
        }
        std::vector<double> s = ms;
        std::sort(s.begin(), s.end());
        double ops = 2.0 * (double)n * (double)n * (double)n;
        printf("cutlass_int4: launch times (GPU events) median %.4f ms, lowest %.4f, highest %.4f, all %zu; tera-ops at the median %.4f\n", s[L / 2], s[0], s[L - 1], L, ops / (s[L / 2] * 1e-3) / 1e12);
        printf("cutlass_int4: all %zu launches in %.1f ms (GPU events, summed), mean %.4f ms; tera-ops over all of them %.4f\n", L, total, total / L, ops * L / (total * 1e-3) / 1e12);
    }
    return 0;
}

int main(int argc, char** argv) {
    uint64_t n = 8192;
    bool int2 = false, stages3 = false;
    double seconds = 0;
    int launches = 0;
    const char* save_c = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--n") && i + 1 < argc) n = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--int2")) int2 = true;
        else if (!strcmp(argv[i], "--stages3")) stages3 = true;
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "--launches") && i + 1 < argc) launches = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--save-c") && i + 1 < argc) save_c = argv[++i];
    }
    return stages3 ? run<3>(n, int2, seconds, launches, save_c) : run<4>(n, int2, seconds, launches, save_c);
}
