#include "../../../common_hip/bench_timing.h"
#include "layout.h"
#include <algorithm>
#include <cstring>
#include <iterator>
#include <vector>

using namespace overlap;

// Touch every candidate line in both layouts. The observable reduction keeps
// the primer loads live even when making a trace with the clock warmer off.
extern "C" __global__ void l2_overlap_prime(const uint32_t *data, uint32_t *out,
                                             unsigned region, unsigned base,
                                             unsigned stride, unsigned k) {
    if (threadIdx.x != 0) return;
    const uint32_t *hot = data + blockIdx.x * region + base;
    uint32_t sum = 0;
    for (unsigned i = 0; i < k + 2; ++i) {
        unsigned word = (i < 2 ? i * line_words : 2 * line_words + (i - 2) * stride);
        uint32_t value;
        asm volatile("global_load_dword %0, %1, off nt\n\ts_waitcnt vmcnt(0)"
                     : "=v"(value) : "v"(hot + word) : "memory");
        sum += value;
    }
    out[blockIdx.x] = sum;
}

// One asm block keeps the compiler from scheduling a consumer or a wait
// between requests. v8..v71 hold the outstanding independent load results.
// v2 walks byte offsets from the scalar base. v4/v5 hold the two hot reads.
#define INDEPENDENT_LOADS \
    "global_load_dword v[8+idx], v2, %[hot] nt\n\t" \
    "v_add_u32 v2, %[stride], v2\n\t" \
    ".set idx, idx+1\n\t"

template <unsigned K>
__device__ __forceinline__ void measure(uint32_t *data, uint32_t *out, unsigned region,
                                       unsigned base, unsigned stride, unsigned store_word) {
    if (threadIdx.x != 0) return;
    uint32_t *hot = data + blockIdx.x * region + base;
    uint32_t sum = 0;
    for (unsigned r = 1; r <= rounds; ++r) {
        asm volatile(
            "v_mov_b32 v2, 256\n\t"
            "global_load_dword v4, %[zero], %[hot] nt\n\t"
            ".set idx, 0\n\t"
            ".rept %c[count] / 2\n\t" INDEPENDENT_LOADS ".endr\n\t"
            "global_store_dword %[store], %[round], %[hot] nt\n\t"
            ".rept %c[count] - %c[count] / 2\n\t" INDEPENDENT_LOADS ".endr\n\t"
            "global_load_dword v5, %[zero], %[hot] offset:4 nt\n\t"
            "s_waitcnt vmcnt(0)\n\t"
            "v_add_u32 %[sum], %[sum], v4\n\t"
            "v_add_u32 %[sum], %[sum], v5\n\t"
            ".set idx, 0\n\t"
            ".rept %c[count]\n\t"
            "v_add_u32 %[sum], %[sum], v[8+idx]\n\t"
            ".set idx, idx+1\n\t"
            ".endr"
            : [sum] "+v"(sum)
            : [hot] "s"(hot), [zero] "v"(0u), [store] "v"(store_word * 4), [stride] "s"(stride * 4),
              [round] "v"(r), [count] "n"(K)
            : "memory", "v2", "v4", "v5",
              "v8","v9","v10","v11","v12","v13","v14","v15",
              "v16","v17","v18","v19","v20","v21","v22","v23",
              "v24","v25","v26","v27","v28","v29","v30","v31",
              "v32","v33","v34","v35","v36","v37","v38","v39",
              "v40","v41","v42","v43","v44","v45","v46","v47",
              "v48","v49","v50","v51","v52","v53","v54","v55",
              "v56","v57","v58","v59","v60","v61","v62","v63",
              "v64","v65","v66","v67","v68","v69","v70","v71");
    }
    out[blockIdx.x] = sum;
}

#define EACH_K(X) X(0) X(1) X(4) X(8) X(16) X(32) X(64)
#define DEFINE_KERNEL(K) \
    extern "C" __global__ void l2_overlap_k##K(uint32_t *data, uint32_t *out, unsigned region, \
                                               unsigned base, unsigned stride, unsigned store) { \
        measure<K>(data, out, region, base, stride, store); \
    }
EACH_K(DEFINE_KERNEL)

static const char *param(const char *name, const char *fallback) {
    const char *value = std::getenv(name);
    return value ? value : fallback;
}

int main() {
    const char *k_text = param("BENCH_PARAM_k", "0");
    char *end;
    long k = strtol(k_text, &end, 10);
    if (end == k_text || *end || std::find(std::begin(k_values), std::end(k_values), k) == std::end(k_values)) {
        fprintf(stderr, "k must be 0, 1, 4, 8, 16, 32 or 64\n");
        return EXIT_FAILURE;
    }
    const char *mode = param("BENCH_PARAM_mode", "conflict");
    const bool control = strcmp(mode, "control") == 0;
    const char *mapping = param("BENCH_PARAM_mapping", "compact");
    const bool shifted = strcmp(mapping, "shifted") == 0;
    if ((!control && strcmp(mode, "conflict")) || (!shifted && strcmp(mapping, "compact"))) {
        fprintf(stderr, "invalid mode or mapping\n");
        return EXIT_FAILURE;
    }
    int device;
    hipDeviceProp_t props;
    BENCH_TIMING_CHECK(hipGetDevice(&device));
    BENCH_TIMING_CHECK(hipGetDeviceProperties(&props, device));
    if (strncmp(props.gcnArchName, "gfx942", 6) || (props.gcnArchName[6] && props.gcnArchName[6] != ':')) {
        fprintf(stderr, "l2_overlap requires gfx942, found %s\n", props.gcnArchName);
        return EXIT_FAILURE;
    }

    Layout layout{static_cast<unsigned>(k), shifted ? 7u : 0u, shifted ? 3u : 1u};
    std::vector<uint32_t> data(blocks * layout.region_words());
    for (unsigned i = 0; i < data.size(); ++i) data[i] = payload(i);
    uint32_t *device_data, *device_out;
    const size_t bytes = data.size() * sizeof(uint32_t);
    BENCH_TIMING_CHECK(hipMalloc(&device_data, bytes));
    BENCH_TIMING_CHECK(hipMalloc(&device_out, blocks * sizeof(uint32_t)));
    BENCH_TIMING_CHECK(hipMemcpy(device_data, data.data(), bytes, hipMemcpyHostToDevice));
    const unsigned base = layout.base_lines * line_words;
    const unsigned stride = layout.stride_lines * line_words;
    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_pass_warm();
    l2_overlap_prime<<<blocks, threads>>>(device_data, device_out, layout.region_words(), base, stride, k);
    BENCH_TIMING_CHECK(hipGetLastError());
    BENCH_TIMING_CHECK(hipDeviceSynchronize());
    bench_lap_t lap = bench_time_op(&timer, [&]() {
        switch (k) {
#define LAUNCH(K) case K: l2_overlap_k##K<<<blocks, threads>>>(device_data, device_out, layout.region_words(), base, stride, layout.store(control)); break;
            EACH_K(LAUNCH)
        }
    });
    bench_timer_destroy(&timer);
    uint32_t sums[blocks];
    BENCH_TIMING_CHECK(hipMemcpy(sums, device_out, sizeof(sums), hipMemcpyDeviceToHost));
    BENCH_TIMING_CHECK(hipMemcpy(data.data(), device_data, bytes, hipMemcpyDeviceToHost));
    BENCH_TIMING_CHECK(hipFree(device_out));
    BENCH_TIMING_CHECK(hipFree(device_data));
    if (!verify(layout, control, data.data(), sums)) {
        fprintf(stderr, "l2_overlap checksum or store verification failed\n");
        return EXIT_FAILURE;
    }
    char name[32], params[512];
    snprintf(name, sizeof(name), "l2_overlap_k%ld", k);
    snprintf(params, sizeof(params),
             "\"k\":%ld,\"mode\":\"%s\",\"mapping\":\"%s\",\"rounds\":%u,"
             "\"base_offset_bytes\":%u,\"independent_stride_bytes\":%u,\"store_offset_bytes\":%u,"
             "\"region_bytes\":%u,\"num_blocks\":%u,\"threads_per_block\":%u,\"active_lanes_per_wave\":1,"
             "\"vector_add_warmup\":%s,\"primer_launches\":1,\"cache_policy\":\"wave_nt\"",
             k, mode, mapping, rounds, base * 4, stride * 4, layout.store(control) * 4,
             layout.region_words() * 4, blocks, threads, bench_vector_add_warmup() ? "true" : "false");
    bench_emit_iter(name, 0, &lap, params);
    bench_emit_summary(lap.gpu_ms);
}
