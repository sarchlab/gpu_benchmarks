/**
 * cu_vmem.cu — blocks of one warp issue groups of K global accesses in their
 * own 512 KiB region and wait for the loaded data after each group. The
 * control kernels replace the accesses by register operations. See README.md.
 */

#include "../../../common_cuda/micro.h"

static const uint32_t RING_BYTES = 512 * 1024;

enum Mode { READ, WRITE, CONTROL_READ, CONTROL_WRITE };

/* Byte offset of access j of round r within the region of a block. */
#define RING_OFFSET(r, j) (((r) * group_stride) % RING_BYTES + (j) * instruction_stride)

template <Mode MODE, int K>
__device__ __forceinline__ uint32_t vmem_body(uint32_t *data, uint32_t rounds,
                                              uint32_t group_stride, uint32_t instruction_stride,
                                              uint32_t zero)
{
    const uint32_t region = blockIdx.x * RING_BYTES;
    uint32_t sum = 0, shift = 0;
    for (uint32_t r = 0; r < rounds; ++r) {
        uint32_t v[K], got = 0;
#pragma unroll
        for (int j = 0; j < K; ++j) {
            const uint32_t at = region + RING_OFFSET(r, j) + shift;
            if (MODE == READ) v[j] = data[at / 4];
            else v[j] = at;
            if (MODE == WRITE) micro_store(data + at / 4, r + 1);
        }
#pragma unroll
        for (int j = 0; j < K; ++j) got += v[j];
        sum += got;
        shift = got & zero;
    }
    return sum;
}

template <Mode MODE>
__device__ __forceinline__ void vmem_kernel(uint32_t *data, uint32_t *out, uint32_t rounds,
                                            uint32_t k, uint32_t group_stride,
                                            uint32_t instruction_stride, uint32_t zero)
{
    uint32_t sum = 0;
    switch (k) {
    case 1: sum = vmem_body<MODE, 1>(data, rounds, group_stride, instruction_stride, zero); break;
    case 4: sum = vmem_body<MODE, 4>(data, rounds, group_stride, instruction_stride, zero); break;
    case 16: sum = vmem_body<MODE, 16>(data, rounds, group_stride, instruction_stride, zero); break;
    }
    out[blockIdx.x * WARP + threadIdx.x] = sum;
}

#define KERNEL(NAME, MODE)                                                                     \
    __global__ void NAME(uint32_t *data, uint32_t *out, uint32_t rounds, uint32_t k,           \
                         uint32_t group_stride, uint32_t instruction_stride, uint32_t zero)    \
    {                                                                                          \
        vmem_kernel<MODE>(data, out, rounds, k, group_stride, instruction_stride, zero);       \
    }
KERNEL(cu_vmem_read, READ)
KERNEL(cu_vmem_write, WRITE)
KERNEL(cu_vmem_control_read, CONTROL_READ)
KERNEL(cu_vmem_control_write, CONTROL_WRITE)

int main()
{
    const uint32_t blocks = micro_uint("workgroups", 1, 1, 1024);
    const uint32_t k = std::stoul(micro_choice("ops_per_group", "4", {"1", "4", "16"}));
    const uint32_t rounds = micro_uint("rounds", 64, 1, 1u << 16);
    const std::string op = micro_choice("operation", "read",
                                        {"read", "write", "control_read", "control_write"});
    const bool rotate = micro_choice("pattern", "rotate", {"rotate", "reuse"}) == "rotate";
    const uint32_t group_stride = rotate ? 8192 : 0, instruction_stride = rotate ? 128 : 0;

    /* every dword holds its own byte offset */
    std::vector<uint32_t> data((size_t)blocks * (RING_BYTES / 4)), sums((size_t)blocks * WARP, 0);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint32_t)(i * 4);
    uint32_t *d_data = micro_upload(data), *d_out = micro_upload(sums);

    void (*kernel)(uint32_t *, uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) =
        op == "read" ? cu_vmem_read : op == "write" ? cu_vmem_write
        : op == "control_read" ? cu_vmem_control_read : cu_vmem_control_write;
    char params[256];
    snprintf(params, sizeof(params),
             "\"workgroups\":%u,\"ops_per_group\":%u,\"rounds\":%u,\"operation\":\"%s\",\"pattern\":\"%s\"",
             blocks, k, rounds, op.c_str(), rotate ? "rotate" : "reuse");
    const double gpu_ms = bench_run_once(("cu_vmem_" + op).c_str(), params, [&]() {
        kernel<<<blocks, WARP>>>(d_data, d_out, rounds, k, group_stride, instruction_stride, 0);
    });

    for (uint32_t g = 0; g < blocks; ++g) {
        uint32_t sum = 0;
        for (uint32_t r = 0; r < rounds; ++r) {
            for (uint32_t j = 0; j < k; ++j) {
                const uint32_t at = g * RING_BYTES + RING_OFFSET(r, j);
                sum += at;
                if (op == "write") data[at / 4] = r + 1;
            }
        }
        for (uint32_t lane = 0; lane < WARP; ++lane) sums[g * WARP + lane] = sum;
    }
    micro_expect("sums", d_out, sums);
    micro_expect("data", d_data, data);
    bench_emit_summary(gpu_ms);
    return EXIT_SUCCESS;
}
