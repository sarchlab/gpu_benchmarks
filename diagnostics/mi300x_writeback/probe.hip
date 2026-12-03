#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <random>
#include <string>
#include <vector>

#define CHECK(x)                                                               \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != hipSuccess) {                                                     \
      std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e));              \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)
using tick = unsigned long long;
enum Mode { interference, before_trigger, after_trigger };
struct Case {
  int stride, count, b_offset, lag, dirty, reread;
  Mode mode;
};
struct Result {
  tick ev, a, endA, b, endB;
  unsigned value, observer, trigger;
};

__device__ __forceinline__ tick stamp() {
  tick t;
  asm volatile("s_memrealtime %0\n s_waitcnt lgkmcnt(0)" : "=s"(t)::"memory");
  return t;
}
__device__ __forceinline__ unsigned loadAndWait(const unsigned *p) {
  unsigned v;
  asm volatile("global_load_dword %0, %1, off sc0\n s_waitcnt vmcnt(0)"
               : "=v"(v)
               : "v"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ void waitLoads() {
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}
__device__ __forceinline__ void prime(const unsigned *p) {
  (void)loadAndWait(p);
}

__global__ void probe(unsigned *a, unsigned stride, unsigned n, unsigned boff,
                      int dirty, int reread, int lag, Mode calibration,
                      unsigned token, Result *out) {
  // One work-group, two wave64s; only lane zero of each wave touches global
  // data.
  const unsigned tid = threadIdx.x;
  unsigned *b = a + boff;
  unsigned *control = a + 32; // 128 B from A; B is always farther away
  unsigned *last =
      n && calibration != before_trigger ? a + n * stride : control;
  tick ev = 0, ta = 0, ea = 0, tb = 0, eb = 0;
  unsigned av = 0, bv = 0, trigger = 0;
  __shared__ tick epoch;
  if (tid == 0) {
    // Restore the same initial contents and clean A before every arm.
    asm volatile("global_store_dword %0, %1, off sc0" ::"v"(a), "v"(0u)
                 : "memory");
    waitLoads();
    asm volatile("buffer_wbl2 sc1\n s_waitcnt vmcnt(0)" ::: "memory");
    // Pressure before priming reduces carryover of the previous trigger.
    for (unsigned i = n + 1; i <= n + 32; i++)
      prime(a + i * stride);
    prime(control);
    prime(b);
    prime(a);
    if (dirty) {
      asm volatile("global_store_dword %0, %1, off sc0" ::"v"(a), "v"(token)
                   : "memory");
      waitLoads();
    }
    for (unsigned i = 1; i < n; i++)
      prime(a + i * stride);
    asm volatile("buffer_inv sc0\n s_waitcnt vmcnt(0)" ::: "memory");
  }
  __syncthreads();
  if (tid == 0)
    epoch = stamp() + 512;
  __syncthreads();
  if (tid == 0 || tid == 64) {
    const tick target = tid == 0 ? epoch : epoch + lag;
    while (stamp() < target) {
    }
    if (tid == 0) {
      const unsigned *probeAddr = reread ? a : control;
      ev = stamp();
      if (calibration) {
        trigger = loadAndWait(last);
        ta = stamp();
        av = loadAndWait(probeAddr);
      } else {
        // Keep both outstanding destinations private to this asm until the
        // wait. Early-clobber prevents the first load from overwriting the
        // probe address.
        asm volatile("global_load_dword %[trigger], %[last], off sc0\n"
                     "s_memrealtime %[ta]\n s_waitcnt lgkmcnt(0)\n"
                     "global_load_dword %[av], %[probe], off sc0\n"
                     "s_waitcnt vmcnt(0)"
                     : [trigger] "=&v"(trigger), [ta] "=s"(ta), [av] "=&v"(av)
                     : [last] "v"(last), [probe] "v"(probeAddr)
                     : "memory");
      }
      ea = stamp(); // completion bound for BOTH producer loads
    } else if (!calibration) {
      tb = stamp();
      bv = loadAndWait(b);
      eb = stamp();
    }
  }
  // Neither wave publishes results while the other wave is timing.
  __syncthreads();
  if (tid == 0) {
    out->ev = ev;
    out->a = ta;
    out->endA = ea;
    out->value = av;
    out->trigger = trigger;
  } else if (tid == 64) {
    out->b = tb;
    out->endB = eb;
    out->observer = bv;
  }
}

int main(int argc, char **argv) {
  int reps = 24;
  if (argc == 2) {
    auto end = argv[1] + std::strlen(argv[1]);
    auto parsed = std::from_chars(argv[1], end, reps);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
      reps = 0;
  }
  if (argc > 2 || reps < 1 || reps > 10000) {
    std::fprintf(stderr, "usage: %s [repetitions: 1..10000]\n", argv[0]);
    return 2;
  }
  hipDeviceProp_t prop{};
  CHECK(hipGetDeviceProperties(&prop, 0));
  if (prop.warpSize != 64 ||
      std::string(prop.gcnArchName).substr(0, 6) != "gfx942") {
    std::fprintf(stderr, "Expected gfx942 wave64, got %s\n", prop.gcnArchName);
    return 1;
  }
  std::fprintf(stderr,
               "GPU %s (%s), repetitions %d, ticks from s_memrealtime\n",
               prop.name, prop.gcnArchName, reps);
  constexpr size_t arenaWords = 16 * 1024 * 1024;
  unsigned *mem;
  Result *out;
  CHECK(hipMalloc(&mem, arenaWords * sizeof(unsigned)));
  CHECK(hipMalloc(&out, sizeof(Result)));
  CHECK(hipMemset(mem, 0, arenaWords * sizeof(unsigned)));
  CHECK(hipDeviceSynchronize());
  std::vector<Case> designs;
  {
    for (int s : {65536, 262144, 524288})
      for (int n = 0; n <= 32; n++)
        for (int boff : {256, 2048})
          for (int dirty : {0, 1})
            for (auto c : {before_trigger, after_trigger})
              designs.push_back({s, n, boff, 0, dirty, 1, c});
  }
  {
    for (int stride : {65536, 262144, 524288})
      for (int n = 0; n <= 32; n++)
        for (int boff : {256, 2048})
          for (int lag : {-64, 0, 8, 32, 128})
            for (int dirty : {0, 1})
              for (int reread : {0, 1})
                designs.push_back(
                    {stride, n, boff, lag, dirty, reread, interference});
  }
  std::mt19937 rng(709);
  std::puts(
      "rep,stride_bytes,competitors,b_offset_bytes,lag_ticks,dirty,reread,"
      "calibration,evict_issue,probe_issue,producer_done,b_issue,b_done");
  unsigned serial = 0;
  for (int r = 0; r < reps; r++) {
    std::shuffle(designs.begin(), designs.end(), rng);
    for (auto d : designs) {
      auto [s, n, b, lag, dirty, reread, c] = d;
      const unsigned token = ++serial;
      // A small common offset changes sets while keeping all offsets within the
      // allocation.
      unsigned *base = mem + (r % 8) * 1024;
      hipLaunchKernelGGL(probe, dim3(1), dim3(128), 0, 0, base, s / 4, n, b / 4,
                         dirty, reread, lag, c, token, out);
      CHECK(hipGetLastError());
      Result x{};
      CHECK(hipMemcpy(&x, out, sizeof(x), hipMemcpyDeviceToHost));
      if (x.value != (dirty && reread ? token : 0u) || x.observer ||
          x.trigger || x.a < x.ev || x.endA <= x.a ||
          (c == interference && x.endB <= x.b)) {
        std::fprintf(stderr, "Invalid sample at repetition %d\n", r);
        return 1;
      }
      std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%llu,%llu,%llu,%llu,%llu\n", r, s, n,
                  b, lag, dirty, reread, c, x.ev, x.a, x.endA, x.b, x.endB);
    }
    std::fflush(stdout);
  }
  CHECK(hipFree(out));
  CHECK(hipFree(mem));
}
