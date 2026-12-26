// parboil_cutcp.hip — faithful port of Parboil cutcp:
// the device kernel (cuda_cutoff_potential_lattice6overlap) follows the original
// CUTOFF-BINNING kernel, and the host driver reproduces the original bin
// construction, neighbor-list stencil, and per-z-slab region launch from
// gpu_compute_cutoff_potential_lattice6overlap. Region metadata is thread-local
// to remove shared write/read races; the host driver uses the timing harness
// and JSON output.
//
// Provenance (kernel algorithm + host binning):
//   parboil/benchmarks/cutcp/src/cuda/cutoff6overlap.cu
//
// Cutoff binning (the faithful part): atoms are geometrically hashed into a
// 4 A lattice of bins (BIN_DEPTH atoms/bin). The lattice potential is computed
// in 8^3-point regions; each thread block walks only the neighboring bins
// within the cutoff using a __constant__ NbrList offset stencil, staging atom
// bins through shared memory (AtomBinCache) for coalesced reuse. The kernel is
// launched once per x-y plane of regions (per z-slab); all launches within a
// pass are accumulated into one cuda_cutoff_potential_lattice6overlap record.
//
// No textures. __constant__ memory, __mul24, rsqrtf are portable across hipcc
// and nvcc -x cu.
//
// Environment variables (override argv):
//   BENCH_PARAM_num_atoms, BENCH_PARAM_lattice_dim,
//   BENCH_PARAM_grid_spacing, BENCH_PARAM_cutoff_radius
//
// Output (stdout): per timed pass, one {"type":"kernel",...} JSON line for
// cuda_cutoff_potential_lattice6overlap carrying the accumulated GPU event time
// of all z-slab launches, then a summary whose total_time_ms is the SUM of all
// recorded GPU event times.
// Output (stderr): human-readable results + verification PASS/FAIL

#define GPUBENCH_USES_CONSTANTS
#include "../../../common_hip/bench_timing.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include "cpu_reference.h"

#define HIP_CHECK(cmd) BENCH_TIMING_CHECK(cmd)

static int parseIntParam(int argc, char** argv, const char* name, int defaultVal) {
    for (int i = 1; i < argc - 1; ++i) {
        if (strcmp(argv[i], name) == 0) {
            int v = atoi(argv[i + 1]);
            if (v > 0) return v;
            break;
        }
    }
    return defaultVal;
}
static float parseFloatParam(int argc, char** argv, const char* name, float defaultVal) {
    for (int i = 1; i < argc - 1; ++i) {
        if (strcmp(argv[i], name) == 0) {
            float v = (float)atof(argv[i + 1]);
            if (v > 0) return v;
            break;
        }
    }
    return defaultVal;
}

// ---------------------------------------------------------------------------
// Constants — verbatim from cutoff6overlap.cu
// ---------------------------------------------------------------------------
#define NBRLIST_DIM  11
#define NBRLIST_MAXLEN (NBRLIST_DIM * NBRLIST_DIM * NBRLIST_DIM)
__constant__ int NbrListLen;
__constant__ int3 NbrList[NBRLIST_MAXLEN];

#undef NEIGHBOR_COUNT
#ifndef NEIGHBOR_COUNT
typedef float ener_t;
#else
typedef int ener_t;
#endif

// BIN_DEPTH is the fixed per-bin atom capacity. The original Parboil ran at
// BIN_DEPTH=8 and spilled the (Poisson) tail of over-full bins to a separate
// CPU pass. This port does not reproduce that CPU spill pass, so bins must be
// deep enough to hold the tail at the design density (~7 atoms/bin): a Poisson
// mean of ~7 reaches ~15 in the tail, so depth 8 would drop ~13% of atoms at
// the default config. Depth 16 holds the full design-density problem without
// dropping any atom; any config that still overflows is rejected before
// measurement (see the binning loop). BIN_SIZE = BIN_DEPTH*4 floats/bin and
// BIN_SHIFT = log2(BIN_SIZE) must track BIN_DEPTH (issue #63, C-02 / D-02(b)).
#define BIN_DEPTH        16  /* max number of atoms per bin */
#define BIN_SIZE         64  /* size of bin in floats (BIN_DEPTH * 4) */
#define BIN_SHIFT         6  /* # of bits to shift for mul/div by BIN_SIZE */
#define BIN_CACHE_MAXLEN 32  /* max number of atom bins to cache */

#define BIN_LENGTH      4.f  /* spatial length in Angstroms */
#define BIN_INVLEN  (1.f / BIN_LENGTH)

#define REGION_SIZE     512  /* number of floats in lattice region */

// ---------------------------------------------------------------------------
// Kernel — cutoff6overlap.cu with thread-local region metadata
// ---------------------------------------------------------------------------
__global__ static void cuda_cutoff_potential_lattice6overlap(
    int binDim_x,
    int binDim_y,
    float4 *binZeroAddr,    /* address of atom bins starting at origin */
    float h,                /* lattice spacing */
    float cutoff2,          /* square of cutoff distance */
    float inv_cutoff2,
    ener_t *regionZeroAddr, /* address of lattice regions starting at origin */
    int zRegionIndex
    )
{
  __shared__ float AtomBinCache[BIN_CACHE_MAXLEN * BIN_DEPTH * 4];
  // Every thread computes these values; they require no shared ownership.
  ener_t *myRegionAddr;
  int3 myBinIndex;

  const int xRegionIndex = blockIdx.x;
  const int yRegionIndex = blockIdx.y;

  /* thread id */
  const int tid = (threadIdx.z*blockDim.y + threadIdx.y)*blockDim.x
    + threadIdx.x;

  /* neighbor index */
  int nbrid;

  /* this is the start of the sub-region indexed by tid */
  myRegionAddr = regionZeroAddr + ((zRegionIndex*gridDim.y
        + yRegionIndex)*gridDim.x + xRegionIndex)*REGION_SIZE;

  /* spatial coordinate of this lattice point */
  float x = (8 * xRegionIndex + threadIdx.x) * h;
  float y = (8 * yRegionIndex + threadIdx.y) * h;
  float z = (8 * zRegionIndex + threadIdx.z) * h;

  int totalbins = 0;
  int numbins;

  /* bin number determined by center of region */
  myBinIndex.x = (int) floorf((8 * xRegionIndex + 4) * h * BIN_INVLEN);
  myBinIndex.y = (int) floorf((8 * yRegionIndex + 4) * h * BIN_INVLEN);
  myBinIndex.z = (int) floorf((8 * zRegionIndex + 4) * h * BIN_INVLEN);

  /* first neighbor in list for me to cache */
  nbrid = (tid >> 4);

  numbins = BIN_CACHE_MAXLEN;

#ifndef NEIGHBOR_COUNT
  ener_t energy0 = 0.f;
  ener_t energy1 = 0.f;
  ener_t energy2 = 0.f;
  ener_t energy3 = 0.f;
#else
  ener_t energy0 = 0, energy1 = 0, energy2 = 0, energy3 = 0;
#endif

  for (totalbins = 0;  totalbins < NbrListLen;  totalbins += numbins) {
    int bincnt;

    /* start of where to write in shared memory */
    int startoff = BIN_SIZE * (tid >> 4);

    /* each half-warp to cache up to 4 atom bins */
    for (bincnt = 0;  bincnt < 4 && nbrid < NbrListLen;  bincnt++, nbrid += 8) {
      int i = myBinIndex.x + NbrList[nbrid].x;
      int j = myBinIndex.y + NbrList[nbrid].y;
      int k = myBinIndex.z + NbrList[nbrid].z;

      /* determine global memory location of atom bin */
      float *p_global = ((float *) binZeroAddr)
        + (((__mul24(k, binDim_y) + j)*binDim_x + i) << BIN_SHIFT);

      /* coalesced read from global memory -
       * retain same ordering in shared memory for now */
      int binIndex = startoff + (bincnt << (3 + BIN_SHIFT));
      int tidmask = tid & 15;

      /* A half-warp (16 lanes) stages the whole bin: BIN_SIZE floats total, so
       * BIN_SIZE/16 floats per lane. The original hardcoded two copies (32
       * floats = BIN_DEPTH 8); this loop tracks BIN_SIZE so deeper bins
       * (BIN_DEPTH 16 -> 64 floats) are fully staged (issue #63, C-02). */
      for (int f = tidmask; f < BIN_SIZE; f += 16)
        AtomBinCache[binIndex + f] = p_global[f];
    }
    __syncthreads();

    /* no warp divergence */
    if (totalbins + BIN_CACHE_MAXLEN > NbrListLen) {
      numbins = NbrListLen - totalbins;
    }

    int stopbin = (numbins << BIN_SHIFT);
    for (bincnt = 0; bincnt < stopbin; bincnt+=BIN_SIZE) {
      int i;

      for (i = 0;  i < BIN_DEPTH;  i++) {
        int off = bincnt + (i<<2);

        float aq = AtomBinCache[off + 3];
        if (0.f == aq)
          break;  /* no more atoms in bin */

        float dx = AtomBinCache[off    ] - x;
        float dz = AtomBinCache[off + 2] - z;
        float dxdz2 = dx*dx + dz*dz;
        float dy = AtomBinCache[off + 1] - y;
        float r2 = dy*dy + dxdz2;

#ifndef NEIGHBOR_COUNT
        if (r2 < cutoff2)
	  {
          float s = (1.f - r2 * inv_cutoff2);
          energy0 += aq * rsqrtf(r2) * s * s;
        }
#else
	energy0 += (r2 < cutoff2);
#endif
        dy -= 2.0f*h;
        r2 = dy*dy + dxdz2;
#ifndef NEIGHBOR_COUNT
	if (r2 < cutoff2)
	  {
          float s = (1.f - r2 * inv_cutoff2);
          energy1 += aq * rsqrtf(r2) * s * s;
        }
#else
	energy1 += (r2 < cutoff2);
#endif
        dy -= 2.0f*h;
        r2 = dy*dy + dxdz2;
#ifndef NEIGHBOR_COUNT
        if (r2 < cutoff2)
	  {
          float s = (1.f - r2 * inv_cutoff2);
          energy2 += aq * rsqrtf(r2) * s * s;
        }
#else
	energy2 += (r2 < cutoff2);
#endif
        dy -= 2.0f*h;
        r2 = dy*dy + dxdz2;
#ifndef NEIGHBOR_COUNT
        if (r2 < cutoff2)
	  {
          float s = (1.f - r2 * inv_cutoff2);
          energy3 += aq * rsqrtf(r2) * s * s;
        }
#else
	energy3 += (r2 < cutoff2);
#endif
      } /* end loop over atoms in bin */
    } /* end loop over cached atom bins */
    __syncthreads();

  } /* end loop over neighbor list */

  /* store into global memory */
  myRegionAddr[(tid>>4)*64 + (tid&15)     ] = energy0;
  myRegionAddr[(tid>>4)*64 + (tid&15) + 16] = energy1;
  myRegionAddr[(tid>>4)*64 + (tid&15) + 32] = energy2;
  myRegionAddr[(tid>>4)*64 + (tid&15) + 48] = energy3;
}

// ---------------------------------------------------------------------------
// Host: atom generation
// ---------------------------------------------------------------------------
struct Atom { float x, y, z, q; };

static inline unsigned int lcg_rand(unsigned int* s) {
    *s = *s * 1664525u + 1013904223u;
    return *s;
}
static inline float rand_float(unsigned int* s, float lo, float hi) {
    return lo + (float)(lcg_rand(s) & 0xFFFF) / 65535.0f * (hi - lo);
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);

    // Defaults: ~40000 atoms on a 144^3 lattice at 0.5 A spacing (watbox.sl40
    // scale, ~1 atom / 10 A^3 => ~7 atoms/bin, near the design point; its
    // Poisson tail peaks near 15/bin, within BIN_DEPTH=16 so nothing overflows).
    // Spacing 0.5 keeps BIN_LENGTH/(8h)=1 so the first neighbor-list branch
    // applies. The scaling sweep is capped so peak occupancy stays <= BIN_DEPTH.
    int   num_atoms    = 40000;
    int   lattice_dim  = 144;     // nx = ny = nz (multiple of 8)
    float grid_spacing = 0.5f;    // h
    float cutoff       = 12.0f;

    num_atoms    = parseIntParam(argc, argv,   "--num_atoms",     num_atoms);
    lattice_dim  = parseIntParam(argc, argv,   "--lattice_dim",   lattice_dim);
    grid_spacing = parseFloatParam(argc, argv, "--grid_spacing",  grid_spacing);
    cutoff       = parseFloatParam(argc, argv, "--cutoff_radius", cutoff);

    const char* env_val;
    env_val = getenv("BENCH_PARAM_num_atoms");     if (env_val) num_atoms = atoi(env_val);
    env_val = getenv("BENCH_PARAM_lattice_dim");   if (env_val) lattice_dim = atoi(env_val);
    env_val = getenv("BENCH_PARAM_grid_spacing");  if (env_val) grid_spacing = (float)atof(env_val);
    env_val = getenv("BENCH_PARAM_cutoff_radius"); if (env_val) cutoff = (float)atof(env_val);

    const int   nx = lattice_dim, ny = lattice_dim, nz = lattice_dim;
    const float h  = grid_spacing;
    const float xlo = 0.f, ylo = 0.f, zlo = 0.f;
    const float cutoff2 = cutoff * cutoff;
    const float inv_cutoff2 = 1.f / cutoff2;

    int device_id = 0;
    HIP_CHECK(hipGetDevice(&device_id));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, device_id));
    fprintf(stderr, "Device: %s (id=%d)\n", prop.name, device_id);

    // ---- generate atoms in the lattice's spatial box [lo, lo + n*h) ----
    std::vector<Atom> atom(num_atoms);
    unsigned int seed = 42;
    for (int n = 0; n < num_atoms; ++n) {
        atom[n].x = xlo + rand_float(&seed, 0.f, nx * h);
        atom[n].y = ylo + rand_float(&seed, 0.f, ny * h);
        atom[n].z = zlo + rand_float(&seed, 0.f, nz * h);
        // nonzero charge (q==0 atoms are excluded; 0.f is the bin terminator)
        atom[n].q = rand_float(&seed, 0.1f, 1.0f);
    }

    // ---- pad lattice to multiple of 8, allocate region output (host) ----
    int xRegionDim = (int) ceilf(nx / 8.f);
    int yRegionDim = (int) ceilf(ny / 8.f);
    int zRegionDim = (int) ceilf(nz / 8.f);
    int lnx = 8 * xRegionDim, lny = 8 * yRegionDim, lnz = 8 * zRegionDim;
    long lnall = (long)lnx * lny * lnz;
    ener_t* regionZeroAddr = (ener_t*) malloc(lnall * sizeof(float));

    // ---- create bins (verbatim host logic) ----
    int c = (int) ceil(cutoff * BIN_INVLEN);
    int3 binDim;
    binDim.x = (int) ceil(lnx * h * BIN_INVLEN) + 2*c;
    binDim.y = (int) ceil(lny * h * BIN_INVLEN) + 2*c;
    binDim.z = (int) ceil(lnz * h * BIN_INVLEN) + 2*c;
    long nbins = (long)binDim.x * binDim.y * binDim.z;
    float4* binBaseAddr = (float4*) calloc(nbins * BIN_DEPTH, sizeof(float4));
    float4* binZeroAddr = binBaseAddr + ((c * binDim.y + c) * binDim.x + c) * BIN_DEPTH;
    int* bincntBaseAddr = (int*) calloc(nbins, sizeof(int));
    int* bincntZeroAddr = bincntBaseAddr + (c * binDim.y + c) * binDim.x + c;

    // ---- neighbor list (verbatim host logic) ----
    int3 nbrlist[NBRLIST_MAXLEN];
    int nbrlistlen = 0;
    if (ceilf(BIN_LENGTH / (8*h)) == floorf(BIN_LENGTH / (8*h))) {
        float s = sqrtf(3);
        float r2 = (cutoff + s*BIN_LENGTH) * (cutoff + s*BIN_LENGTH);
        int cnt = 0;
        if (2*c + 1 > NBRLIST_DIM) {
            fprintf(stderr, "must have cutoff <= %f\n", (NBRLIST_DIM-1)/2 * BIN_LENGTH);
            return EXIT_FAILURE;
        }
        for (int k = -c; k <= c; k++)
          for (int j = -c; j <= c; j++)
            for (int i = -c; i <= c; i++) {
              if ((i*i + j*j + k*k)*BIN_LENGTH*BIN_LENGTH >= r2) continue;
              nbrlist[cnt].x = i; nbrlist[cnt].y = j; nbrlist[cnt].z = k; cnt++;
            }
        nbrlistlen = cnt;
    } else if (8*h <= 2*BIN_LENGTH) {
        float s = 2.f*sqrtf(3);
        float r2 = (cutoff + s*BIN_LENGTH) * (cutoff + s*BIN_LENGTH);
        int cnt = 0;
        if (2*c + 3 > NBRLIST_DIM) {
            fprintf(stderr, "must have cutoff <= %f\n", (NBRLIST_DIM-3)/2 * BIN_LENGTH);
            return EXIT_FAILURE;
        }
        for (int k = -c; k <= c; k++)
          for (int j = -c; j <= c; j++)
            for (int i = -c; i <= c; i++) {
              if ((i*i + j*j + k*k)*BIN_LENGTH*BIN_LENGTH >= r2) continue;
              nbrlist[cnt].x = i; nbrlist[cnt].y = j; nbrlist[cnt].z = k; cnt++;
            }
        nbrlistlen = cnt;
    } else {
        fprintf(stderr, "must have h <= %f\n", 0.25 * BIN_LENGTH);
        return EXIT_FAILURE;
    }

    // ---- geometric hashing of atoms into bins (verbatim host logic) ----
    int num_excluded = 0, num_overflow = 0;
    for (int n = 0; n < num_atoms; n++) {
        float4 p;
        p.x = atom[n].x - xlo;
        p.y = atom[n].y - ylo;
        p.z = atom[n].z - zlo;
        p.w = atom[n].q;
        int i = (int) floorf(p.x * BIN_INVLEN);
        int j = (int) floorf(p.y * BIN_INVLEN);
        int k = (int) floorf(p.z * BIN_INVLEN);
        if (i >= -c && i < binDim.x - c &&
            j >= -c && j < binDim.y - c &&
            k >= -c && k < binDim.z - c && atom[n].q != 0) {
            int index = (k * binDim.y + j) * binDim.x + i;
            float4 *bin = binZeroAddr + index * BIN_DEPTH;
            int bindex = bincntZeroAddr[index];
            if (bindex < BIN_DEPTH) {
                bin[bindex] = p;
                bincntZeroAddr[index]++;
            } else {
                // Bin at capacity. The original spilled such atoms to a CPU
                // pass; this port has no spill pass, so an overflow means the
                // requested problem does not fit the fixed-capacity bins. We do
                // NOT drop it silently (that would make the GPU compute — and
                // the bins-only CPU reference verify — a smaller problem than
                // requested; issue #63, C-02). Overflow is counted and the run
                // is rejected before any measurement below.
                num_overflow++;
            }
        } else {
            // q==0 or geometrically outside the lattice: legitimately not part
            // of the problem in the original algorithm either (not a drop).
            num_excluded++;
        }
    }

    fprintf(stderr, "CUTCP/binned  |  atoms: %d  |  lattice: %d^3  |  h: %.2f  |  cutoff: %.1f\n"
            "  bins: %dx%dx%d (depth %d)  |  nbrlist: %d  |  overflow: %d  excluded(q=0/out): %d\n"
            "  regions: %dx%dx%d  |  z-slab launches/pass: %d\n\n",
            num_atoms, lattice_dim, h, cutoff,
            binDim.x, binDim.y, binDim.z, BIN_DEPTH, nbrlistlen, num_overflow, num_excluded,
            xRegionDim, yRegionDim, zRegionDim, zRegionDim);

    // Reject before measurement: an overflow means bins cannot hold every
    // requested atom, so the GPU would compute a silently-truncated problem
    // that the bins-only reference would still "verify" (issue #63, C-02 /
    // D-02(b)). Fail loudly instead of recording an invalid measurement.
    if (num_overflow > 0) {
        int accepted = num_atoms - num_overflow - num_excluded;
        fprintf(stderr,
                "ERROR: %d of %d atoms overflow their bins (BIN_DEPTH=%d; only "
                "%d accepted). num_atoms=%d is too large for lattice_dim=%d at "
                "this density. Reduce num_atoms or increase lattice_dim so the "
                "peak bin occupancy stays <= %d, then re-run.\n",
                num_overflow, num_atoms, BIN_DEPTH, accepted,
                num_atoms, lattice_dim, BIN_DEPTH);
        free(regionZeroAddr);
        free(binBaseAddr);
        free(bincntBaseAddr);
        return EXIT_FAILURE;
    }

    // ---- CUDA kernel launch geometry (verbatim) ----
    dim3 gridDim(xRegionDim, yRegionDim, 1);
    dim3 blockDim(8, 2, 8);

    // ---- device allocation + one-time uploads (untimed) ----
    ener_t* regionZeroCuda;
    float4* binBaseCuda;
    HIP_CHECK(hipMalloc((void**)&regionZeroCuda, lnall * sizeof(ener_t)));
    HIP_CHECK(hipMemset(regionZeroCuda, 0, lnall * sizeof(ener_t)));
    HIP_CHECK(hipMalloc((void**)&binBaseCuda, nbins * BIN_DEPTH * sizeof(float4)));
    HIP_CHECK(hipMemcpy(binBaseCuda, binBaseAddr, nbins * BIN_DEPTH * sizeof(float4),
                        hipMemcpyHostToDevice));
    float4* binZeroCuda = binBaseCuda + ((c * binDim.y + c) * binDim.x + c) * BIN_DEPTH;
    HIP_CHECK(bench_copy_to_symbol(HIP_SYMBOL(NbrListLen), &nbrlistlen, sizeof(int)));
    HIP_CHECK(bench_copy_to_symbol(HIP_SYMBOL(NbrList), nbrlist, nbrlistlen * sizeof(int3)));

    char params[256];
    snprintf(params, sizeof(params),
             "\"num_atoms\":%d,\"lattice_dim\":%d,\"grid_spacing\":%.2f,"
             "\"cutoff_radius\":%.1f,\"bin_depth\":%d,\"nbrlist_len\":%d,\"verification\":\"%s\"",
             num_atoms, lattice_dim, grid_spacing, cutoff, BIN_DEPTH, nbrlistlen, bench_verification_label("full_cpu_v1"));

    bench_timer_t timer;
    bench_timer_create(&timer);
    bench_lap_t acc;

    // One recorded pass = the full lattice potential: the kernel is launched
    // once per z-slab region plane and all launches are accumulated into one
    // record. Each launch fully overwrites its region entries via assignment
    // (immutable input bins), so passes are identical — no per-pass reset.
    auto run_pass = [&]() {
        bench_lap_reset(&acc);
        /* Cold-cache calibration: evict the LLC (and hold the clock high) after
         * the per-pass H2D re-init so the pass's first kernel launch runs cold.
         * No-op when BENCH_PARAM_vector_add_warmup is disabled. */
        bench_pass_warm();
        for (int zRegionIndex = 0; zRegionIndex < zRegionDim; zRegionIndex++) {
            bench_lap_add(&acc, bench_time_op(&timer, [&]() {
                cuda_cutoff_potential_lattice6overlap<<<gridDim, blockDim, 0>>>(
                    binDim.x, binDim.y, binZeroCuda, h, cutoff2, inv_cutoff2,
                    regionZeroCuda, zRegionIndex);
            }));
        }
        HIP_CHECK(hipGetLastError());
    };

    run_pass();
    double total_gpu_ms = 0.0;
    bench_emit_iter("cuda_cutoff_potential_lattice6overlap", 0, &acc, params);
    total_gpu_ms += acc.gpu_ms;
    fprintf(stderr, "cuda_cutoff_potential_lattice6overlap gpu = %.3f ms, host = %.3f ms\n",
            acc.gpu_ms, acc.host_ms);

    bench_timer_destroy(&timer);
    bench_emit_summary(total_gpu_ms);
    fprintf(stderr, "Total GPU time: %.3f ms (%d launches/pass)\n",
            total_gpu_ms, zRegionDim);

    // ---- copy regions back + transpose into lattice (verbatim, untimed) ----
    HIP_CHECK(hipMemcpy(regionZeroAddr, regionZeroCuda, lnall * sizeof(ener_t),
                        hipMemcpyDeviceToHost));
    std::vector<float> lattice((size_t)nx * ny * nz, 0.f);
    for (int k = 0; k < nz; k++) {
        int zRegionIndex = (k >> 3), zOffset = (k & 7);
        for (int j = 0; j < ny; j++) {
            int yRegionIndex = (j >> 3), yOffset = (j & 7);
            for (int i = 0; i < nx; i++) {
                int xRegionIndex = (i >> 3), xOffset = (i & 7);
                ener_t* thisRegion = regionZeroAddr
                    + ((zRegionIndex * yRegionDim + yRegionIndex) * xRegionDim
                        + xRegionIndex) * REGION_SIZE;
                int indexRegion = (zOffset * 8 + yOffset) * 8 + xOffset;
                int index = (k * ny + j) * nx + i;
                lattice[index] += thisRegion[indexRegion];
            }
        }
    }

    // ---- verification: complete actual measured lattice, untimed ----
    bool passed = true;
    if (bench_cpu_verify()) {
        size_t errors = 0;
        bool reference_failed = false;
        try {
            std::vector<float4> binned;
            binned.reserve(num_atoms);
            for (long b = 0; b < nbins * BIN_DEPTH; ++b)
                if (binBaseAddr[b].w != 0.f) binned.push_back(binBaseAddr[b]);
            const std::vector<float> expected =
                cutcp_reference::potential(binned, nx, h, cutoff);
            for (size_t v = 0; v < lattice.size(); ++v) {
                float ref = expected[v];
                float got = lattice[v];
                float tol = 1e-3f * (fabsf(ref) + 1e-4f);
                if (!std::isfinite(got) || !std::isfinite(ref) ||
                    fabsf(got - ref) > tol) {
                    if (errors < 10)
                        fprintf(stderr, "Mismatch (%zu,%zu,%zu): got %.5f expected %.5f\n",
                                v % nx, (v / nx) % ny, v / (size_t(nx) * ny), got, ref);
                    ++errors;
                }
            }
            if (errors)
                fprintf(stderr, "FAIL: %zu mismatches in %zu points\n", errors, lattice.size());
            else
                fprintf(stderr, "PASS (%zu points verified)\n", lattice.size());
        } catch (const std::exception& error) {
            fprintf(stderr, "FAIL: complete CPU reference unavailable: %s\n", error.what());
            reference_failed = true;
        }
        passed = errors == 0 && !reference_failed;
    }

    HIP_CHECK(hipFree(regionZeroCuda));
    HIP_CHECK(hipFree(binBaseCuda));
    free(regionZeroAddr);
    free(binBaseAddr);
    free(bincntBaseAddr);

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
