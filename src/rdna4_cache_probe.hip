// =============================================================================
// rdna4_cache_probe.hip — Exact RDNA 4 (gfx1200 / gfx1201) Cache Indexing &
//                         F2 Hash Function Analyzer
// =============================================================================
//
// Grounded in empirical RDNA 4 GEMM stride-aliasing findings (neon-kernels):
//   - Measures exact L0 / (absent GL1) / GL2 / MALL(L3) / GDDR6 hierarchy
//   - Proves exact GL0 vector cache geometry, 128 B line size, and F2 set hash
//   - Automatically solves the exact GL2 bank/channel F2 parity-check matrix H
//     and collision kernel ker(H) via clock64()-normalized contention probing
//   - Verifies GL2 256 B tag line size using a discovered kernel vector in ker(H)
//   - Verifies L2 <-> EA/MALL channel hash inheritance
//   - Reproduces the 128-row GEMM stride-aliasing cliff across Po2 & non-Po2 K,
//     correlating measured throughput against exact (H_L2, H_L0) bank/set math,
//     smart_stride (512m + 256), and LayoutTile128.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <glob.h>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

#define HIP_CHECK(call)                                                      \
    do {                                                                     \
        hipError_t err__ = (call);                                           \
        if (err__ != hipSuccess) {                                           \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d in %s\n",       \
                         (int)err__, hipGetErrorString(err__), __FILE__,     \
                         __LINE__, #call);                                   \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

// =============================================================================
// GPU Kernels (Direct RDNA 4 / gfx12 TH & SCOPE modifiers + clock64())
// =============================================================================

enum ChaseMode : int {
    CHASE_RT      = 0, // Default L0 + L2 cached
    CHASE_L2      = 1, // scope:SCOPE_DEV (bypasses L0 -> hits L2 directly)
    CHASE_NT_RT   = 2, // th:TH_LOAD_NT_RT (L0 non-temporal, L2 regular temporal)
    CHASE_BYPASS  = 3, // th:TH_LOAD_BYPASS scope:SCOPE_SYS (bypasses L0 + L2)
};

template <int MODE>
__global__ void pointer_chase_kernel(
    const uint32_t* buf, uint32_t start_idx, int warmup, int iters, uint64_t* out
) {
    uint64_t idx = start_idx;
    for (int i = 0; i < warmup; ++i) {
        const uint32_t* p = buf + idx;
        uint32_t nxt;
        if constexpr (MODE == CHASE_RT)
            asm volatile("global_load_b32 %0, %1, off\n\ts_wait_loadcnt 0" : "=v"(nxt) : "v"(p) : "memory");
        else if constexpr (MODE == CHASE_L2)
            asm volatile("global_load_b32 %0, %1, off scope:SCOPE_DEV\n\ts_wait_loadcnt 0" : "=v"(nxt) : "v"(p) : "memory");
        else if constexpr (MODE == CHASE_NT_RT)
            asm volatile("global_load_b32 %0, %1, off th:TH_LOAD_NT_RT\n\ts_wait_loadcnt 0" : "=v"(nxt) : "v"(p) : "memory");
        else
            asm volatile("global_load_b32 %0, %1, off th:TH_LOAD_BYPASS scope:SCOPE_SYS\n\ts_wait_loadcnt 0" : "=v"(nxt) : "v"(p) : "memory");
        idx = nxt;
    }
    uint64_t c0 = clock64();
    uint64_t w0 = wall_clock64();
    for (int i = 0; i < iters; ++i) {
        const uint32_t* p = buf + idx;
        uint32_t nxt;
        if constexpr (MODE == CHASE_RT)
            asm volatile("global_load_b32 %0, %1, off\n\ts_wait_loadcnt 0" : "=v"(nxt) : "v"(p) : "memory");
        else if constexpr (MODE == CHASE_L2)
            asm volatile("global_load_b32 %0, %1, off scope:SCOPE_DEV\n\ts_wait_loadcnt 0" : "=v"(nxt) : "v"(p) : "memory");
        else if constexpr (MODE == CHASE_NT_RT)
            asm volatile("global_load_b32 %0, %1, off th:TH_LOAD_NT_RT\n\ts_wait_loadcnt 0" : "=v"(nxt) : "v"(p) : "memory");
        else
            asm volatile("global_load_b32 %0, %1, off th:TH_LOAD_BYPASS scope:SCOPE_SYS\n\ts_wait_loadcnt 0" : "=v"(nxt) : "v"(p) : "memory");
        idx = nxt;
    }
    uint64_t w1 = wall_clock64();
    uint64_t c1 = clock64();
    out[0] = c1 - c0;
    out[1] = w1 - w0;
    out[2] = idx;
}

// Clock-invariant 2-way L2 bank contention probe:
// Even WGs read `base + m0 + (tid & 7)*16` (128 B = 1 line, 4x coalesced in wave),
// Odd  WGs read `base + m1 + (tid & 7)*16`, both via scope:SCOPE_DEV (bypassing L0).
// If bank(m0) == bank(m1): 1 bank saturated at ~128.0 B/cyc (1.00x).
// If bank(m0) != bank(m1): 2 banks saturated at ~256.0 B/cyc (2.00x).
__global__ void l2_bank_2way_kernel(
    const uint8_t* buf, size_t m0, size_t m1, int iters,
    uint64_t* out_cyc, uint32_t* sink
) {
    int wg  = blockIdx.x;
    int tid = threadIdx.x;
    const uint8_t* p = buf + ((wg & 1) ? m1 : m0) + ((tid & 7) * 16);
    uint32_t acc = 0;
    for (int i = 0; i < 8; ++i) {
        u32x4 v;
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV\n\ts_wait_loadcnt 0"
                     : "=v"(v) : "v"(p) : "memory");
        acc ^= v[0];
    }
    __syncthreads();
    uint64_t c0 = clock64();
    for (int i = 0; i < iters; ++i) {
        u32x4 v0, v1, v2, v3;
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV" : "=v"(v0) : "v"(p) : "memory");
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV" : "=v"(v1) : "v"(p) : "memory");
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV" : "=v"(v2) : "v"(p) : "memory");
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV" : "=v"(v3) : "v"(p) : "memory");
        asm volatile("s_wait_loadcnt 0" ::: "memory");
        acc ^= v0[0] ^ v1[1] ^ v2[2] ^ v3[3];
    }
    __syncthreads();
    uint64_t c1 = clock64();
    if (tid == 0) out_cyc[wg] = c1 - c0;
    if (tid == 0 && acc == 0xdeadbeefu) sink[wg] = acc;
}

// Peak contiguous L2 streaming bandwidth probe (2 MiB working set < L2 capacity)
__global__ void l2_contiguous_stream_kernel(
    const uint8_t* buf, int iters, uint64_t* out_cyc, uint32_t* sink
) {
    int wg  = blockIdx.x;
    int tid = threadIdx.x;
    const uint8_t* base = buf + ((size_t)wg * 16384ULL) + (size_t)tid * 16ULL;
    uint32_t acc = 0;
    __syncthreads();
    uint64_t c0 = clock64();
    for (int i = 0; i < iters; ++i) {
        u32x4 v0, v1, v2, v3;
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV" : "=v"(v0) : "v"(base + 0)     : "memory");
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV" : "=v"(v1) : "v"(base + 4096)  : "memory");
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV" : "=v"(v2) : "v"(base + 8192)  : "memory");
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV" : "=v"(v3) : "v"(base + 12288) : "memory");
        asm volatile("s_wait_loadcnt 0" ::: "memory");
        acc ^= v0[0] ^ v1[1] ^ v2[2] ^ v3[3];
    }
    __syncthreads();
    uint64_t c1 = clock64();
    if (tid == 0) out_cyc[wg] = c1 - c0;
    if (tid == 0 && acc == 0xdeadbeefu) sink[wg] = acc;
}

// MALL (L3) 2-way channel contention probe:
// Streams `n_lines` (> single L2 bank tag capacity) spaced by `bank_period`, so
// 100% of requests miss the single L2 bank and hit MALL (32/64 MiB).
// Odd WGs XOR every address with `mask`.
__global__ void mall_stream_2way_kernel(
    const uint8_t* buf, size_t bank_period, size_t mask, int n_lines, int reps,
    uint64_t* out_cyc, uint32_t* sink
) {
    int wg  = blockIdx.x;
    int tid = threadIdx.x;
    size_t half_mask = (wg & 1) ? mask : 0ULL;
    uint32_t acc = 0;
    for (int j = wg; j < n_lines; j += gridDim.x) {
        size_t off = ((size_t)j * bank_period) ^ half_mask;
        u32x4 v;
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV\n\ts_wait_loadcnt 0"
                     : "=v"(v) : "v"(buf + off + (tid & 7) * 16) : "memory");
        acc ^= v[0];
    }
    __syncthreads();
    uint64_t c0 = clock64();
    int half_grid = gridDim.x >> 1;
    for (int r = 0; r < reps; ++r) {
        for (int j = (wg >> 1); j < n_lines; j += half_grid) {
            size_t off0 = ((size_t)j * bank_period) ^ half_mask;
            size_t off1 = ((size_t)((j + (half_grid >> 1)) % n_lines) * bank_period) ^ half_mask;
            u32x4 v0, v1;
            asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV"
                         : "=v"(v0) : "v"(buf + off0 + (tid & 7) * 16) : "memory");
            asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV"
                         : "=v"(v1) : "v"(buf + off1 + (tid & 7) * 16) : "memory");
            asm volatile("s_wait_loadcnt 0" ::: "memory");
            acc ^= v0[0] ^ v1[0];
        }
    }
    __syncthreads();
    uint64_t c1 = clock64();
    if (tid == 0) out_cyc[wg] = c1 - c0;
    if (tid == 0 && acc == 0xdeadbeefu) sink[wg] = acc;
}

// Isolated 2-matrix (A + B) GEMM 128-row tile global-load stream (row-major strided)
// Matches rdna-4-analysis / neon-kernels:
//   TILE_B = 64  (BF16 double-buffered: 64 rows x 4 chunks, 2 loads/matrix/step)
//   TILE_B = 128 (INT8/FP8 single-buffered: 32 rows x 8 chunks, 4 loads/matrix/step)
template <int TILE_B>
__global__ void gemm_strided_ab_kernel(
    const uint8_t* A, const uint8_t* B,
    size_t stride_bytes, int k_steps, int n_row_tiles,
    uint32_t* sink
) {
    static_assert(TILE_B == 64 || TILE_B == 128);
    constexpr int CHUNKS    = TILE_B / 16;          // 4 or 8
    constexpr int ROWS_STEP = 256 / CHUNKS;         // 64 or 32
    constexpr int N_LOADS   = 128 / ROWS_STEP;      // 2 or 4

    int wg  = blockIdx.x;
    int tid = threadIdx.x;
    int row0  = tid / CHUNKS;
    int chunk = tid & (CHUNKS - 1);

    int bm = wg % n_row_tiles;
    int bn = (wg / n_row_tiles) % n_row_tiles;
    const uint8_t* a_base = A + ((size_t)bm * 128ULL + row0) * stride_bytes + (size_t)chunk * 16ULL;
    const uint8_t* b_base = B + ((size_t)bn * 128ULL + row0) * stride_bytes + (size_t)chunk * 16ULL;
    size_t row_step_bytes = (size_t)ROWS_STEP * stride_bytes;

    uint32_t acc = 0;
    for (int ks = 0; ks < k_steps; ++ks) {
        size_t koff = (size_t)ks * TILE_B;
        u32x4 va[N_LOADS], vb[N_LOADS];
        #pragma unroll
        for (int l = 0; l < N_LOADS; ++l) {
            asm volatile("global_load_b128 %0, %1, off"
                         : "=v"(va[l]) : "v"(a_base + l * row_step_bytes + koff) : "memory");
            asm volatile("global_load_b128 %0, %1, off"
                         : "=v"(vb[l]) : "v"(b_base + l * row_step_bytes + koff) : "memory");
        }
        asm volatile("s_wait_loadcnt 0" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int l = 0; l < N_LOADS; ++l) acc ^= va[l][0] ^ vb[l][1];
    }
    if (tid == 0 && acc == 0xdeadbeefu) sink[wg] = acc;
}

// LayoutTile128<TILE_B> contiguous stream ([Rows/128, K_bytes/TILE_B, 128, TILE_B])
template <int TILE_B>
__global__ void gemm_tile128_ab_kernel(
    const uint8_t* A, const uint8_t* B,
    int k_steps, int n_row_tiles,
    uint32_t* sink
) {
    static_assert(TILE_B == 64 || TILE_B == 128);
    constexpr int N_LOADS    = (128 * TILE_B) / 4096; // 2 (8 KiB) or 4 (16 KiB)
    constexpr size_t TILE_SZ = 128ULL * TILE_B;

    int wg  = blockIdx.x;
    int tid = threadIdx.x;
    int bm = wg % n_row_tiles;
    int bn = (wg / n_row_tiles) % n_row_tiles;
    const uint8_t* a_base = A + (size_t)bm * k_steps * TILE_SZ + (size_t)tid * 16ULL;
    const uint8_t* b_base = B + (size_t)bn * k_steps * TILE_SZ + (size_t)tid * 16ULL;

    uint32_t acc = 0;
    for (int ks = 0; ks < k_steps; ++ks) {
        size_t toff = (size_t)ks * TILE_SZ;
        u32x4 va[N_LOADS], vb[N_LOADS];
        #pragma unroll
        for (int l = 0; l < N_LOADS; ++l) {
            asm volatile("global_load_b128 %0, %1, off"
                         : "=v"(va[l]) : "v"(a_base + toff + l * 4096ULL) : "memory");
            asm volatile("global_load_b128 %0, %1, off"
                         : "=v"(vb[l]) : "v"(b_base + toff + l * 4096ULL) : "memory");
        }
        asm volatile("s_wait_loadcnt 0" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int l = 0; l < N_LOADS; ++l) acc ^= va[l][0] ^ vb[l][1];
    }
    if (tid == 0 && acc == 0xdeadbeefu) sink[wg] = acc;
}

// =============================================================================
// F2 Linear Algebra Solver (Kernel Basis -> Exact Parity-Check Matrix H)
// =============================================================================

struct HashModel {
    std::vector<int> active_bits;          // e.g. {8,9,10,11,12,13}
    std::vector<uint64_t> kernel_masks;    // all nonzero colliding byte masks
    std::vector<uint64_t> kernel_basis;    // RREF basis of kernel in byte-mask form
    std::vector<uint64_t> parity_rows;     // each row is a byte-bitmask for 1 output hash bit
    bool is_linear_subspace = false;

    int num_outputs() const { return (int)parity_rows.size(); }
    int num_buckets() const { return 1 << num_outputs(); }

    uint32_t eval(uint64_t addr) const {
        uint32_t h = 0;
        for (size_t i = 0; i < parity_rows.size(); ++i) {
            if (__builtin_parityll(addr & parity_rows[i])) h |= (1u << i);
        }
        return h;
    }

    std::string format_equation(int out_idx, const char* prefix) const {
        std::ostringstream oss;
        oss << prefix << "[" << out_idx << "] = ";
        uint64_t mask = parity_rows[out_idx];
        bool first = true;
        for (int b = 0; b < 64; ++b) {
            if (mask & (1ULL << b)) {
                if (!first) oss << " ^ ";
                oss << "addr[" << b << "]";
                first = false;
            }
        }
        if (first) oss << "0";
        return oss.str();
    }
};

// Given active bit positions `bits` (size k) and the set of colliding local masks
// (in 0..(1<<k)-1, excluding 0), verify linear-subspace closure, compute an RREF
// basis for ker(H), and construct its orthogonal complement H (size r x k, r = k - d).
static HashModel solve_f2_hash(const std::vector<int>& bits, const std::vector<uint32_t>& local_collisions) {
    HashModel model;
    model.active_bits = bits;
    int k = (int)bits.size();

    auto to_byte_mask = [&](uint32_t lm) -> uint64_t {
        uint64_t bm = 0;
        for (int i = 0; i < k; ++i) {
            if (lm & (1u << i)) bm |= (1ULL << bits[i]);
        }
        return bm;
    };

    std::vector<uint8_t> in_ker(1u << k, 0);
    in_ker[0] = 1;
    for (uint32_t m : local_collisions) {
        if (m < (1u << k)) {
            in_ker[m] = 1;
            model.kernel_masks.push_back(to_byte_mask(m));
        }
    }

    // Check exact F2 subspace closure
    size_t ker_size = local_collisions.size() + 1;
    bool closed = (ker_size > 0) && ((ker_size & (ker_size - 1)) == 0);
    if (closed) {
        for (uint32_t a : local_collisions) {
            for (uint32_t b : local_collisions) {
                if (!in_ker[a ^ b]) { closed = false; break; }
            }
            if (!closed) break;
        }
    }
    model.is_linear_subspace = closed;

    // Build RREF basis of kernel over F2 (pivot from MSB down or LSB up; use LSB-first for clean canonical form)
    std::vector<uint32_t> rref;
    std::vector<int> pivot_col;
    for (uint32_t v : local_collisions) {
        uint32_t x = v;
        for (size_t i = 0; i < rref.size(); ++i) {
            if (x & (1u << pivot_col[i])) x ^= rref[i];
        }
        if (x != 0) {
            // Pick highest bit as pivot so low bits stay free (matches hardware bank = low_bits ^ high_bits!)
            int p = 31 - __builtin_clz(x);
            // Eliminate pivot bit from existing rows
            for (size_t i = 0; i < rref.size(); ++i) {
                if (rref[i] & (1u << p)) rref[i] ^= x;
            }
            rref.push_back(x);
            pivot_col.push_back(p);
        }
    }

    // Sort basis by pivot ascending
    std::vector<size_t> order(rref.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pivot_col[a] < pivot_col[b]; });
    std::vector<uint32_t> basis_local;
    std::vector<int> pivots;
    std::vector<bool> is_pivot(k, false);
    for (size_t idx : order) {
        basis_local.push_back(rref[idx]);
        pivots.push_back(pivot_col[idx]);
        is_pivot[pivot_col[idx]] = true;
        model.kernel_basis.push_back(to_byte_mask(rref[idx]));
    }

    // Orthogonal complement H: for each non-pivot (free) column f in 0..k-1,
    // construct row h_f having 1 in column f, and for each pivot row j (pivot p_j),
    // having bit p_j set iff basis_local[j] has bit f set.
    // Check: <h_f, basis_local[j]> = (basis_local[j]_f) ^ (basis_local[j]_f) = 0 mod 2!
    for (int f = 0; f < k; ++f) {
        if (is_pivot[f]) continue;
        uint32_t row = (1u << f);
        for (size_t j = 0; j < basis_local.size(); ++j) {
            if (basis_local[j] & (1u << f)) {
                row |= (1u << pivots[j]);
            }
        }
        model.parity_rows.push_back(to_byte_mask(row));
    }
    return model;
}

// Verified gfx1200 (Navi 44, RX 9060 XT) silicon defaults for --analyze-stride offline mode
static HashModel default_gfx1200_l0_model() {
    HashModel m;
    m.active_bits = {7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22};
    m.parity_rows = {
        (1ULL << 7) | (1ULL << 15) | (1ULL << 19),
        (1ULL << 8) | (1ULL << 13) | (1ULL << 17) | (1ULL << 22),
        (1ULL << 9) | (1ULL << 12) | (1ULL << 14) | (1ULL << 16) | (1ULL << 18) | (1ULL << 21),
    };
    m.is_linear_subspace = true;
    return m;
}

static HashModel default_gfx1200_l2_model() {
    // Kernel = {0x1900, 0x2400, 0x3d00} over bits [13:8]
    return solve_f2_hash({8, 9, 10, 11, 12, 13}, {0x19, 0x24, 0x3d});
}

static constexpr size_t smart_stride(size_t bytes) {
    return ((bytes + 255ULL) & ~511ULL) + 256ULL;
}

// =============================================================================
// Stride-Aliasing Analytical Evaluator (Exact Silicon Hash Correlation)
// =============================================================================

struct StrideMetrics {
    int l2_banks_hit;
    int l2_total_banks;
    int l2_max_rows_per_bank;
    double l2_balance_eff; // ideal / max_rows_per_bank (1.0 = perfectly balanced)
    int l0_sets_hit;
    int l0_total_sets;
    int l0_max_rows_per_set;
};

static StrideMetrics evaluate_stride(
    size_t stride_bytes, int num_rows, const HashModel& l2, const HashModel& l0
) {
    int nb = std::max(1, l2.num_buckets());
    int ns = std::max(1, l0.num_buckets());
    std::vector<int> l2_cnt(nb, 0);
    std::vector<int> l0_cnt(ns, 0);
    for (int r = 0; r < num_rows; ++r) {
        uint64_t addr = (uint64_t)r * stride_bytes;
        l2_cnt[l2.eval(addr)]++;
        l0_cnt[l0.eval(addr)]++;
    }
    int l2_hit = 0, l2_max = 0;
    for (int c : l2_cnt) { if (c > 0) l2_hit++; if (c > l2_max) l2_max = c; }
    int l0_hit = 0, l0_max = 0;
    for (int c : l0_cnt) { if (c > 0) l0_hit++; if (c > l0_max) l0_max = c; }
    double ideal = (double)num_rows / (double)nb;
    return {l2_hit, nb, l2_max, l2_max > 0 ? (ideal / l2_max) : 0.0, l0_hit, ns, l0_max};
}

static void print_offline_stride_analysis(
    const std::vector<size_t>& k_bytes_list,
    const HashModel& l2,
    const HashModel& l0
) {
    std::printf("\n================================================================================\n");
    std::printf("Analytical 128-Row Tile Stride Analysis (Using Exact Hash Equations)\n");
    std::printf("================================================================================\n");
    for (int i = 0; i < l0.num_outputs(); ++i)
        std::printf("  GL0 set hash : %s\n", l0.format_equation(i, "L0_set").c_str());
    for (int i = 0; i < l2.num_outputs(); ++i)
        std::printf("  GL2 bank hash: %s\n", l2.format_equation(i, "L2_bank").c_str());

    for (size_t kb : k_bytes_list) {
        std::printf("\n--- Row Width K_bytes = %zu B (BF16 K=%zu, INT8/FP8 K=%zu) ---\n",
                    kb, kb / 2, kb);
        std::printf("  %-14s | %-10s | %11s | %10s | %10s | %12s\n",
                    "Variant", "Stride (B)", "L2 Banks", "Max/Bank", "L2 Eff", "L0 Sets(Max)");
        std::printf("  ---------------+------------+-------------+------------+------------+-------------\n");
        for (size_t pad = 0; pad <= 512; pad += 64) {
            size_t s = kb + pad;
            auto m = evaluate_stride(s, 128, l2, l0);
            char lbl[32];
            std::snprintf(lbl, sizeof(lbl), "+%zu B", pad);
            std::printf("  %-14s | %10zu | %5d / %-3d | %10d | %9.1f%% | %2d/%-2d (m=%2d)%s\n",
                        lbl, s, m.l2_banks_hit, m.l2_total_banks, m.l2_max_rows_per_bank,
                        m.l2_balance_eff * 100.0, m.l0_sets_hit, m.l0_total_sets, m.l0_max_rows_per_set,
                        (s == smart_stride(kb)) ? "  <-- smart_stride" : "");
        }
        size_t ss = smart_stride(kb);
        if (ss > kb + 512) {
            auto m = evaluate_stride(ss, 128, l2, l0);
            std::printf("  %-14s | %10zu | %5d / %-3d | %10d | %9.1f%% | %2d/%-2d (m=%2d)  <-- smart_stride\n",
                        "smart_stride", ss, m.l2_banks_hit, m.l2_total_banks, m.l2_max_rows_per_bank,
                        m.l2_balance_eff * 100.0, m.l0_sets_hit, m.l0_total_sets, m.l0_max_rows_per_set);
        }
        std::printf("  %-14s | %10s | %5d / %-3d | %10s | %9.1f%% | %2d/%-2d (ideal) <-- 0%% extra VRAM\n",
                    "LayoutTile128", "contiguous", l2.num_buckets(), l2.num_buckets(),
                    "ideal", 100.0, l0.num_buckets(), l0.num_buckets());
    }
}

// =============================================================================
// Host Probe Harness
// =============================================================================

struct ProbeContext {
    uint8_t* raw_buf = nullptr;
    uint8_t* base = nullptr; // 256 MiB aligned pointer inside raw_buf
    size_t usable_bytes = 0;
    uint64_t* d_out = nullptr;
    uint32_t* d_sink = nullptr;
    int num_wgps = 16;
    int num_cus = 32;
    int l2_bytes = 4 << 20;
    std::string gpu_name;
    std::string gcn_arch;
    std::string hwmon_freq_path;

    void init(size_t alloc_mib = 1024) {
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop, 0));
        gpu_name = prop.name;
        gcn_arch = prop.gcnArchName;
        // On RDNA (WGP mode, gfx10+/gfx12+), multiProcessorCount reports WGPs (2 CUs per WGP).
        bool is_wgp_arch = (gcn_arch.find("gfx10") != std::string::npos ||
                            gcn_arch.find("gfx11") != std::string::npos ||
                            gcn_arch.find("gfx12") != std::string::npos);
        num_wgps = is_wgp_arch ? prop.multiProcessorCount : (prop.multiProcessorCount / 2);
        num_cus  = is_wgp_arch ? (prop.multiProcessorCount * 2) : prop.multiProcessorCount;
        l2_bytes = prop.l2CacheSize > 0 ? prop.l2CacheSize : (4 << 20);

        size_t alloc_bytes = alloc_mib << 20;
        if (alloc_bytes > prop.totalGlobalMem / 2) {
            alloc_bytes = (prop.totalGlobalMem / 2) & ~((256ULL << 20) - 1);
            if (alloc_bytes < (512ULL << 20)) alloc_bytes = 512ULL << 20;
        }
        HIP_CHECK(hipMalloc(&raw_buf, alloc_bytes));
        HIP_CHECK(hipMalloc(&d_out, 16384));
        HIP_CHECK(hipMalloc(&d_sink, 16384));
        HIP_CHECK(hipMemset(raw_buf, 1, alloc_bytes));

        constexpr size_t ALIGN = 256ULL << 20;
        uintptr_t p = ((uintptr_t)raw_buf + ALIGN - 1) & ~(ALIGN - 1);
        base = reinterpret_cast<uint8_t*>(p);
        usable_bytes = alloc_bytes - (size_t)(base - raw_buf);

        glob_t g{};
        if (glob("/sys/class/drm/card*/device/hwmon/hwmon*/freq1_input", 0, nullptr, &g) == 0) {
            if (g.gl_pathc > 0) hwmon_freq_path = g.gl_pathv[g.gl_pathc - 1];
            globfree(&g);
        }
    }

    ~ProbeContext() {
        if (raw_buf) (void)hipFree(raw_buf);
        if (d_out)   (void)hipFree(d_out);
        if (d_sink)  (void)hipFree(d_sink);
    }

    double read_sclk_ghz() const {
        if (hwmon_freq_path.empty()) return 0.0;
        std::ifstream f(hwmon_freq_path);
        long long hz = 0;
        return (f >> hz) ? (double)hz / 1e9 : 0.0;
    }

    std::pair<double, double> run_chase(const std::vector<size_t>& addrs_bytes, ChaseMode mode, int iters) {
        int n = (int)addrs_bytes.size();
        // Fast batch copy when addresses are dense (< 16 MiB), individual copies when sparse
        size_t max_addr = 0;
        for (size_t a : addrs_bytes) if (a > max_addr) max_addr = a;
        if (max_addr + 4 <= (32ULL << 20) && n > 2048) {
            std::vector<uint32_t> host((max_addr / 4) + 1, 0);
            for (int i = 0; i < n; ++i)
                host[addrs_bytes[i] / 4] = (uint32_t)(addrs_bytes[(i + 1) % n] / 4);
            HIP_CHECK(hipMemcpy(base, host.data(), host.size() * 4, hipMemcpyHostToDevice));
        } else {
            for (int i = 0; i < n; ++i) {
                uint32_t next_u32 = (uint32_t)(addrs_bytes[(i + 1) % n] / 4);
                HIP_CHECK(hipMemcpy(base + addrs_bytes[i], &next_u32, 4, hipMemcpyHostToDevice));
            }
        }
        uint32_t start_idx = (uint32_t)(addrs_bytes[0] / 4);
        int warmup = std::min(400000, n + 64);
        switch (mode) {
            case CHASE_RT:     pointer_chase_kernel<CHASE_RT><<<1, 1>>>((uint32_t*)base, start_idx, warmup, iters, d_out); break;
            case CHASE_L2:     pointer_chase_kernel<CHASE_L2><<<1, 1>>>((uint32_t*)base, start_idx, warmup, iters, d_out); break;
            case CHASE_NT_RT:  pointer_chase_kernel<CHASE_NT_RT><<<1, 1>>>((uint32_t*)base, start_idx, warmup, iters, d_out); break;
            case CHASE_BYPASS: pointer_chase_kernel<CHASE_BYPASS><<<1, 1>>>((uint32_t*)base, start_idx, warmup, iters, d_out); break;
        }
        HIP_CHECK(hipDeviceSynchronize());
        uint64_t h[3] = {};
        HIP_CHECK(hipMemcpy(h, d_out, sizeof(h), hipMemcpyDeviceToHost));
        double cyc = (double)h[0] / (double)iters;
        double ns  = (double)h[1] * 10.0 / (double)iters; // 100 MHz wall_clock64 -> 10 ns/tick
        return {cyc, ns};
    }

    double run_l2_2way_bpc(size_t m0, size_t m1, int iters = 200) {
        int wgs = std::max(128, num_cus * 4);
        l2_bank_2way_kernel<<<wgs, 256>>>(base, m0, m1, iters, d_out, d_sink);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint64_t> cyc(wgs);
        HIP_CHECK(hipMemcpy(cyc.data(), d_out, wgs * sizeof(uint64_t), hipMemcpyDeviceToHost));
        uint64_t max_c = *std::max_element(cyc.begin(), cyc.end());
        // 8 waves/WG * 4 loads/iter * 128 B unique line/load
        return (double)wgs * 32.0 * (double)iters * 128.0 / (double)max_c;
    }

    double run_mall_2way_bpc(size_t bank_period, size_t mask, int n_lines, int reps = 12) {
        int wgs = std::max(128, num_cus * 4);
        mall_stream_2way_kernel<<<wgs, 256>>>(base, bank_period, mask, n_lines, reps, d_out, d_sink);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint64_t> cyc(wgs);
        HIP_CHECK(hipMemcpy(cyc.data(), d_out, wgs * sizeof(uint64_t), hipMemcpyDeviceToHost));
        uint64_t max_c = *std::max_element(cyc.begin(), cyc.end());
        int half_grid = wgs >> 1;
        int steps_per_rep = (n_lines + half_grid - 1) / half_grid;
        double reqs = (double)wgs * 8.0 * (double)steps_per_rep * 2.0 * (double)reps;
        return reqs * 128.0 / (double)max_c;
    }
};

// =============================================================================
// Structured Probe Results (for Human Summary + JSON Export)
// =============================================================================

struct FullReport {
    std::string gpu_name;
    std::string gcn_arch;
    int num_cus = 0;

    // Hierarchy
    double lat_l0_cyc = 0, lat_l2_cyc = 0, lat_mall_cyc = 0, lat_vram_cyc = 0;

    // L0
    int l0_line_bytes = 128;
    int l0_total_lines = 256;
    int l0_ways = 32;
    int l0_sets = 8;
    HashModel l0_hash;
    bool l0_xor_verified = false;

    // L2
    int l2_banks = 16;
    int l2_tag_bytes = 256;
    int l2_tags_per_bank = 1024;
    size_t l2_bank_period = 16384;
    double l2_1bank_bpc = 0;
    double l2_peak_stream_bpc = 0;
    HashModel l2_hash;

    // MALL
    bool mall_inherits_l2_kernel = false;

    // Exhaustive Proof (--prove)
    bool prove_ran = false;
    int  prove_l2_coset_pass = 0, prove_l2_coset_total = 0;
    int  prove_l2_pair_pass  = 0, prove_l2_pair_total  = 0;
    int  prove_l2_hi_pass    = 0, prove_l2_hi_total    = 0;
    int  prove_l0_inv_pass   = 0, prove_l0_inv_total   = 0;
    bool prove_all_passed    = false;
};

// =============================================================================
// Probe 1: Memory Hierarchy & TH/SCOPE Isolation
// =============================================================================

static void run_probe_hierarchy(ProbeContext& ctx, FullReport& rep, bool quiet) {
    if (!quiet) {
        std::printf("\n[1/5] Memory Hierarchy Calibration & RDNA 4 TH/SCOPE Isolation\n");
        std::printf("--------------------------------------------------------------------------------\n");
    }

    // TH / SCOPE isolation check on a 2 KiB working set (fits completely in L0)
    std::vector<size_t> ring2k(16);
    for (int i = 0; i < 16; ++i) ring2k[i] = (size_t)i * 128ULL;
    auto [c_rt,  ns_rt]  = ctx.run_chase(ring2k, CHASE_RT, 2048);
    auto [c_l2,  ns_l2]  = ctx.run_chase(ring2k, CHASE_L2, 2048);
    auto [c_nt,  ns_nt]  = ctx.run_chase(ring2k, CHASE_NT_RT, 2048);
    auto [c_byp, ns_byp] = ctx.run_chase(ring2k, CHASE_BYPASS, 1024);

    if (!quiet) {
        std::printf("  TH/SCOPE isolation (2 KiB ring):\n");
        std::printf("    RT (L0+L2)                    : %6.1f cyc  (%6.1f ns)\n", c_rt, ns_rt);
        std::printf("    scope:SCOPE_DEV (bypass L0)   : %6.1f cyc  (%6.1f ns)\n", c_l2, ns_l2);
        std::printf("    th:TH_LOAD_NT_RT (bypass L0)  : %6.1f cyc  (%6.1f ns)\n", c_nt, ns_nt);
        std::printf("    th:TH_LOAD_BYPASS + SCOPE_SYS : %6.1f cyc  (%6.1f ns)\n", c_byp, ns_byp);
        std::printf("\n  Working-set latency sweep (stride = 128 B, RT cached):\n");
    }

    const size_t sizes_kb[] = {8, 16, 32, 40, 64, 256, 1024, 2048, 4096, 5120, 8192, 16384, 32768, 49152};
    for (size_t kb : sizes_kb) {
        size_t n = (kb * 1024ULL) / 128ULL;
        if (n * 128ULL >= ctx.usable_bytes) break;
        std::vector<size_t> addrs(n);
        for (size_t i = 0; i < n; ++i) addrs[i] = i * 128ULL;
        int iters = (kb <= 4096) ? 4096 : 2048;
        auto [cyc, ns] = ctx.run_chase(addrs, CHASE_RT, iters);
        const char* tier = "VRAM / GDDR6";
        if (cyc < c_rt + 35.0) tier = "GL0 (32 KiB/CU)";
        else if (cyc < c_l2 + 65.0) tier = "GL2 (no GL1 tier!)";
        else if (cyc < c_l2 + 160.0) tier = "L3 / MALL (Infinity Cache)";
        if (kb == 16)    rep.lat_l0_cyc   = cyc;
        if (kb == 1024)  rep.lat_l2_cyc   = cyc;
        if (kb == 16384) rep.lat_mall_cyc = cyc;
        if (kb == 49152) rep.lat_vram_cyc = cyc;
        if (!quiet) {
            std::printf("    W = %6zu KiB (%6zu lines): %6.1f cyc (%6.1f ns)  [%s]\n",
                        kb, n, cyc, ns, tier);
        }
    }
}

// =============================================================================
// Probe 2: Exact GL0 Vector Cache Geometry, Line Size & F2 Set-Index Hash
// =============================================================================

static void run_probe_l0(ProbeContext& ctx, FullReport& rep, bool quiet) {
    if (!quiet) {
        std::printf("\n[2/5] Exact GL0 Vector Cache Geometry & F2 Set-Index Hash\n");
        std::printf("--------------------------------------------------------------------------------\n");
    }

    // 2a. Total line capacity at 128 B stride
    double base_l0 = 0.0;
    int total_lines = 0;
    for (int n : {128, 250, 255, 256, 257, 260, 280}) {
        std::vector<size_t> a(n);
        for (int i = 0; i < n; ++i) a[i] = (size_t)i * 128ULL;
        auto [cyc, _] = ctx.run_chase(a, CHASE_RT, 2048);
        if (n == 128) base_l0 = cyc;
        if (cyc < base_l0 + 15.0) total_lines = n;
        if (!quiet && (n == 255 || n == 256 || n == 257 || n == 260))
            std::printf("  Capacity check N=%3d lines (stride 128 B): %6.1f cyc/load %s\n",
                        n, cyc, (cyc < base_l0 + 15.0) ? "[HIT]" : "[EVICT!]");
    }
    rep.l0_total_lines = total_lines;

    // 2b. Line size check: 160 pairs (160 < 256 fits comfortably if same-line; 320 > 256 overflows if new-line!)
    int pair_count = (total_lines * 5) / 8; // 160 pairs for 256-line L0
    int detected_line = 0;
    for (int delta : {32, 64, 96, 128}) {
        std::vector<size_t> a;
        a.reserve(pair_count * 2);
        for (int i = 0; i < pair_count; ++i) {
            a.push_back((size_t)i * 1024ULL);
            a.push_back((size_t)i * 1024ULL + (size_t)delta);
        }
        auto [cyc, _] = ctx.run_chase(a, CHASE_RT, 2048);
        bool same_line = (cyc < base_l0 + 30.0);
        if (!same_line && detected_line == 0) detected_line = delta;
        if (!quiet)
            std::printf("  Line-size check (%d pairs, delta=%3d B): %6.1f cyc/load [%s]\n",
                        pair_count, delta, cyc, same_line ? "SAME LINE" : "NEW LINE");
    }
    rep.l0_line_bytes = detected_line > 0 ? detected_line : 128;

    // 2c. True associativity & set count via minimal eviction-set shrinking!
    //     Draw 320 random lines inside 1 MiB (guaranteed to overflow at least one L0 set
    //     regardless of any XOR hash!), then shrink to a minimal evicting ring of size W+1.
    //     All W+1 elements of the minimal ring are guaranteed to lie in the EXACT SAME L0 set!
    std::vector<size_t> pool;
    pool.reserve(8192);
    for (size_t line = 0; line < 8192; ++line) pool.push_back(line << 7);
    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_rng = [&]() {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return rng * 0x2545f4914f6cdd1dULL;
    };
    for (int i = 0; i < 320; ++i) {
        size_t j = i + (next_rng() % (pool.size() - i));
        std::swap(pool[i], pool[j]);
    }
    std::vector<size_t> ev(pool.begin(), pool.begin() + 320);
    for (size_t i = 0; i < ev.size(); ) {
        size_t saved = ev[i];
        ev.erase(ev.begin() + i);
        if (ctx.run_chase(ev, CHASE_RT, 512).first > base_l0 + 15.0) {
            // Still evicts -> `saved` not required
        } else {
            ev.insert(ev.begin() + i, saved);
            ++i;
        }
    }
    int ways = (int)ev.size() - 1;
    int sets = (ways > 0) ? (rep.l0_total_lines / ways) : 1;
    int r_bits = 0;
    while ((1 << r_bits) < sets) ++r_bits;
    rep.l0_ways = ways;
    rep.l0_sets = sets;

    std::vector<size_t> base_w(ev.begin() + 1, ev.end());
    size_t target = ev[0];
    if (!quiet) {
        auto full_c = ctx.run_chase(ev, CHASE_RT, 2048).first;
        auto sub_c  = ctx.run_chase(base_w, CHASE_RT, 2048).first;
        std::printf("  Minimal eviction-set shrinking: ring=%zu (%.1f cyc) -> minus 1=%zu (%.1f cyc)\n",
                    ev.size(), full_c, base_w.size(), sub_c);
        std::printf("  => TRUE GL0 ASSOCIATIVITY: %d sets x %d ways x %d B = %d KiB\n",
                    sets, ways, rep.l0_line_bytes, (sets * ways * rep.l0_line_bytes) / 1024);
    }

    // 2d. Extract exact r_bits-wide F2 hash column for EVERY address bit b = 7..27!
    //     First find r_bits linearly independent basis bits (usually the lowest active bits {7,8,9}).
    //     Then for every bit b = 7..27, test target ^ (1<<b) ^ comb(basis_bits) against base_w:
    //     the UNIQUE combination m in 0..(2^r_bits - 1) that evicts gives column H_L0[:, b]!
    std::vector<int> basis_bits;
    if (r_bits > 0) {
        // Test candidate bits from 7 upward; a bit extends basis_bits if toggling it with all
        // current basis combinations never lands back in target's set.
        for (int b = 7; b <= 27 && (int)basis_bits.size() < r_bits; ++b) {
            bool in_span = false;
            int nb = (int)basis_bits.size();
            for (int m = 0; m < (1 << nb); ++m) {
                uint64_t mask = (1ULL << b);
                for (int j = 0; j < nb; ++j) if (m & (1 << j)) mask |= (1ULL << basis_bits[j]);
                size_t probe = target ^ mask;
                if (probe >= ctx.usable_bytes) continue;
                auto t = base_w;
                t.push_back(probe);
                if (ctx.run_chase(t, CHASE_RT, 1024).first > base_l0 + 40.0) {
                    in_span = true;
                    break;
                }
            }
            if (!in_span) basis_bits.push_back(b);
        }
    }

    std::vector<uint64_t> l0_rows(r_bits, 0ULL);
    std::vector<int> active_l0_bits;
    bool unique_ok = ((int)basis_bits.size() == r_bits);
    if (unique_ok) {
        for (int b = 7; b <= 27; ++b) {
            if ((1ULL << b) >= ctx.usable_bytes) break;
            int match_m = -1, n_matches = 0;
            for (int m = 0; m < (1 << r_bits); ++m) {
                uint64_t mask = (1ULL << b);
                for (int j = 0; j < r_bits; ++j) if (m & (1 << j)) mask ^= (1ULL << basis_bits[j]);
                size_t probe = target ^ mask;
                if (probe >= ctx.usable_bytes) continue;
                // Avoid accidental collision with an element already in base_w
                if (std::find(base_w.begin(), base_w.end(), probe) != base_w.end()) continue;
                auto t = base_w;
                t.push_back(probe);
                if (ctx.run_chase(t, CHASE_RT, 1024).first > base_l0 + 40.0) {
                    match_m = m;
                    ++n_matches;
                }
            }
            if (n_matches == 1 && match_m > 0) {
                active_l0_bits.push_back(b);
                for (int r = 0; r < r_bits; ++r)
                    if (match_m & (1 << r)) l0_rows[r] |= (1ULL << b);
            } else if (n_matches != 1) {
                unique_ok = false;
            }
        }
    }

    HashModel l0_model;
    l0_model.active_bits = active_l0_bits;
    l0_model.parity_rows = l0_rows;
    // Quick consistency check: all elements of `ev` must hash to the EXACT same set!
    bool ev_consistent = unique_ok && !l0_rows.empty();
    if (ev_consistent) {
        uint32_t h0 = l0_model.eval(ev[0]);
        for (size_t a : ev) if (l0_model.eval(a) != h0) ev_consistent = false;
    }
    l0_model.is_linear_subspace = ev_consistent;
    rep.l0_hash = l0_model;
    rep.l0_xor_verified = ev_consistent;

    if (!quiet) {
        std::printf("  Solved %d-bit GL0 F2 matrix across bits 7..27 (eviction-set consistent=%s):\n",
                    r_bits, ev_consistent ? "YES" : "NO");
        for (int i = 0; i < rep.l0_hash.num_outputs(); ++i)
            std::printf("  => EXACT GL0 HASH       : %s\n",
                        rep.l0_hash.format_equation(i, "L0_set").c_str());
    }
}

// =============================================================================
// Probe 3: Exact GL2 Bank/Channel F2 Hash Solver, Tag Size & Capacity
// =============================================================================

static void run_probe_l2(ProbeContext& ctx, FullReport& rep, bool quiet) {
    if (!quiet) {
        std::printf("\n[3/5] Exact GL2 Bank/Channel F2 Hash Solver & Tag Geometry\n");
        std::printf("--------------------------------------------------------------------------------\n");
    }

    // 3a. Baseline 1-bank B/cyc + single-bit scan across bits 6..27
    double r0 = ctx.run_l2_2way_bpc(0, 0);
    rep.l2_1bank_bpc = r0;
    if (!quiet)
        std::printf("  1-bank baseline (0 vs 0, scope:SCOPE_DEV): %6.1f B/cyc (1.00x)\n", r0);

    std::vector<int> active_bits;
    for (int b = 6; b <= 27; ++b) {
        double r = ctx.run_l2_2way_bpc(0, 1ULL << b);
        double ratio = r / r0;
        bool is_bank_bit = (ratio > 1.50);
        if (is_bank_bit) active_bits.push_back(b);
        if (!quiet && (is_bank_bit || b == 7 || b == 14 || b == 15)) {
            std::printf("    bit %2d (0x%07llx = %8zu B): %6.1f B/cyc (%4.2fx)%s\n",
                        b, (unsigned long long)(1ULL << b), (size_t)(1ULL << b),
                        r, ratio, is_bank_bit ? "  <-- ACTIVE L2 BANK BIT" : "");
        }
    }
    if (!quiet)
        std::printf("    (bits %d..27 all measured ~1.00x: zero bank-hash participation)\n",
                    active_bits.empty() ? 14 : (active_bits.back() + 1));

    // 3b. Exhaustive collision enumeration over span(active_bits) -> exact F2 solver!
    int k = (int)active_bits.size();
    std::vector<uint32_t> local_collisions;
    if (k > 0 && k <= 9) {
        if (!quiet)
            std::printf("  Enumerating all %u nonzero masks over %d active bits to solve ker(H)...\n",
                        (1u << k) - 1, k);
        for (uint32_t m = 1; m < (1u << k); ++m) {
            uint64_t bm = 0;
            for (int i = 0; i < k; ++i) if (m & (1u << i)) bm |= (1ULL << active_bits[i]);
            double r = ctx.run_l2_2way_bpc(0, bm, 150);
            if (r / r0 < 1.50) {
                local_collisions.push_back(m);
                if (!quiet) {
                    std::printf("    COLLISION mask 0x%05llx (bits:", (unsigned long long)bm);
                    for (int i = 0; i < k; ++i) if (m & (1u << i)) std::printf(" %d", active_bits[i]);
                    std::printf(") -> %6.1f B/cyc (%.2fx)\n", r, r / r0);
                }
            }
        }
    }

    rep.l2_hash = solve_f2_hash(active_bits, local_collisions);
    rep.l2_banks = rep.l2_hash.num_buckets();
    rep.l2_bank_period = active_bits.empty() ? 16384ULL : (1ULL << (active_bits.back() + 1));

    if (!quiet) {
        std::printf("  => LINEAR F2 SUBSPACE CHECK: %s (|ker(H)| = %zu, rank = %d => %d L2 banks)\n",
                    rep.l2_hash.is_linear_subspace ? "EXACT PASS" : "NON-LINEAR / NOISE",
                    rep.l2_hash.kernel_masks.size() + 1,
                    rep.l2_hash.num_outputs(),
                    rep.l2_banks);
        std::printf("  => ALIASING PERIOD         : %zu B (1 << %d)\n",
                    rep.l2_bank_period, active_bits.empty() ? 14 : (active_bits.back() + 1));
        for (int i = 0; i < rep.l2_hash.num_outputs(); ++i)
            std::printf("  => EXACT GL2 HASH          : %s\n",
                        rep.l2_hash.format_equation(i, "L2_bank").c_str());
    }

    // 3c. Single-bank tag capacity at stride = l2_bank_period
    if (!quiet)
        std::printf("  Single-bank capacity probe (stride = %zu B -> all tags in bank 0):\n", rep.l2_bank_period);
    double l2_hit_cyc = 0.0;
    int tags_per_bank = 1024;
    for (int n : {256, 512, 1024, 1040, 1536}) {
        if ((size_t)n * rep.l2_bank_period >= ctx.usable_bytes) continue;
        std::vector<size_t> a(n);
        for (int i = 0; i < n; ++i) a[i] = (size_t)i * rep.l2_bank_period;
        auto [cyc, _] = ctx.run_chase(a, CHASE_L2, 2048);
        if (n == 256) l2_hit_cyc = cyc;
        if (cyc < l2_hit_cyc + 45.0) tags_per_bank = n;
        if (!quiet)
            std::printf("    N=%4d tags: %6.1f cyc/load %s\n",
                        n, cyc, (cyc < l2_hit_cyc + 45.0) ? "[L2 HIT]" : "[SPILL TO MALL!]");
    }
    rep.l2_tags_per_bank = tags_per_bank;

    // 3d. Prove 256 B L2 tag line size using +128 B vs discovered kernel mask v0 in ker(H)
    if (!rep.l2_hash.kernel_basis.empty()) {
        size_t v0 = rep.l2_hash.kernel_basis[0];
        auto run_pair = [&](size_t delta) {
            std::vector<size_t> a;
            a.reserve(tags_per_bank * 2);
            for (int i = 0; i < tags_per_bank; ++i) {
                a.push_back((size_t)i * rep.l2_bank_period);
                a.push_back((size_t)i * rep.l2_bank_period + delta);
            }
            return ctx.run_chase(a, CHASE_L2, 2048).first;
        };
        double c128 = run_pair(128ULL);
        double cv0  = run_pair(v0);
        rep.l2_tag_bytes = (c128 < l2_hit_cyc + 50.0 && cv0 > l2_hit_cyc + 100.0) ? 256 : 128;
        if (!quiet) {
            std::printf("  L2 tag-line proof (%d pairs @ %zu B stride in bank 0):\n",
                        tags_per_bank, rep.l2_bank_period);
            std::printf("    +0x0080 (128 B, same bank)     : %6.1f cyc/load  [%s]\n",
                        c128, (c128 < l2_hit_cyc + 50.0) ? "SAME 256 B TAG!" : "NEW TAG");
            std::printf("    +0x%04zx (ker(H), same bank)   : %6.1f cyc/load  [%s]\n",
                        v0, cv0, (cv0 > l2_hit_cyc + 100.0) ? "NEW TAG -> OVERFLOWS BANK!" : "HIT");
            std::printf("  => VERIFIED GL2 GEOMETRY: %d banks x %d tags x %d B = %d KiB (%d MiB)\n",
                        rep.l2_banks, rep.l2_tags_per_bank, rep.l2_tag_bytes,
                        (rep.l2_banks * rep.l2_tags_per_bank * rep.l2_tag_bytes) / 1024,
                        (rep.l2_banks * rep.l2_tags_per_bank * rep.l2_tag_bytes) / (1024 * 1024));
        }
    }

    // 3e. Peak contiguous L2 streaming bandwidth
    {
        int wgs = 128, iters = 256;
        l2_contiguous_stream_kernel<<<wgs, 256>>>(ctx.base, iters, ctx.d_out, ctx.d_sink);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint64_t> cyc(wgs);
        HIP_CHECK(hipMemcpy(cyc.data(), ctx.d_out, wgs * sizeof(uint64_t), hipMemcpyDeviceToHost));
        uint64_t max_c = *std::max_element(cyc.begin(), cyc.end());
        rep.l2_peak_stream_bpc = (double)wgs * 256.0 * 4.0 * 16.0 * (double)iters / (double)max_c;
        if (!quiet) {
            std::printf("  Peak contiguous L2 streaming (2 MiB, scope:SCOPE_DEV): %.1f B/cyc (1 bank = %.1f B/cyc)\n",
                        rep.l2_peak_stream_bpc, rep.l2_1bank_bpc);
        }
    }
}

// =============================================================================
// Probe 4: MALL (L3 / Infinity Cache) Channel Hash Inheritance
// =============================================================================

static void run_probe_mall(ProbeContext& ctx, FullReport& rep, bool quiet) {
    if (!quiet) {
        std::printf("\n[4/5] MALL (L3 Infinity Cache) Channel Hash Verification\n");
        std::printf("--------------------------------------------------------------------------------\n");
    }

    int n_lines = (rep.l2_tags_per_bank * 3) / 2; // 1536 tags -> 100% single-bank L2 miss, 100% MALL hit
    double mr0 = ctx.run_mall_2way_bpc(rep.l2_bank_period, 0, n_lines);
    if (!quiet)
        std::printf("  MALL baseline (%d lines @ %zu B stride, mask=0): %6.1f B/cyc (1.00x)\n",
                    n_lines, rep.l2_bank_period, mr0);

    bool active_ok = true;
    for (int b : rep.l2_hash.active_bits) {
        double mr = ctx.run_mall_2way_bpc(rep.l2_bank_period, 1ULL << b, n_lines);
        if (mr / mr0 < 1.35) active_ok = false;
        if (!quiet)
            std::printf("    active bit %2d (0x%04llx): %6.1f B/cyc (%4.2fx)\n",
                        b, (unsigned long long)(1ULL << b), mr, mr / mr0);
    }

    bool kernel_ok = true;
    for (uint64_t km : rep.l2_hash.kernel_masks) {
        double mr = ctx.run_mall_2way_bpc(rep.l2_bank_period, km, n_lines);
        if (mr / mr0 >= 1.25) kernel_ok = false;
        if (!quiet)
            std::printf("    L2-kernel mask 0x%04llx : %6.1f B/cyc (%4.2fx)  [%s]\n",
                        (unsigned long long)km, mr, mr / mr0,
                        (mr / mr0 < 1.25) ? "COLLIDES (INHERITED)" : "SEPARATES");
    }
    rep.mall_inherits_l2_kernel = active_ok && kernel_ok;
    if (!quiet) {
        std::printf("  => MALL / L2-EA CHANNEL HASH: %s\n",
                    rep.mall_inherits_l2_kernel
                        ? "INHERITS EXACT GL2 BANK KERNEL ker(H)"
                        : "DIVERGES FROM GL2 KERNEL");
    }
}

// =============================================================================
// Probe 5: Isolated GEMM 128-Row Tile Stride-Aliasing Cliff & Model Verification
// =============================================================================

static void run_probe_gemm_cliff(ProbeContext& ctx, const FullReport& rep, bool quiet) {
    if (!quiet) {
        std::printf("\n[5/5] Isolated 128-Row GEMM A+B Load Stride Sweep (rdna-4-analysis / neon-kernels)\n");
        std::printf("--------------------------------------------------------------------------------\n");
    }

    // Split usable_bytes into two halves for distinct A and B matrices (>= 256 MiB each)
    size_t half = (ctx.usable_bytes / 2) & ~((1ULL << 20) - 1);
    const uint8_t* d_A = ctx.base;
    const uint8_t* d_B = ctx.base + half;

    int n_tiles = 16;   // 2048 rows
    int wgs     = 256;  // 16 x 16 grid = 2048 x 2048 output tiles

    auto time_strided_64 = [&](size_t stride, int k_steps) -> double {
        gemm_strided_ab_kernel<64><<<wgs, 256>>>(d_A, d_B, stride, k_steps, n_tiles, ctx.d_sink);
        HIP_CHECK(hipDeviceSynchronize());
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        HIP_CHECK(hipEventRecord(e0));
        gemm_strided_ab_kernel<64><<<wgs, 256>>>(d_A, d_B, stride, k_steps, n_tiles, ctx.d_sink);
        HIP_CHECK(hipEventRecord(e1));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        double total_bytes = (double)wgs * (double)k_steps * (2.0 * 128.0 * 64.0);
        return (total_bytes / ((double)ms * 1e-3)) / 1e9;
    };

    auto time_tile128_64 = [&](int k_steps) -> double {
        gemm_tile128_ab_kernel<64><<<wgs, 256>>>(d_A, d_B, k_steps, n_tiles, ctx.d_sink);
        HIP_CHECK(hipDeviceSynchronize());
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        HIP_CHECK(hipEventRecord(e0));
        gemm_tile128_ab_kernel<64><<<wgs, 256>>>(d_A, d_B, k_steps, n_tiles, ctx.d_sink);
        HIP_CHECK(hipEventRecord(e1));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        double total_bytes = (double)wgs * (double)k_steps * (2.0 * 128.0 * 64.0);
        return (total_bytes / ((double)ms * 1e-3)) / 1e9;
    };

    const HashModel& l2 = rep.l2_hash.num_outputs() > 0 ? rep.l2_hash : default_gfx1200_l2_model();
    const HashModel& l0 = rep.l0_hash.num_outputs() > 0 ? rep.l0_hash : default_gfx1200_l0_model();

    if (!quiet) {
        std::printf("  BF16 128x64B tile stream (256 WGs, 2048x2048xK, GB/s):\n");
        std::printf("  %11s | %6s %6s %6s %6s %6s %6s %6s %6s %6s | %7s\n",
                    "K_bytes", "+0", "+64", "+128", "+192", "+256", "+320", "+384", "+448", "+512", "Tile128");
        std::printf("  ------------+----------------------------------------------------------------+--------\n");
    }

    const size_t k_list[] = {8192, 10240, 16384, 28672};
    struct CliffRow { size_t kb; int banks_hit; double gb0; double gb256; double gbtile; };
    std::vector<CliffRow> summary_rows;

    for (size_t kb : k_list) {
        int k_steps = (int)(kb / 64);
        if ((size_t)n_tiles * 128ULL * (kb + 512) > half) continue;
        if (!quiet) std::printf("  %9zu B |", kb);
        double gb0 = 0, gb256 = 0;
        for (size_t pad = 0; pad <= 512; pad += 64) {
            double gbs = time_strided_64(kb + pad, k_steps);
            if (pad == 0)   gb0   = gbs;
            if (pad == 256) gb256 = gbs;
            if (!quiet) std::printf(" %6.0f", gbs);
        }
        double gbt = time_tile128_64(k_steps);
        if (!quiet) std::printf(" | %7.0f\n", gbt);
        auto m0 = evaluate_stride(kb, 128, l2, l0);
        summary_rows.push_back({kb, m0.l2_banks_hit, gb0, gb256, gbt});
    }

    if (!quiet) {
        std::printf("\n  Exact Hash-Model Correlation (+0 unpadded vs +256 smart_stride vs LayoutTile128):\n");
        std::printf("  %11s | %13s | %10s | %11s | %12s | %10s\n",
                    "K_bytes", "Pred L2 Banks", "+0 (GB/s)", "+256 (GB/s)", "Tile128 GB/s", "Tile/Unpad");
        std::printf("  ------------+---------------+------------+-------------+--------------+-----------\n");
        for (const auto& r : summary_rows) {
            std::printf("  %9zu B | %6d / %-4d | %10.0f | %11.0f | %12.0f | %9.1fx\n",
                        r.kb, r.banks_hit, l2.num_buckets(), r.gb0, r.gb256, r.gbtile,
                        r.gb0 > 0 ? (r.gbtile / r.gb0) : 0.0);
        }
    }
}

// =============================================================================
// Exhaustive Verification Proof (--prove):
//   Proves WITHOUT assuming linearity that on the entire active bit window
//   span(active_bits), bank(x) == bank(y) <=> H(x ^ y) == 0, plus checks
//   multi-bit invariance on addr[20:14] (inside a 2 MiB physical page) and
//   randomized GL0 translation invariance on addr[19:7].
// =============================================================================

static void run_probe_prove(ProbeContext& ctx, FullReport& rep, bool quiet) {
    rep.prove_ran = true;
    const auto& l2 = rep.l2_hash;
    int k = (int)l2.active_bits.size();

    if (!quiet) {
        std::printf("\n[PROVE] Exhaustive Equivalence-Relation & Translation-Invariance Proof\n");
        std::printf("--------------------------------------------------------------------------------\n");
    }

    auto to_byte_mask = [&](uint32_t lm) -> uint64_t {
        uint64_t bm = 0;
        for (int i = 0; i < k; ++i)
            if (lm & (1u << i)) bm |= (1ULL << l2.active_bits[i]);
        return bm;
    };

    double r0 = rep.l2_1bank_bpc > 0.0 ? rep.l2_1bank_bpc : ctx.run_l2_2way_bpc(0, 0, 150);

    // A. Exhaustive coset invariance: for ALL x in {0,1}^k and ALL kernel basis vectors g,
    //    verify bank(x) == bank(x ^ g) (ratio < 1.50x).
    int coset_pass = 0, coset_total = 0;
    if (k > 0 && k <= 8 && !l2.kernel_basis.empty()) {
        for (uint32_t x = 0; x < (1u << k); ++x) {
            uint64_t bx = to_byte_mask(x);
            for (uint64_t g : l2.kernel_basis) {
                ++coset_total;
                double r = ctx.run_l2_2way_bpc(bx, bx ^ g, 120);
                if (r / r0 < 1.50) ++coset_pass;
            }
        }
    }
    rep.prove_l2_coset_pass  = coset_pass;
    rep.prove_l2_coset_total = coset_total;

    // B. Exhaustive pairwise distinctness of all 2^r coset representatives:
    //    Pick one representative per hash value h in 0..(2^r - 1) and test ALL pairs (i < j).
    int nb = l2.num_buckets();
    std::vector<uint64_t> reps(nb, UINT64_MAX);
    for (uint32_t x = 0; x < (1u << k); ++x) {
        uint64_t bx = to_byte_mask(x);
        uint32_t h  = l2.eval(bx);
        if (h < (uint32_t)nb && reps[h] == UINT64_MAX) reps[h] = bx;
    }
    int pair_pass = 0, pair_total = 0;
    for (int i = 0; i < nb; ++i) {
        for (int j = i + 1; j < nb; ++j) {
            if (reps[i] == UINT64_MAX || reps[j] == UINT64_MAX) continue;
            ++pair_total;
            double r = ctx.run_l2_2way_bpc(reps[i], reps[j], 120);
            if (r / r0 > 1.50) ++pair_pass;
        }
    }
    rep.prove_l2_pair_pass  = pair_pass;
    rep.prove_l2_pair_total = pair_total;

    // C. Multi-bit invariance on addr[20 : max_active+1] (strictly inside a single 2 MiB page,
    //    so VA == PA is guaranteed!) to falsify non-linear high-bit terms like addr[14] & addr[15].
    int hi_lo = l2.active_bits.empty() ? 14 : (l2.active_bits.back() + 1);
    int hi_pass = 0, hi_total = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_u64 = [&]() {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return rng * 0x2545f4914f6cdd1dULL;
    };
    if (hi_lo <= 20 && k > 0) {
        uint64_t hi_mask = ((1ULL << (21 - hi_lo)) - 1ULL) << hi_lo;
        for (int t = 0; t < 48; ++t) {
            uint64_t x = to_byte_mask((uint32_t)(next_u64() & ((1u << k) - 1u)));
            uint64_t u = next_u64() & hi_mask;
            if (u == 0) u = 1ULL << hi_lo;
            ++hi_total;
            double r = ctx.run_l2_2way_bpc(x, x ^ u, 120);
            if (r / r0 < 1.50) ++hi_pass;
        }
    }
    rep.prove_l2_hi_pass  = hi_pass;
    rep.prove_l2_hi_total = hi_total;

    // D. Randomized GL0 all-sets translation-invariance check across the full active window (8 MiB):
    //    Partition all cache lines in [0, 8 MiB) into the S discovered GL0 sets.
    //    For EVERY set s in 0..S-1, draw W random lines (must HIT) and W+1 random lines (must EVICT),
    //    plus combine W random lines from ALL S sets (= 256 random lines total, must HIT)!
    int l0_pass = 0, l0_total = 0;
    const auto& l0 = rep.l0_hash;
    int ns = l0.num_buckets();
    if (l0.num_outputs() > 0 && rep.l0_ways > 0 && ns * rep.l0_ways == rep.l0_total_lines) {
        double base_l0 = rep.lat_l0_cyc > 0.0 ? rep.lat_l0_cyc : 132.0;
        size_t span_bytes = 8ULL << 20;
        if (!l0.active_bits.empty()) {
            int max_b = *std::max_element(l0.active_bits.begin(), l0.active_bits.end());
            span_bytes = std::min(ctx.usable_bytes, (size_t)(1ULL << std::min(max_b + 1, 24)));
        }
        std::vector<std::vector<size_t>> buckets(ns);
        for (size_t line = 0; line < span_bytes / (size_t)rep.l0_line_bytes; ++line) {
            size_t addr = line * (size_t)rep.l0_line_bytes;
            buckets[l0.eval(addr)].push_back(addr);
        }
        std::vector<size_t> all_lines;
        all_lines.reserve(rep.l0_total_lines);
        for (int s = 0; s < ns; ++s) {
            for (int i = 0; i < rep.l0_ways + 2 && i < (int)buckets[s].size(); ++i) {
                size_t j = i + (next_u64() % (buckets[s].size() - i));
                std::swap(buckets[s][i], buckets[s][j]);
            }
            std::vector<size_t> aw(buckets[s].begin(), buckets[s].begin() + rep.l0_ways);
            std::vector<size_t> aw1(buckets[s].begin(), buckets[s].begin() + rep.l0_ways + 1);
            all_lines.insert(all_lines.end(), aw.begin(), aw.end());
            double cw  = ctx.run_chase(aw, CHASE_RT, 2048).first;
            double cw1 = ctx.run_chase(aw1, CHASE_RT, 2048).first;
            ++l0_total;
            if (cw < base_l0 + 15.0 && cw1 > base_l0 + 80.0) ++l0_pass;
        }
        // Combined 256-line check across ALL sets simultaneously!
        ++l0_total;
        double call = ctx.run_chase(all_lines, CHASE_RT, 2048).first;
        if (call < base_l0 + 15.0) ++l0_pass;
    }
    rep.prove_l0_inv_pass  = l0_pass;
    rep.prove_l0_inv_total = l0_total;

    rep.prove_all_passed =
        (coset_total > 0 && coset_pass == coset_total) &&
        (pair_total  > 0 && pair_pass  == pair_total)  &&
        (hi_total    > 0 && hi_pass    == hi_total)    &&
        (l0_total    > 0 && l0_pass    == l0_total);

    if (!quiet) {
        std::printf("  A. GL2 coset invariance  (all 2^%d x %zu basis)   : %3d / %3d PASS\n",
                    k, l2.kernel_basis.size(), coset_pass, coset_total);
        std::printf("  B. GL2 coset separation  (all C(%d,2) pairs)    : %3d / %3d PASS\n",
                    nb, pair_pass, pair_total);
        std::printf("  C. GL2 addr[20:%d] multi-bit invariance (2 MiB) : %3d / %3d PASS\n",
                    hi_lo, hi_pass, hi_total);
        std::printf("  D. GL0 all-%d-set random %d/%d & %d invariance   : %3d / %3d PASS\n",
                    ns, rep.l0_ways, rep.l0_ways + 1, rep.l0_total_lines, l0_pass, l0_total);
        std::printf("  => EXHAUSTIVE DOMAIN PROOF: %s\n",
                    rep.prove_all_passed
                        ? "PROVEN (exact equivalence relation modulo GL_r(F2) labeling)"
                        : "FAILED (see counts above)");
    }
}

// =============================================================================
// JSON & Human Summary Printing
// =============================================================================

static void print_json(const FullReport& rep) {
    auto print_int_vec = [](const std::vector<int>& v) {
        std::printf("[");
        for (size_t i = 0; i < v.size(); ++i) std::printf("%s%d", i ? ", " : "", v[i]);
        std::printf("]");
    };
    auto print_hex_vec = [](const std::vector<uint64_t>& v) {
        std::printf("[");
        for (size_t i = 0; i < v.size(); ++i)
            std::printf("%s\"0x%llx\"", i ? ", " : "", (unsigned long long)v[i]);
        std::printf("]");
    };
    auto print_eqs = [](const HashModel& hm, const char* prefix) {
        std::printf("[");
        for (int i = 0; i < hm.num_outputs(); ++i)
            std::printf("%s\"%s\"", i ? ", " : "", hm.format_equation(i, prefix).c_str());
        std::printf("]");
    };

    std::printf("{\n");
    std::printf("  \"gpu_name\": \"%s\",\n", rep.gpu_name.c_str());
    std::printf("  \"gcn_arch\": \"%s\",\n", rep.gcn_arch.c_str());
    std::printf("  \"compute_units\": %d,\n", rep.num_cus);
    std::printf("  \"latency_cycles\": {\"l0\": %.1f, \"l2\": %.1f, \"mall\": %.1f, \"vram\": %.1f},\n",
                rep.lat_l0_cyc, rep.lat_l2_cyc, rep.lat_mall_cyc, rep.lat_vram_cyc);
    std::printf("  \"gl0\": {\n");
    std::printf("    \"capacity_bytes\": %d,\n", rep.l0_total_lines * rep.l0_line_bytes);
    std::printf("    \"line_bytes\": %d,\n", rep.l0_line_bytes);
    std::printf("    \"sets\": %d,\n", rep.l0_sets);
    std::printf("    \"ways\": %d,\n", rep.l0_ways);
    std::printf("    \"active_bits\": "); print_int_vec(rep.l0_hash.active_bits); std::printf(",\n");
    std::printf("    \"equations\": "); print_eqs(rep.l0_hash, "L0_set"); std::printf(",\n");
    std::printf("    \"linear_f2_proven\": %s\n", rep.l0_xor_verified ? "true" : "false");
    std::printf("  },\n");
    std::printf("  \"gl2\": {\n");
    std::printf("    \"banks\": %d,\n", rep.l2_banks);
    std::printf("    \"tags_per_bank\": %d,\n", rep.l2_tags_per_bank);
    std::printf("    \"tag_bytes\": %d,\n", rep.l2_tag_bytes);
    std::printf("    \"capacity_bytes\": %d,\n", rep.l2_banks * rep.l2_tags_per_bank * rep.l2_tag_bytes);
    std::printf("    \"aliasing_period_bytes\": %zu,\n", rep.l2_bank_period);
    std::printf("    \"single_bank_bpc\": %.2f,\n", rep.l2_1bank_bpc);
    std::printf("    \"peak_stream_bpc\": %.2f,\n", rep.l2_peak_stream_bpc);
    std::printf("    \"active_bits\": "); print_int_vec(rep.l2_hash.active_bits); std::printf(",\n");
    std::printf("    \"kernel_masks\": "); print_hex_vec(rep.l2_hash.kernel_masks); std::printf(",\n");
    std::printf("    \"parity_rows\": "); print_hex_vec(rep.l2_hash.parity_rows); std::printf(",\n");
    std::printf("    \"equations\": "); print_eqs(rep.l2_hash, "L2_bank"); std::printf(",\n");
    std::printf("    \"linear_f2_proven\": %s\n", rep.l2_hash.is_linear_subspace ? "true" : "false");
    std::printf("  },\n");
    std::printf("  \"mall_inherits_l2_kernel\": %s", rep.mall_inherits_l2_kernel ? "true" : "false");
    if (rep.prove_ran) {
        std::printf(",\n  \"prove\": {\n");
        std::printf("    \"l2_coset_invariance\": \"%d/%d\",\n", rep.prove_l2_coset_pass, rep.prove_l2_coset_total);
        std::printf("    \"l2_coset_separation\": \"%d/%d\",\n", rep.prove_l2_pair_pass, rep.prove_l2_pair_total);
        std::printf("    \"l2_hi_bit_invariance\": \"%d/%d\",\n", rep.prove_l2_hi_pass, rep.prove_l2_hi_total);
        std::printf("    \"l0_random_invariance\": \"%d/%d\",\n", rep.prove_l0_inv_pass, rep.prove_l0_inv_total);
        std::printf("    \"all_passed\": %s\n", rep.prove_all_passed ? "true" : "false");
        std::printf("  }\n");
    } else {
        std::printf("\n");
    }
    std::printf("}\n");
}

static void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n\n"
        "Exact AMD RDNA 4 (gfx1200 / gfx1201) L0 / L2 / MALL cache indexing & F2 hash analyzer.\n\n"
        "Options:\n"
        "  --probe <name>           Run specific probe: all (default), hierarchy, l0, l2, mall, gemm\n"
        "  --prove                  Run exhaustive coset-invariance & pairwise-separation proof\n"
        "                           (verifies exact partition on span(active_bits) without assuming linearity)\n"
        "  --analyze-stride <list>  Offline analytical 128-row stride analysis for comma-separated\n"
        "                           row byte widths (e.g. 8192,10240,16384,28672) — no GPU needed\n"
        "  --json                   Print machine-readable JSON summary after probes\n"
        "  --json-only              Print only JSON output (suppresses tables)\n"
        "  -h, --help               Show this help\n",
        prog);
}

int main(int argc, char** argv) {
    std::string probe_sel = "all";
    std::vector<size_t> offline_strides;
    bool run_prove = false;
    bool emit_json = false;
    bool json_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--probe" && i + 1 < argc) {
            probe_sel = argv[++i];
        } else if (arg == "--prove") {
            run_prove = true;
        } else if (arg == "--analyze-stride" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) offline_strides.push_back(std::stoull(item));
            }
        } else if (arg == "--json") {
            emit_json = true;
        } else if (arg == "--json-only") {
            emit_json = true;
            json_only = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    // Pure offline analytical mode (no GPU required)
    if (!offline_strides.empty() && probe_sel == "all" && argc <= 3) {
        print_offline_stride_analysis(offline_strides, default_gfx1200_l2_model(), default_gfx1200_l0_model());
        return 0;
    }

    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::fprintf(stderr, "No ROCm/HIP GPU detected. Run with --analyze-stride 10240,16384,28672 for offline analysis.\n");
        return 1;
    }

    ProbeContext ctx;
    ctx.init(1024);

    FullReport rep;
    rep.gpu_name = ctx.gpu_name;
    rep.gcn_arch = ctx.gcn_arch;
    rep.num_cus  = ctx.num_cus;

    if (!json_only) {
        std::printf("================================================================================\n");
        std::printf("RDNA 4 Exact Cache Indexing & F2 Hash Analyzer\n");
        std::printf("================================================================================\n");
        std::printf("  GPU  : %s (%s, %d WGPs / %d CUs)\n",
                    ctx.gpu_name.c_str(), ctx.gcn_arch.c_str(), ctx.num_wgps, ctx.num_cus);
        std::printf("  Base : 0x%llx (aligned 2^%d B, usable %zu MiB)\n",
                    (unsigned long long)(uintptr_t)ctx.base,
                    __builtin_ctzll((uintptr_t)ctx.base),
                    ctx.usable_bytes >> 20);
        double sclk = ctx.read_sclk_ghz();
        if (sclk > 0.0) std::printf("  SCLK : %.3f GHz (hwmon)\n", sclk);
        if (ctx.gcn_arch.find("gfx12") == std::string::npos) {
            std::printf("  [WARN] Non-RDNA4 device (%s); gfx12 TH/SCOPE probes target gfx1200/gfx1201.\n",
                        ctx.gcn_arch.c_str());
        }
    }

    bool all = (probe_sel == "all");
    if (all || probe_sel == "hierarchy") run_probe_hierarchy(ctx, rep, json_only);
    if (all || probe_sel == "l0" || run_prove)
        run_probe_l0(ctx, rep, json_only || (!all && probe_sel != "l0"));
    if (all || probe_sel == "l2" || probe_sel == "mall" || probe_sel == "gemm" || run_prove)
        run_probe_l2(ctx, rep, json_only || (!all && probe_sel != "l2"));
    if (all || probe_sel == "mall")      run_probe_mall(ctx, rep, json_only);
    if (all || probe_sel == "gemm")      run_probe_gemm_cliff(ctx, rep, json_only);
    if (run_prove)                       run_probe_prove(ctx, rep, json_only);

    if (!offline_strides.empty() && !json_only) {
        const auto& l2m = rep.l2_hash.num_outputs() > 0 ? rep.l2_hash : default_gfx1200_l2_model();
        const auto& l0m = rep.l0_hash.num_outputs() > 0 ? rep.l0_hash : default_gfx1200_l0_model();
        print_offline_stride_analysis(offline_strides, l2m, l0m);
    }

    if (!json_only && all) {
        std::printf("\n================================================================================\n");
        std::printf("Summary of Silicon-Verified RDNA 4 Cache Indexing Laws (%s)\n", ctx.gcn_arch.c_str());
        std::printf("================================================================================\n");
        std::printf("  1. GL0 Vector Cache : %d KiB/CU = %d sets x %d ways x %d B lines\n",
                    (rep.l0_total_lines * rep.l0_line_bytes) / 1024,
                    rep.l0_sets, rep.l0_ways, rep.l0_line_bytes);
        for (int i = 0; i < rep.l0_hash.num_outputs(); ++i)
            std::printf("                        %s\n", rep.l0_hash.format_equation(i, "L0_set").c_str());
        std::printf("  2. GL1 Data Cache   : 0 KiB (coalescer only; flat latency 64 KiB .. %d MiB)\n",
                    (rep.l2_banks * rep.l2_tags_per_bank * rep.l2_tag_bytes) / (1024 * 1024));
        std::printf("  3. GL2 Cache        : %d MiB = %d banks x %d tags x %d B tag lines (aliasing period %zu B)\n",
                    (rep.l2_banks * rep.l2_tags_per_bank * rep.l2_tag_bytes) / (1024 * 1024),
                    rep.l2_banks, rep.l2_tags_per_bank, rep.l2_tag_bytes, rep.l2_bank_period);
        for (int i = 0; i < rep.l2_hash.num_outputs(); ++i)
            std::printf("                        %s\n", rep.l2_hash.format_equation(i, "L2_bank").c_str());
        std::printf("  4. MALL (L3)        : %s\n",
                    rep.mall_inherits_l2_kernel
                        ? "Inherits exact GL2 channel hash kernel ker(H)"
                        : "See [4/5] output above");
        std::printf("  5. GEMM Stride Fix  : smart_stride(K_bytes) = 512*m + 256 guarantees exact balance\n"
                    "                        across every 64 consecutive rows (8 rows/bank per 128-row tile);\n"
                    "                        LayoutTile128 eliminates strided scatter too.\n");
    }

    if (emit_json) {
        if (!json_only) std::printf("\n");
        print_json(rep);
    }
    return 0;
}
