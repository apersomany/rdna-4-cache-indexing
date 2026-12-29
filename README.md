# RDNA 4 Cache Indexing — Exact Silicon Equations & Verifier

Why does a standard row-major BF16 GEMM on AMD RDNA 4 (`gfx1200` / RX 9060 XT) collapse to **26.5% of peak** at `K = 8192` (`16 KiB` row stride), even in AMD's own `hipBLASLt` — and why does `K = 14336` (`28 KiB`) or `K = 5120` (`10 KiB`) also drop sharply?

This minimal Nix flake (`rocmPackages.clr` only, zero Python/PyTorch dependencies) builds a single HIP C++17 probe targeting `gfx1200` and `gfx1201` that reverse-engineers and verifies the **exact** hardware cache geometry and $\mathbb{F}_2$ XOR hash functions directly on live silicon.

---

## The Short Answer (RX 9060 XT / `gfx1200`)

Earlier RDNA 4 GEMM stride sweeps (such as [neon-kernels](https://github.com/apersomany/neon-kernels)) hypothesized that RDNA 4's L0 and L2 caches used plain power-of-two bit-slicing without XOR hashing. Direct silicon probing shows something subtler — **both GL0 and GL2 actually use hardware XOR hashing**, and the `16 KiB` cliff comes from **where the GL2 bank hash stops**:

```text
GL0 Vector Cache  (32 KiB/CU = 8 sets x 32 ways x 128 B lines)
  L0_set[0]  = addr[7] ^ addr[15] ^ addr[19]
  L0_set[1]  = addr[8] ^ addr[13] ^ addr[17] ^ addr[22]
  L0_set[2]  = addr[9] ^ addr[12] ^ addr[14] ^ addr[16] ^ addr[18] ^ addr[21]

GL1 Data Cache    (0 KiB — request coalescer only; flat latency 40 KiB .. 4 MiB)

GL2 Cache         (4 MiB = 16 banks x 1024 tags x 256 B tag lines)
  L2_bank[0] = addr[8]  ^ addr[12]
  L2_bank[1] = addr[9]
  L2_bank[2] = addr[10] ^ addr[13]
  L2_bank[3] = addr[11] ^ addr[12]
  (Exact collision kernel ker(H) = {0, 0x1900, 0x2400, 0x3d00}; zero bits >= 14)

MALL / L3         (32 MiB Infinity Cache — inherits the exact GL2 bank kernel ker(H))
```

### Why `16 KiB` Is the Worst-Case Cliff (Not `4 KiB`)

1. **GL0 is well-hashed across `addr[22:7]`:** At a `16,384 B` row stride (`bit 14`), 128 consecutive rows still distribute cleanly across all **8 / 8** GL0 sets (`16` rows per set). GL0 is *not* what causes the `K = 8192` crash.
2. **GL2's 16-bank hash stops at `bit 13` (`8,192 B`):** Bits `14` and above never enter the L2 bank hash, making **`16,384 B` (`1 << 14`)** the exact bank-aliasing period — and MALL inherits the same kernel across the L2↔EA interface.
3. **Every large power-of-two factor in the row stride collapses L2 bank parallelism:**

| Row Width (`K_bytes`) | Active GL2 Banks (`+0`) | Isolated 128-Row Load `+0` | `+256 B` (`smart_stride`) | `LayoutTile128` |
|---|---:|---:|---:|---:|
| `16,384 B` (`K=8192` BF16) | **1 / 16** | `~191 GB/s` | `~856 GB/s` | **`~4,093 GB/s`** (`21.5×`) |
| `8,192 B` (`K=4096` BF16) | **2 / 16** | `~246 GB/s` | `~851 GB/s` | **`~4,382 GB/s`** (`17.8×`) |
| `28,672 B` (`K=14336` BF16) | **4 / 16** | `~421 GB/s` | `~911 GB/s` | **`~3,339 GB/s`** (`7.9×`) |
| `10,240 B` (`K=5120` BF16) | **8 / 16** | `~621 GB/s` | `~856 GB/s` | **`~4,635 GB/s`** (`7.5×`) |

---

## Practical Guidance for Kernel Authors

- **Best fix — `LayoutTile128`** (`[Rows/128, K_bytes/TILE_B, 128, TILE_B]`, `TILE_B = 64` for BF16 or `128` for INT8/FP8):
  Eliminates both GL2 bank aliasing and intra-wave strided scatter by turning 8-row scatters into contiguous `4 KiB` streams with `0%` extra VRAM (`~21×` faster than unpadded `16 KiB` row-major loads).
- **Row-major interop fix — `smart_stride(bytes) = ((bytes + 255) & ~511) + 256` (`512m + 256`):**
  Because any odd multiple $S = 256 s$ satisfies $\gcd(s, 64) = 1$, integer multiples $r \cdot S$ visit all 64 values of `addr[13:8]` bijectively over every **64 consecutive rows**. Since $H: \mathbb{F}_2^6 \to \mathbb{F}_2^4$ is surjective, every one of the 16 L2 banks provably receives **exactly 4 rows per 64 rows** (**exactly 8 rows per 128-row tile**).
  *(Subtle edge case: over shorter windows like 16 rows, integer carries can still pair up adjacent rows — for instance at `stride = 6400 B` = `0x1900`, row `0` and row `1` share a bank even though 64- and 128-row totals stay 100% balanced.)*

---

## What Is Provable — and What Isn't

Running `nix run . -- --prove` performs an exhaustive domain verification on live silicon without assuming linearity beforehand:

| Check (`--prove` on `gfx1200`) | Result | What It Proves |
|---|---:|---|
| **A. GL2 coset invariance** (`all 64 x 2` kernel basis vectors) | `128 / 128 PASS` | $\text{bank}(x) = \text{bank}(x \oplus k)$ for every $x \in \{0,1\}^6$ and $k \in \ker H$ |
| **B. GL2 coset separation** (`all C(16,2)` coset pairs) | `120 / 120 PASS` | All 16 cosets map to pairwise distinct banks |
| **C. GL2 `addr[20:14]` multi-bit invariance** (inside a `2 MiB` page) | `48 / 48 PASS` | No non-linear interactions among physical bits `[20:14]` |
| **D. GL0 all-8-set random `32/33` & `256` invariance** (`8 MiB` span) | `9 / 9 PASS` | Every one of the 8 sets fits `32` random lines (`132 cyc`), evicts at `33` (`~290 cyc`), and all `8 × 32 = 256` fit simultaneously (`132 cyc`) |

### Fundamental Limits of Black-Box Probing
1. **Bank/set numbering modulo $\text{GL}_r(\mathbb{F}_2)$:** Contention only observes equality (`same` vs. `different`), so the **partition / kernel $\ker H$** is 100% unique, while the specific 4-bit (GL2) or 3-bit (GL0) output labels are unique up to an invertible linear change of basis $H' = M H$. Exact physical bank IDs require per-instance `GL2C` hardware counters or RTL docs.
2. **Physical bits `>= 21` (`>= 2 MiB`):** Inside a `2 MiB` GPU hugepage, `VA[20:0] == PA[20:0]`. Above bit `20`, userspace `hipMalloc` does not guarantee physically contiguous pages — measuring `1.00×` on VA bits `21..27` is strong empirical evidence rather than a deterministic 48-bit PA proof.
3. **Intra-bank GL2 sets:** The probe proves `1024` tags/bank and `256 B` tag lines, not the intra-bank GL2 set-index matrix (which remains high-associativity / collision-free up to `N = 512` even at `1 MiB` stride).

---

## Quick Start

```bash
# Run all 5 live-silicon probes (hierarchy, GL0, GL2, MALL, GEMM cliff)
nix run .

# Run the full suite + exhaustive domain proof
nix run . -- --prove

# Run a single probe: hierarchy | l0 | l2 | mall | gemm | all
nix run . -- --probe l2

# Export machine-readable JSON (useful for comparing gfx1200 vs gfx1201)
nix run . -- --prove --json-only

# Offline 128-row stride analyzer (no GPU required)
nix run . -- --analyze-stride 6400,10240,16384,28672
```

### Portability (`gfx1201` / RX 9070 & 9070 XT)
No `gfx1200` masks are hardcoded in the live probes: GL0 uses minimal eviction-set shrinking (`320 → W+1`) to recover exact associativity and its full $\mathbb{F}_2$ matrix, and GL2 solves $\ker H$ dynamically from clock-invariant `clock64()` contention sweeps. Running `nix run . -- --prove` on Navi 48 (`gfx1201`, `32` L2 banks) automatically extracts Navi 48's exact equations.
