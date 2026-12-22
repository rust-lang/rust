# `sigmalloc`

Pure-Rust `#![no_std]` memory allocator for `rustc` and LLVM on 64-bit Linux (`x86_64` and `aarch64`), with `libc` as its sole dependency.
When linked into `rustc`, it exports the 16 C allocator symbols via `-Wl,--export-dynamic-symbol=...` so ELF dynamic interposition routes `librustc_driver.so`, `libLLVM.so`, and loaded dylibs to one unified heap.

## Architecture

1. **TLS `tbin` pointer stacks & 2-line `SIZE_LUT`:**
   - 44 cached small classes (`<= 8,448 B`) each keep a 512 B pointer stack (62 slots) in a shared 4 KiB-backed staggered pool (`TBIN_SLOT_BYTES = 23,040 B`, odd-phase L1d rotation across threads).
   - `malloc` (12-insn `<= 256 B` fast path; 23 insns / 98 B total) and `free` (105 B, frameless) never touch the freed user object.
   - Every size class `> 256 B` is 64-byte aligned. That shrinks `SIZE_LUT` (`257..=8,448 B`) to an aligned 128 B table (exactly two 64 B cache lines) and lets `GlobalAlloc` serve `align <= 64 && size > 256` on the fast paths.
2. **Sharded out-of-band bitmap slabs & shrink-aware `realloc`:**
   - 32 thread pools × 52 size classes (`16 B..48 KiB`), with `(48 KiB, 2 MiB]` spans routed through the medium arena for zero-bitmap allocation and in-place growth.
   - Out-of-band 64 B `Slab` descriptors, lock-free atomic remote frees, O(1) `CLASS_PARTIAL_SHARDS` bitmask, FIFO `partial_tail` re-entry, and lock-free `used == 0` retirement election (followed by locked pool unlink and segment free).
   - Batched slab return uses direct SSE2 `movmskps` on `x86_64` and portable `Simd<u32, 16>` on `aarch64`; `realloc` retains shrink slack only for `< 128 B` or `> 50%` utilization (page-rounded for large mappings, and retains the valid old block on shrinking OOM).
3. **Adaptive 4 KiB / 2 MiB THP segment arena (`Med4K` + `SlabThp`):**
   - Reserves up to 64 GiB of 2 MiB-aligned `PROT_NONE` space (stepping down under tight `RLIMIT_AS`), commits incrementally in `8/32`-segment steps, slices each segment into `64 × 32 KiB` slices, and indexes free runs with exact longest-free-run `FillBins`.
   - Keeps startup segments (`< 6` slab segs, or `< 3` when dense) on 4 KiB pages, collapses up to 6 full startup segments (skipping segment 0) once live slabs reach 256 MiB, and collapses `all_slabs[0..2M]` at 512 MiB.
   - On 4 KiB-page kernels where sysfs THP/mTHP is set to `[always]`, 4K-policy spans opt out via `MADV_NOHUGEPAGE`; on non-4 KiB base-page kernels (such as 64 KiB `aarch64`), 2 MiB `MADV_HUGEPAGE`/`MADV_COLLAPSE` is disabled.
   - Sparse zeroed allocations (`> 8,448 B`, `<= 2 MiB`) use dedicated 4 KiB `Med4K` segments that prefer virgin slices (skipping `memset` and untouched faults), while dense doubling tiers (`>= 96 KiB`) and heavy-build (`>= 80` slab segs) `<= 64 KiB` zeroed allocations promote to 2 MiB THP.
   - Empty segments are deferred on `free` (avoiding `MADV_DONTNEED` during teardown) and drained on segment/large allocation against 2:1 weighted `peak_rss_units = 2*THP + 4K` and slack caps (`empty_thp <= 2` below 128 MiB / `<= 4` above, `dirty_empty_4k <= 16`). `malloc_trim` purges cached empty segments on demand (returning `1` only when at least one `MADV_DONTNEED` succeeds).
4. **Large allocations (`> 2 MiB`, or `align > 32 KiB` except exact `align == 2 MiB && size <= 2 MiB`):**
   - Served via direct `mmap`/`munmap` tracked in an open-addressed tombstone-sweeping table (`ThpPolicy::Normal` for zeroed mappings, `ThpPolicy::Hugepage` for non-zeroed mappings, draining deferred arena slack after mapping/registering THP allocations before returning to the caller).

```text
Virtual arena & out-of-band metadata:
  [ slice_class: 2 MiB ] [ arena data: up to 64 GiB (2 MiB aligned, per-segment 4K / THP) ]
   ^ arena_base - 2 MiB   ^ arena_base
   free(ptr) class lookup: slice_class[(ptr - arena_base) >> 15]
  Separate mmaps: all_slabs (64 B/slice), out-of-band bitmaps (>128-slot classes),
                  slice offsets (4 KiB), and segment metadata.
```

## Benchmarks (v7 baseline corpus)

Measured on `sigmalloc` v7 (AMD Ryzen 9 7950X, Linux 7.3.6, THP `madvise`, `mTHP = never`, `rustc 1.100.1` / LLVM 23.1.5, baseline `-C target-cpu=x86-64` SSE2, no PGO/BOLT, medians of 3 rotated interleaved reps, 100.00% Zen 4 PMU; v7.1/v7.2 spot-checked on `cargo/opt`, `syn/opt`, `stm32f4/check`, `many-assoc-items/check` at `-9.7%..-16.6%` wall).

| Suite | Baseline | Wall | Cycles | Instructions | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| 93-unit `rustc-perf` (geomean) | `stock dist (4K)` | **-11.5%** (`93/93`) | **-12.8%** (`93/93`) | **-7.1%** (`-4.0% :u`) | **+1.6%** |
| | `jemalloc + THP` | **-1.7%** (`85/93`) | **-2.8%** (`90/93`) | **-3.6%** (`-4.0% :u`) | **-15.2%** (`93/93`) |
| 31 `opt` release crates (geomean) | `stock dist (4K)` | **-10.4%** | **-10.4%** | **-5.9%** (`-3.5% :u`) | **-1.0%** |
| | `jemalloc + THP` | **-1.8%** (`30/31`) | **-2.8%** (`31/31`) | **-3.4%** (`31/31`) | **-18.5%** (`31/31`) |
| `rustc -j32` self-build, 303 crates (cgroup `memory.peak`) | `stock dist (4K)` | **-8.6%** | **-7.1%** | **-4.4%** | **-7.1%** (-381 MiB cgroup; -5.8% child) |
| | `jemalloc + THP` | **-4.0%** | **-5.1%** | **-3.5%** | **-20.1%** (-1,253 MiB cgroup; -11.1% child) |
| `zed-editor` (148K LOC `opt+dbg`) | `stock dist (4K)` | **-8.8%** | **-8.9%** | **-4.2%** | **-9.4%** (-292 MiB) |
| | `jemalloc + THP` | **-2.6%** | **-2.6%** | **-2.6%** | **-12.0%** (-385 MiB) |
| `bevy_ecs/opt (-Zthreads=8)` | `stock dist (4K)` | **-13.9%** | **-10.5%** | **-4.9%** | **-0.4%** (-221 MiB vs THP) |
| `aws_sdk_ec2/opt` (11.2 GiB) | `stock dist (4K)` | **-6.0%** | **-0.9%** | **-2.3%** | **-1.8%** (-202 MiB; -498 MiB vs THP) |
| `datafusion/opt` | `stock dist (4K)` | **-5.7%** | **-5.8%** | **-3.6%** | **-18.5%** (-276 MiB; -394 MiB vs THP) |
| `datafusion_optimizer/opt` | `stock dist (4K)` | **-8.1%** | **-5.9%** | **-4.1%** | **-26.9%** (-311 MiB; -424 MiB vs THP) |
| `polars-core/opt` | `stock dist (4K)` | -8.1% | -6.3% | — | **-25.0%** (-646 MiB) |
| `cargo/opt` | `stock dist (4K)` | -9.2% | -6.5% | — | **-10.7%** (-312 MiB) |
| `rustc_borrowck` | `stock dist (4K)` | **-10.2%** | **-7.4%** | **-3.9%** | **-16.0%** (-251 MiB) |
| `rustc_middle` | `stock dist (4K)` | **-11.4%** | **-8.4%** | **-4.6%** | +3.5% (-152 MiB vs THP) |

## Known limits

- **Single-threaded `check` RSS vs 4K `jemalloc`:** Overall 93-unit peak RSS is `+1.55%` vs 4K `dist` (max single unit `+7.12%` / `+10.7 MiB` on `many-assoc-items/check`) while beating `jemalloc + THP` on `93/93` units (`-15.2%` geomean). Single-threaded `check` crates average `+3.63%` from untouched tails inside active 2 MiB THP segments.
- **Idle retention & repeated phase churn:** Empty segments remain cached after `free` until the next segment/large allocation or an explicit `malloc_trim(0)` call. Workloads that repeatedly allocate and free hundreds of megabytes in phases will pay allocation-time `MADV_DONTNEED` + refault once empty segments exceed the slack caps (`2..4` THP, `16` 4K).
- **Platform scope:** 64-bit Linux (`x86_64` and `aarch64`) only.
- **Unstable features:** Requires `explicit_tail_calls`, `rust_cold_cc`, `fn_align`, `thread_local`, `hint_prefetch`, `likely_unlikely`, `sync_unsafe_cell`, and (non-`x86_64`) `portable_simd`.
- **Hardware coverage:** Local numbers come from one Zen 4 host without PGO or BOLT (static `llvm-mca` confirms balanced port throughput on Skylake and Ice Lake Xeon); upstream `perf.rust-lang.org` runs (Zen 4 with 16 MiB L3, PGO, and BOLT) and separate Intel / `aarch64` runs are needed for full coverage.

## Testing

```bash
RUSTC_BOOTSTRAP=1 cargo test --manifest-path sigmalloc/Cargo.toml --features c-api --release -- --test-threads=1
```
