# Windows port (MSVC and MinGW)

This fork adds a Windows build to `openset-llm`. The engine itself is unchanged:
the patches, the kernels and the model format are upstream's. What changed is the
toolchain layer that lets a Windows compiler compile the 256-bit PTQ1_0 kernels,
and the CPU feature detection that made them silently disappear under
`/arch:AVX2`.

Status: **builds and runs on Windows x64 with both MSVC and GCC, with measured
Haswell throughput.**

```
MSVC 19.44.35230 / msvc build
  llama-bench: pp512 5.69 t/s   tg128 2.26 t/s    (i5-4590S, 4 threads, median of 3)

GCC 16.2.0 / mingw build
  llama-bench: pp512 5.50 t/s   tg128 2.54 t/s    (i5-4590S, 4 threads, median of 3)
```

Both numbers are from real Haswell hardware, not a VM. Prefill on this box is
bimodal with a 29% run-to-run spread, so treat the pp512 figures as a band rather
than a value, and treat the paltry-looking absolute rate as a memory-bandwidth
limit (DDR3-1600 dual channel), not as a kernel problem. See *Measured throughput*
below for the noise floor, the A/B that proves the 256-bit path is the one
running, and why decode has almost no headroom left here.

## Why Haswell works without a new kernel

`kernels/ptq1-avx2.inc` was already written for CPUs *without* AVX-512: AVX2 +
FMA + F16C only, with AVX-VNNI used opportunistically. The trit decode avoids
`vpermb` and `vpmultishiftqb` entirely, using two `vpmulhuw` + two `vpmullw` +
one `vpackuswb` + two `vpshufb` per 64 trits, and `tests/kernel_avx2.c` checks it
exhaustively against a scalar reference.

The kernel is also already designed for 16 ymm registers, not 32:
`#define PTQ1A_NT 4` with the comment *"2 panels x NT int accumulators + 2 codes
+ 1 bcast + 2 dxv <= 16 ymm"*, and *"Paths (16 ymm registers, not 32, so the
tiles are re-cut)"*. Haswell has exactly 16 ymm registers. No kernel work was
needed — only a way to make a Windows compiler compile it.

## The trap: the fast path was silently off

The kernel gates itself:

```c
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
```

MSVC defines `__AVX2__` under `/arch:AVX2` but **not** `__FMA__` or `__F16C__` —
those are GCC/Clang feature macros. ggml's CMake sets its own `GGML_FMA` and
`GGML_F16C`, which these kernels never test. So the gate was false, the whole
AVX2 body was skipped, and the build still succeeded: a binary that looks correct
and quietly runs the fork's much slower reference kernel.

The intrinsics themselves are fine. `_mm256_fmadd_ps` and `_mm_cvtps_ph` compile
under `/arch:AVX2` without any extra flag; only the preprocessor test fails.

The shim defines `__FMA__` / `__F16C__` **only when `__AVX2__` is set**, so an
SSE-only build still cannot reach FMA code. It must be included *before* the
gate, which is why `ptq1-common.h` includes it above its own `#pragma once`:
every kernel translation unit reaches that header first.

Proof that the fix took effect: after moving the shim earlier, the build
*breaks* on `ptq1-avx2.inc: cannot open pthread.h`. That failure is the
evidence — the AVX2 branch had started compiling.

This trap is not MSVC-specific in consequence: any build where the macros are
missing silently loses the fast path, and the only cheap way to notice is a
timing A/B against `GGML_PTQ1_FAST=0` (see *Measured throughput*).

## What the shim provides

`kernels/ptq1-msvc.h` — the Windows block is guarded on `_WIN32`, not
`_MSC_VER`, because both toolchains need it:

| GCC/Linux construct | Windows replacement | why it cannot be skipped |
| --- | --- | --- |
| `__FMA__`, `__F16C__` (MSVC only) | defined when `__AVX2__` is | otherwise the fast path vanishes silently |
| `aligned_alloc` | `_aligned_malloc` | no such symbol on either toolchain (LNK2019 / implicit declaration) |
| `free` on aligned memory | `_aligned_free` | mixing them corrupts the heap (`0xC0000374`) |
| `pthread_mutex_t` | `SRWLOCK` | see the next section: no pthread header on Windows |
| `__atomic_*` builtins (MSVC only) | plain accesses | x86-64 TSO: aligned loads/stores are already acquire/release |
| `__thread` (MSVC only) | `__declspec(thread)` | MSVC has no `__thread` |
| trailing `__attribute__((aligned(N)))` (MSVC only) | prefix `__declspec(align(N))` | MSVC rejects a trailing attribute: "expected '(' to follow" |
| `windows.h` `min`/`max` macros | `NOMINMAX` + `#undef` | breaks every `std::min`/`std::max` in `ops.cpp` |

The atomics and `__thread` rows are MSVC-only on purpose: mingw's GCC has both
natively and redefining `__thread` there would be wrong.

None of these change kernel maths: same data layout, same instruction selection,
same accumulation order.

## The MinGW trap: `ggml-cpu.c` already declares pthreads

The first version of this port was MSVC-only and guarded every shim on
`_MSC_VER`, including the `#include <pthread.h>` lines in the kernel `.inc`
files. A mingw-w64 build then failed with:

```
error: conflicting types for 'pthread_t'; have 'uintptr_t' {aka 'long long unsigned int'}
error: conflicting types for 'pthread_create'; have 'int(int *, const pthread_attr_t *, void * (*)(void *), void *)'
error: conflicting types for 'pthread_join'; have 'int(int,  void **)'
error: implicit declaration of function 'aligned_alloc'
```

The cause is not "mingw lacks pthreads" — winpthreads exists. It is that
`ggml-cpu.c:101` has its own `#if defined(_WIN32)` block that *deliberately*
declares `pthread_t` as a `HANDLE`, `thread_ret_t` as `DWORD`, and
`pthread_create` / `pthread_join` / `sched_yield` itself, so that no pthread
library is needed at all. The kernel `.inc` files then included the real
`<pthread.h>` on top of those declarations, and GCC rejected both sides as
conflicting types.

So the include must not happen on Windows **for either toolchain**. The guard is
`!defined(_WIN32)`, not `!defined(_MSC_VER)`. The one mutex PTQ1 needs is not
something ggml provides, which is why the shim supplies SRWLOCK there.

`aligned_alloc` needed the same widening: this mingw-w64 UCRT does not declare it
even with `-std=gnu11`, because ggml compiles with `-D_XOPEN_SOURCE=600` and that
hides the C11 declaration. Both toolchains now route through
`ptq1_win_aligned_alloc` / `ptq1_win_aligned_free`, which keeps the C11
`(align, size)` argument order the kernels call — `_aligned_malloc` is
`(size, align)` and swapping them silently misaligns every panel.

## Building

### MSVC

Requires Visual Studio 2022 or newer with the C++ x64 workload, CMake, Ninja,
Python 3, and a git checkout of `PrismML-Eng/llama.cpp` at the pinned commit.

```powershell
# 1. the engine fork, pinned
git clone https://github.com/PrismML-Eng/llama.cpp
git -C llama.cpp checkout e3de715222b2667c54a267441159a5729f11155e

# 2. kernels, then the ten patches
Copy-Item kernels\*.inc, kernels\*.h llama.cpp\ggml\src\ggml-cpu\
Get-ChildItem patches\0*.patch | Sort-Object Name |
    ForEach-Object { git -C llama.cpp apply $_.FullName }

# 3. the Windows toolchain layer
python patches\port-msvc.py llama.cpp

# 4. configure and build inside the VS environment
cmake -S llama.cpp -B llama.cpp\build-msvc -G Ninja -DCMAKE_BUILD_TYPE=Release `
      -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build llama.cpp\build-msvc --target llama-server -j
```

`LLAMA_OPENSSL=OFF` is required with a stock OpenSSL 3.x install: llama.cpp's
bundled httplib references `X509_STORE_get1_objects`, which the shipped
`libcrypto64MD.lib` does not export even though the runtime DLL contains it.
That is a third-party packaging mismatch, unrelated to the port; disabling HTTPS
in the server is the cheapest way past it.

### MinGW (GCC, no Visual Studio needed)

Any mingw-w64 GCC 13+ with CMake and Ninja. On MSYS2 that is
`pacman -S mingw-w64-ucrt-x86_64-gcc cmake ninja`; it installs into its own
prefix and needs no administrator rights.

```bash
export MSYSTEM=UCRT64
export PATH=/ucrt64/bin:/usr/bin:$PATH

cd llama.cpp
# patches + kernels + port-msvc.py exactly as above, then:
cmake -S . -B build-gcc -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DCMAKE_C_COMPILER=/c/tools/msys64/ucrt64/bin/gcc.exe \
  -DCMAKE_CXX_COMPILER=/c/tools/msys64/ucrt64/bin/g++.exe
cmake --build build-gcc --target llama-bench -j
```

`port-msvc.py` runs for MinGW too — it is the Windows toolchain layer, not an
MSVC-specific edit. Its name is historical. `-DLLAMA_BUILD_SERVER=OFF` avoids the
UI asset step, which downloads `dist.tar.gz` from Hugging Face and fails on hosts
that cannot reach it; drop it only if you want the web UI.

`port-msvc.py` is idempotent and preserves line endings (the checkout may be
CRLF or LF).

## Measured throughput

Hardware: `cerberus`, Intel i5-4590S (Haswell, 4C/4T, AVX2 + FMA3, **no
AVX-512**), 15.9 GiB RAM, Windows 10 22H2 19045. Model:
`Ternary-Bonsai-2-27B-PTQ1_0.gguf`, 5.53 GiB, 26.90 B params.

### Read this before the numbers: the noise floor on this box is large

Eight runs of an **identical** configuration (`-p 128 -n 32 -r 5`, 4 threads),
interleaved on an otherwise idle machine:

| | min | max | spread | sd | CV |
| --- | --- | --- | --- | --- | --- |
| pp128 | 4.91 | 6.33 | **29%** | ±0.48 | 8.5% |
| tg32 | 2.38 | 2.65 | 11% | ±0.09 | 3.6% |

```
run1 5.43  run3 5.30  run5 4.91  run7 6.16
run2 5.35  run4 6.33  run6 5.57  run8 5.95
```

Two clusters are visible (≈5.35 and ≈6.15), so prefill is bimodal — most likely
two memory/clock states, not a property of the code. **Consequence: any prefill
difference below ~25% measured in a single run on this machine is not a result.**
Decode is tighter but still needs repeats for anything under ~10%.

An earlier draft of this document claimed "MSVC ~9% faster on prefill, GCC ~15%
faster on decode" from one run each. Both figures are inside the noise above and
have been withdrawn: they were not measuring the toolchain.

### Both toolchains, same machine (repeated, medians)

`llama-bench -p 512 -n 128 -r 5`, 4 threads, 3 runs each, interleaved to spread
the drift across both builds, median of each:

| toolchain | pp512 | tg128 |
| --- | --- | --- |
| GCC 16.2.0 (MinGW, `-march=haswell`) | 5.50 t/s | **2.54 t/s** |
| MSVC 19.44.35230 (`/arch=AVX2`) | **5.69 t/s** | 2.26 t/s |

Raw: GCC `5.50 / 5.15 / 5.63` and `2.49 / 2.66 / 2.54`; MSVC
`5.69 / 5.69 / 5.69` and `2.23 / 2.29 / 2.26`.

Prefill: the medians differ by 3.3% (MSVC ahead), well inside the 29% noise
floor above — **no conclusion**. Note MSVC's prefill was suspiciously repeatable
(`5.69` three times) while GCC moved over a 9% band, so this is a statement about
which run happened to land where, not about code generation.

Decode: GCC's median is **12.4% ahead**, and unlike prefill this holds per-run —
every GCC run beat every MSVC run (min 2.49 vs max 2.29), which clears the 3.6%
noise floor. That ordering is real on this machine. It is still one machine and
one compiler pair, so it is not a general toolchain claim.

### The A/B that proves the fast path is running

This is the only comparison here whose gap clears the noise floor by an order of
magnitude. `llama-bench -p 128 -n 32 -r 3`, 4 threads, against the fork's own
scalar kernel via `GGML_PTQ1_FAST=0`:

| build | mode | pp128 | tg32 | prefill | decode |
| --- | --- | --- | --- | --- | --- |
| GCC | AVX2 | 5.68 | 2.67 | — | — |
| GCC | scalar | 0.97 | 0.85 | **5.9x** | **3.1x** |
| MSVC | AVX2 | 6.25 | 2.28 | — | — |
| MSVC | scalar | 0.91 | 0.83 | **6.9x** | **2.7x** |

A ~3x decode and ~6x prefill gap is not noise: it is the difference between the
256-bit kernel and the reference. Run this A/B after any change to the shim, the
gate, or the compiler flags — a silent regression here produces a build that
looks fine and runs at a third of the speed.

Checking the margin properly, by pairing the worst fast-path run against the best
scalar run at the extremes of the noise:

| comparison | worst-case ratio |
| --- | --- |
| decode, GCC | 2.9x |
| decode, MSVC | 2.7x |
| prefill, GCC | 5.1x |
| prefill, MSVC | 6.3x |

Even the smallest of those, 2.7x, is an order of magnitude outside 29% noise. The
individual rates in the table do carry the noise; the conclusion does not.

### Thread scaling (GCC build)

`llama-bench -p 512 -n 128 -r 5`, single run per row except 4 threads, which is
the median of the three interleaved runs above:

| threads | pp512 | tg128 |
| --- | --- | --- |
| 2 | 3.46 | 1.62 |
| 4 | 5.50 | 2.54 |

The 2-thread row is one run and therefore subject to the noise floor; treat it as
indicative of the shape, not a value. The shape itself is clear and survives the
noise: 2x threads buys well under 2x throughput, which is the memory-bound
signature below.

### Why decode cannot go much faster on this hardware

Decode reads essentially the whole model per token, so its ceiling is memory
bandwidth. This machine's memory was read from SMBIOS rather than assumed: both
DIMM slots populated, both sticks rated **and configured at DDR3-1600**, i.e.
dual-channel — a 25.6 GB/s theoretical peak, ~15.4-17.9 GB/s in practice at
60-70% efficiency.

| threads | tok/s | implied read bandwidth |
| --- | --- | --- |
| 2 | 1.62 | 9.6 GB/s |
| 4 (GCC) | 2.54 | 15.1 GB/s |
| 4 (MSVC) | 2.26 | 13.4 GB/s |

At 4 threads the kernel is already moving ~15 GB/s, i.e. it is sitting at the
top of the practically reachable DDR3-1600 range. **Haswell decode here is
memory-bound, not compute-bound**: a better kernel cannot add much, because the
bytes have to arrive first. This is also why the AVX2-vs-scalar gain on decode
(3.1x) is smaller than on prefill (5.9x) — prefill amortises the same bytes over
32 tokens.

The bandwidth reading also explains the GCC/MSVC decode gap: 15.1 vs 13.4 GB/s is
the same story seen from the memory side, not a vectorisation difference. Both
builds run the same kernel; the faster one simply streams the weights closer to
the wall. The headroom left on this box is on the order of 0-15%, not multiples.

This is the first measurement of this kernel family on real Haswell rather than
a VM with AVX-512 masked off, and it says the answer to "how much faster can it
get" is: on this box, on decode, very little.

Reference scale: upstream measured 19.67 tok/s on 8 AVX-512 vCPUs. That is 8
cores with 4x the vector width and, on a modern platform, several times this
machine's memory bandwidth. Four Haswell cores landing at ~2.5 tok/s is the
expected shape, not a defect.

### Knobs that do nothing on this build, and why

The engine exposes `GGML_PTQ1_FL128`, `GGML_PTQ1_K4` and `GGML_PTQ1_THP` for the
AVX-512 path. On Haswell `ptq1-panel.inc` is compiled out entirely — the whole
file is behind `__AVX512F__ && __AVX512BW__ && __AVX512VNNI__`
(`ptq1-fast.inc:24`), and without it those variables are never read. A sweep of
`FL128=0/1` and `K4=0/1` produced numbers that fell inside the noise floor, as
the compile-time reasoning predicts; that sweep also ran while a leftover
`llama-bench` process was still executing, so its values are discarded rather
than cited.

The same applies to `GGML_PTQ1_FAST=1..7` on a build without AVX-512: the
dispatch at `ptq1-fast.inc:372` takes the `#else` branch and calls
`ptq1a_mul_mat` directly, never consulting `ptq1f_mode()`. **All modes 1-7 run
the same code here.** A sweep of them appeared to show a spread
(pp128 5.30-6.99, tg32 2.21-2.70) — that spread is the noise floor in the table
above, not the modes, and that sweep was contaminated by the same stray process.
They are not tuning knobs on this hardware; treat them as AVX-512-only.

What *is* live on Haswell, from `ptq1-avx2.inc`: `PTQ1A_NT`, `PTQ1A_KC`,
`PTQ1A_MB`, `PTQ1A_PF`, `PTQ1A_NP` (compile-time), and
`GGML_PTQ1_AVX2_SMALLM` (runtime, tokens per call up to which the in-register
kernel runs, default 8).

## Verifying

`tests/kernel_avx2.c` compares every AVX2 path against a scalar reference, bit
for bit: the 16-bit word decode over all 59,049 values, the activation
quantizer against the scalar Q8_0 one, and the M = 1, M = 2..8 and M > 8 kernels
across six shapes and eight token counts.

```powershell
# compile the test against the ported headers, then run it
cl /nologo /O2 /arch:AVX2 /I llama.cpp\ggml\src\ggml-cpu `
   tests\kernel_avx2.c /Fe:kernel_avx2.exe
.\kernel_avx2.exe
```

Expected: `dot=vpmaddubsw cases=48 failures=0`.

The test is not vacuous. Corrupting one entry of the `v % 3` shuffle table makes
it report 222 failures, so a green run really does mean the kernels agree with
the reference.

Two edits were needed in the test itself for MSVC:

- `_cvtsh_ss` / `_cvtss_sh` are not declared by MSVC (only the vector forms
  `_mm_cvtph_ps` / `_mm_cvtps_ph` exist), so the fp16 conversions go through the
  vector intrinsics on one lane.
- `aligned_alloc` results are released with `ptq1_free_aligned`, not `free` —
  on Windows they came from `_aligned_malloc`.

## What is not done

- **`llama-server` on MinGW.** Only `llama-bench` was built there; the server
  target pulls the UI asset download. `llama-server` builds under MSVC.
- **The AVX-512 paths are untested on Windows.** They compile only when
  `__AVX512F__`/`__AVX512BW__`/`__AVX512VNNI__` are set, which no MSVC
  `/arch:` flag provides, so a Windows build always takes the AVX2 family.
- **The MTP graft step is still bash.** `install.sh` downloads the base model,
  fetches `unsloth/Qwen3.8-27B-GGUF`'s MTP head and grafts it with `gguf-py`.
  That step needs a PowerShell equivalent before a Windows user can go from
  nothing to a served model with this repo alone.
- **No Windows ARM64 or 32-bit build** was attempted.
