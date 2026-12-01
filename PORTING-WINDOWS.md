# Windows / MSVC port

This fork adds a Windows build to `openset-llm`. The engine itself is unchanged:
the patches, the kernels and the model format are upstream's. What changed is the
toolchain layer that lets MSVC compile the 256-bit PTQ1_0 kernels, and the CPU
feature detection that made them silently disappear under `/arch:AVX2`.

Status: **builds and passes the kernel correctness test on Windows x64.**

```
llama-server.exe --version
  version: 0.2.0-dev (build 10777, commit e3de71522)
  built with MSVC 19.52.37029.0 for Windows AMD64

kernel_avx2.exe
  dot=vpmaddubsw cases=48 failures=0
```

## Why Haswell works without a new kernel

`kernels/ptq1-avx2.inc` was already written for CPUs *without* AVX-512: AVX2 +
FMA + F16C only, with AVX-VNNI used opportunistically. The trit decode avoids
`vpermb` and `vpmultishiftqb` entirely, using two `vpmulhuw` + two `vpmullw` +
one `vpackuswb` + two `vpshufb` per 64 trits, and `tests/kernel_avx2.c` checks it
exhaustively against a scalar reference. Haswell (AVX2 with FMA3, no AVX-512) is
exactly the target this file was designed for. No kernel work was needed — only
a way to make MSVC compile it.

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

## What the shim provides

`kernels/ptq1-msvc.h`:

| GCC/Linux construct | MSVC replacement | why it cannot be skipped |
| --- | --- | --- |
| `__FMA__`, `__F16C__` | defined when `__AVX2__` is | otherwise the fast path vanishes silently |
| `aligned_alloc` | `_aligned_malloc` | no CRT symbol at all (LNK2019) |
| `free` on aligned memory | `_aligned_free` | mixing them corrupts the heap (`0xC0000374`) |
| `pthread_mutex_t` | `SRWLOCK` | no pthread on Windows |
| `__atomic_*` builtins | plain accesses | x86-64 TSO: aligned loads/stores are already acquire/release |
| `__thread` | `__declspec(thread)` | MSVC has no `__thread` |
| trailing `__attribute__((aligned(N)))` | prefix `__declspec(align(N))` | MSVC rejects a trailing attribute: "expected '(' to follow" |
| `windows.h` `min`/`max` macros | `NOMINMAX` + `#undef` | breaks every `std::min`/`std::max` in `ops.cpp` |

None of these change kernel maths: same data layout, same instruction selection,
same accumulation order.

## Building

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

`port-msvc.py` is idempotent and preserves line endings (the checkout may be
CRLF or LF).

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

- **No throughput measurement yet.** The kernel test proves correctness, not
  speed. The expected shape on Haswell is the 256-bit path with 16 ymm registers
  rather than 32, so tiles are re-cut; what that costs against the AVX-512
  reference numbers (19.67 tok/s on 8 AVX-512 vCPUs) is unmeasured.
- **The AVX-512 paths are untested on Windows.** They compile only when
  `__AVX512F__`/`__AVX512BW__`/`__AVX512VNNI__` are set, which no MSVC
  `/arch:` flag provides, so a Windows build always takes the AVX2 family.
- **The MTP graft step is still bash.** `install.sh` downloads the base model,
  fetches `unsloth/Qwen3.8-27B-GGUF`'s MTP head and grafts it with `gguf-py`.
  That step needs a PowerShell equivalent before a Windows user can go from
  nothing to a served model with this repo alone.
- **Only `llama-server` was built.** `llama-cli`, `llama-bench` and the test
  suite were not exercised under MSVC.
