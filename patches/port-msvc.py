#!/usr/bin/env python3
"""port-msvc.py: apply the Windows/MSVC transformations the PTQ1_0 kernels need.

Runs in place on a llama.cpp checkout that already has kernels/* copied into
ggml/src/ggml-cpu/ and the openset patches applied. Idempotent: re-running
detects the marker and does nothing.

Line endings are preserved: the checkout may be CRLF (Windows git autocrlf) or
LF, and pattern matching happens on a normalised LF copy.

The transformations are textual and deliberate, not a regex sweep:

  1. include "ptq1-msvc.h" at the TOP of ptq1-common.h, before its #pragma once.
     Every kernel TU reaches ptq1-common.h first, so that single site makes the
     shim unconditionally available. This placement matters for correctness, not
     style: ptq1-avx2.inc gates its whole body on
     `#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)`, and MSVC
     defines only __AVX2__, so a shim included *anywhere inside* that gate never
     runs and the fast path silently disappears (a build that looks fine and
     falls back to the fork's slow kernel).
  2. trailing __attribute__((aligned(N))) / ((always_inline)) -> the prefix
     spellings PTQ1_ALIGN(N) / PTQ1_ALWAYS_INLINE. MSVC only accepts __declspec
     in prefix position; a trailing attribute gives "expected '(' to follow".
  3. free(X) of an aligned_alloc result -> ptq1_free_aligned(X), because
     aligned_alloc has no MSVC CRT symbol and _aligned_malloc must be matched
     with _aligned_free, not free.
  4. <pthread.h> / <sys/mman.h> / <unistd.h> guarded on Windows.
  5. __thread -> the THREAD_LOCAL macro (MSVC has no __thread).
"""
import pathlib
import sys

MARKER = "ptq1-msvc: ported"

EDITS = {}

# --- the shim must land before any feature gate ------------------------------
EDITS["ptq1-common.h"] = [
    ('#pragma once',
     '// ptq1-msvc: ported -- the toolchain shim goes before any feature gate.\n'
     '#include "ptq1-msvc.h"   // ptq1-msvc: ported\n'
     '#pragma once'),
]

# --- kernels -----------------------------------------------------------------
EDITS["ptq1-avx2.inc"] = [
    ('#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)',
     '// ptq1-msvc: the shim is already in via ptq1-common.h, which every TU includes\n'
     '// before this file. Defining __FMA__/__F16C__ there is what makes the gate below\n'
     '// true on MSVC.\n'
     '#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)'),
    ('#define PTQ1A_OK 1\n#include <immintrin.h>\n#include <pthread.h>',
     '#define PTQ1A_OK 1\n#include <immintrin.h>\n'
     '// ptq1-msvc: no real pthread.h on Windows. ggml-cpu.c already declares the\n'
     '// HANDLE-based pthread_t/pthread_create/pthread_join before this point, and\n'
     '// winpthreads would collide with them; the one mutex comes from SRWLOCK.\n'
     '#if !defined(_WIN32)\n#include <pthread.h>\n#endif'),
    ('static const uint8_t ptq1a_tab[2][32] __attribute__((aligned(32))) = {',
     'static const PTQ1_ALIGN(32) uint8_t ptq1a_tab[2][32] = {'),
    ('static inline __attribute__((always_inline)) void ptq1a_panel_np(',
     'static PTQ1_ALWAYS_INLINE void ptq1a_panel_np('),
    ('static inline __attribute__((always_inline)) void ptq1a_panel_nt(',
     'static PTQ1_ALWAYS_INLINE void ptq1a_panel_nt('),
    ('static inline __attribute__((always_inline)) void ptq1a_decode_chunk(',
     'static PTQ1_ALWAYS_INLINE void ptq1a_decode_chunk('),
    ('static inline __attribute__((always_inline)) void ptq1a_tile(',
     'static PTQ1_ALWAYS_INLINE void ptq1a_tile('),
    ('__m256i codes[2 * PTQ1A_KC * PTQ1A_SB * 10] __attribute__((aligned(64)));',
     'PTQ1_ALIGN(64) __m256i codes[2 * PTQ1A_KC * PTQ1A_SB * 10];'),
]

EDITS["ptq1-fast.inc"] = [
    ('#include <immintrin.h>\n#include <pthread.h>\n#include <time.h>\n#include <sys/mman.h>',
     '#include <immintrin.h>\n#include <time.h>\n'
     '#if !defined(_WIN32)\n#include <pthread.h>\n#include <sys/mman.h>\n#endif'),
]

EDITS["attn-fast.inc"] = [
    ('free(value->Q);   // Q is the first slice of the aligned allocation\n            free(value);',
     'ptq1_free_aligned(value->Q);   // Q is the first slice of the aligned allocation\n'
     '            ptq1_free_aligned(value);'),
    ('if (!w) { free(p); return NULL; }',
     'if (!w) { ptq1_free_aligned(p); return NULL; }'),
    ('#include <stdlib.h>\n#include <string.h>\n#include <math.h>',
     '#include "ptq1-msvc.h"   // ptq1-msvc: ported\n'
     '#include <stdlib.h>\n#include <string.h>\n#include <math.h>'),
]

# --- patch-generated code in the two patch targets ---------------------------
EDITS["ggml-cpu.c"] = [
    ('static inline __attribute__((always_inline)) void x2_panel2_nt(',
     'static PTQ1_ALWAYS_INLINE void x2_panel2_nt('),
    ('static __thread const struct ggml_cgraph * x2_cg_last; static __thread int x2_cg_last_i = 1 << 30, x2_cg_multi;',
     'static THREAD_LOCAL const struct ggml_cgraph * x2_cg_last;\n'
     'static THREAD_LOCAL int x2_cg_last_i = 1 << 30, x2_cg_multi;'),
]


def apply_edits(root: pathlib.Path) -> tuple:
    changed, warned = 0, 0
    for name, pairs in EDITS.items():
        p = root / name
        if not p.exists():
            print(f"  MISSING  {name}")
            continue
        raw = p.read_bytes().decode("utf-8")
        if MARKER in raw:
            print(f"  skip     {name} (already ported)")
            continue
        crlf = "\r\n" in raw
        text = raw.replace("\r\n", "\n")
        orig = text
        for old, new in pairs:
            if old not in text:
                print(f"  WARN     {name}: pattern not found -> {old.splitlines()[0][:70]}")
                warned += 1
                continue
            text = text.replace(old, new, 1)
        if text != orig:
            out = text.replace("\n", "\r\n") if crlf else text
            p.write_bytes(out.encode("utf-8"))
            print(f"  ok       {name}  (eol={'CRLF' if crlf else 'LF'})")
            changed += 1
    return changed, warned


def patch_ggml_cpu_thread_local(root: pathlib.Path) -> None:
    """ggml-cpu.c uses __thread in patch-generated code, before the kernel headers.

    Define THREAD_LOCAL next to GGML_CACHE_ALIGN, which sits at the top of the file.
    """
    p = root / "ggml-cpu.c"
    raw = p.read_bytes().decode("utf-8")
    if "THREAD_LOCAL" in raw:
        print("  skip     THREAD_LOCAL (already defined)")
        return
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    anchor = ("#if defined(__clang__) || defined(__GNUC__)\n"
              "#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))\n"
              "#endif")
    add = anchor + ("\n\n"
                    "// ptq1-msvc: MSVC has no __thread; GCC/Clang have no __declspec(thread).\n"
                    "#if defined(_MSC_VER)\n"
                    "#define THREAD_LOCAL __declspec(thread)\n"
                    "#else\n"
                    "#define THREAD_LOCAL __thread\n"
                    "#endif")
    if anchor not in text:
        print("  WARN     ggml-cpu.c: GGML_CACHE_ALIGN anchor not found")
        return
    text = text.replace(anchor, add, 1)
    out = text.replace("\n", "\r\n") if crlf else text
    p.write_bytes(out.encode("utf-8"))
    print("  ok       ggml-cpu.c THREAD_LOCAL defined")


def main() -> int:
    root = pathlib.Path(sys.argv[1]) / "ggml" / "src" / "ggml-cpu"
    if not root.is_dir():
        print(f"not a llama.cpp ggml-cpu dir: {root}")
        return 2
    print(f"porting {root}")
    patch_ggml_cpu_thread_local(root)
    changed, warned = apply_edits(root)
    print(f"{changed} file(s) changed, {warned} pattern warning(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
