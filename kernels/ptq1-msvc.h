// ptq1-msvc.h: the MSVC/Windows shims for the PTQ1_0 CPU kernels.
//
// The kernels were written for GCC/Clang on Linux. Four things do not exist in
// the MSVC toolchain or under the /arch: flags ggml passes:
//
//  1. __FMA__ / __F16C__ are GCC preprocessor macros. MSVC defines only __AVX2__
//     under /arch:AVX2, so the kernel gate `#if defined(__AVX2__) && defined(__FMA__)
//     && defined(__F16C__)` would be false and every fast path would silently
//     disappear. The intrinsics themselves (_mm256_fmadd_ps, _mm_cvtps_ph) ARE
//     available once __AVX2__ is set; only the feature macro is missing. We set
//     them here, but only when AVX2 is actually on, so an SSE-only build still
//     cannot reach FMA code.
//  2. aligned_alloc() has no MSVC CRT symbol at all (LNK2019). The Windows
//     equivalent is _aligned_malloc/_aligned_free, which are NOT interchangeable
//     with malloc/free: a pointer from one must not be released by the other.
//     _aligned_malloc takes (size, alignment) -- the reverse of aligned_alloc.
//  3. pthread_mutex_t does not exist. The kernels use exactly one mutex, to guard
//     a linked-list head against concurrent first-use repack, so SRWLOCK is the
//     correct Windows primitive (fast, non-recursive, no init call needed).
//  4. The GCC __atomic_* builtins and __thread storage specifier do not exist.
//     Every atomic use here is a pointer/int load-store-add on x86-64, where the
//     hardware memory model already gives acquire/release for aligned plain
//     accesses, so mapping them to plain accesses is correct on this target.
//
// Nothing here changes kernel maths: same data layout, same instruction
// selection, same accumulation order. It is strictly a toolchain layer.
#pragma once

// ---------------------------------------------------------------- alignment --
// These are written PREFIX-position in the kernel sources. GCC accepts an
// attribute before the declaration specifiers and MSVC only accepts __declspec
// there, so one spelling works for both. A trailing attribute (how the original
// sources wrote it) is rejected by MSVC with "expected '(' to follow" followed
// by a cascade of syntax errors, which is why the port edits the call sites
// rather than trying to redefine __attribute__.
#if defined(_MSC_VER)
#  define PTQ1_ALIGN(N) __declspec(align(N))
#else
#  define PTQ1_ALIGN(N) __attribute__((aligned(N)))
#endif

// ------------------------------------------------------ always_inline -------
// MSVC has no equivalent spelling and does not need one: `static inline` in C,
// or `__forceinline` in C++. The kernels are C++ (included into ops.cpp) and C
// (included into ggml-cpu.c), so __forceinline is the portable choice there and
// an empty macro under GCC (which keeps its own always_inline via -O3 heuristics).
#if defined(_MSC_VER)
#  define PTQ1_ALWAYS_INLINE __forceinline
#else
#  define PTQ1_ALWAYS_INLINE __attribute__((always_inline)) inline
#endif

#if defined(_MSC_VER)

#include <stdlib.h>
#include <stdint.h>
// NOMINMAX is mandatory, not cosmetic: windows.h defines `min`/`max` as macros,
// which breaks every std::min / std::max in the C++ translation units that reach
// these kernels (ops.cpp) with "illegal token on right side of '::'".
#ifndef NOMINMAX
#  define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
// NOMINMAX below only stops windows.h from *defining* the macros. If windows.h
// was already pulled in earlier by another header, they exist regardless, so
// undefine them unconditionally: every std::min/std::max in the C++ translation
// units that reach these kernels (ops.cpp) breaks otherwise.
#ifdef min
#  undef min
#endif
#ifdef max
#  undef max
#endif

// 1. feature macros -----------------------------------------------------------
// ggml's CMake adds GGML_AVX2/GGML_FMA/GGML_F16C but not the GCC __FMA__ /
// __F16C__ spellings the kernels test for. Define them only when AVX2 really is
// enabled, so an SSE-only build cannot reach FMA code.
#if defined(__AVX2__)
#  ifndef __FMA__
#    define __FMA__ 1
#  endif
#  ifndef __F16C__
#    define __F16C__ 1
#  endif
#endif

// 2. aligned allocation -------------------------------------------------------
static __inline void * ptq1_msvc_aligned_alloc(size_t align, size_t size) {
    return _aligned_malloc(size, align);
}
static __inline void ptq1_msvc_aligned_free(void * p) {
    _aligned_free(p);
}
#  define aligned_alloc(a, s) ptq1_msvc_aligned_alloc((a), (s))
#  define ptq1_free_aligned(p) ptq1_msvc_aligned_free(p)

// 3. mutex --------------------------------------------------------------------
#  define pthread_mutex_t           SRWLOCK
#  define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
#  define pthread_mutex_lock(m)     AcquireSRWLockExclusive(m)
#  define pthread_mutex_unlock(m)   ReleaseSRWLockExclusive(m)

// 4. GCC atomics and thread-local ---------------------------------------------
// x86-64 TSO: aligned pointer/int loads and stores are already acquire/release.
#  ifndef __ATOMIC_ACQUIRE
#    define __ATOMIC_ACQUIRE 2
#  endif
#  ifndef __ATOMIC_RELEASE
#    define __ATOMIC_RELEASE 3
#  endif
#  ifndef __ATOMIC_ACQ_REL
#    define __ATOMIC_ACQ_REL 4
#  endif
#  define __atomic_load_n(p, order)        (*(p))
#  define __atomic_store_n(p, v, order)    (*(p) = (v))
#  define __atomic_add_fetch(p, v, order)  (++(*(p)))
#  define __thread                         __declspec(thread)

#endif // _MSC_VER

#if !defined(_MSC_VER)
#  define ptq1_free_aligned(p) free(p)
#endif
