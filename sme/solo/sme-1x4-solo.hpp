#pragma once

#include "sme/v4/sme-1x4-kcout-ncblock-apack4za.hpp"

#include <cstddef>

// =============================================================================
// MaxMulSK Solo (2026-11-27, balanced N blocks 2026-11-28) -- single-thread 1x4 GEMM
// whose packing runs inside the FMOPA stream.
//
// Built on a copy of v5.1 (same micro-kernel, packed layouts, plan and ZA -> C
// writeback, so C is bit-identical to v5.1 with the same Nc). What changes is
// where the packing of the NEXT block happens: v5.1 packs it serially between
// compute blocks; Solo spreads it over the K loop of the current block's
// micro-kernel. Every iteration (16 FMOPAs) may carry one piece of the next B
// block (2 prfm + 1 ld1w x4 + 1 st1w x4) and one unit of the next A block's
// transpose (4 ld1w + 1 zip x4 + 1 st1w x4), within budgets measured on the M4.
// A Bresenham accumulator spreads the pieces evenly; what is left at the end of a
// region is finished serially. N blocks are balanced (panels split evenly over
// the plan's block count) so a short tail block never has to carry a full one.
//
// Shapes: M % 16 == 0, N % 64 == 0, K % 64 == 0. For anything else
// run_multiplication* returns Support::Unsupported and the caller can use v5.1,
// which takes any shape.
//
// Build-time parameters (all optional):
//   MAXMULSK_SP_MIXED   1 (default) B and A packed in the stream; 0 = B only.
//   MAXMULSK_SP_PFDIST  B prefetch lead in 256-B pieces (default 256).
//   MAXMULSK_SOLO_NS    namespace override, so a benchmark can link several builds.
//   MAXMULSK_V51_*      as in v5.1 (the serial prologue pack is v5.1's).
// Toolchain: developed and measured with Homebrew LLVM 21.1.8.
// =============================================================================

#ifndef MAXMULSK_SOLO_NS
#define MAXMULSK_SOLO_NS SMEKernels1x4Solo
#endif

namespace MAXMULSK_SOLO_NS {

    using Blocking = SMEKernels1x4KcOutNcBlockApack4Za::Blocking;
    using Support  = SMEKernels1x4KcOutNcBlockApack4Za::Support;

    // As in v5.1: whether the serial prologue pack also uses the FILL slots.
    int fill_slots_enabled();

    // v5.1's fixed plan: Mc 64 / Nc 1024 / Kc 1024, clamped to the shape (Nc then
    // balanced over the N blocks). Pure.
    Blocking choose(size_t M, size_t K, size_t N);

    // Plans with choose(); one allocation per call, freed on return.
    Support run_multiplication(const float* A, const float* B, float* C,
                               size_t M, size_t K, size_t N);

    // Explicit plan; one allocation per call, freed on return.
    Support run_multiplication(const float* A, const float* B, float* C,
                               size_t M, size_t K, size_t N, const Blocking& b);

    // Caller-owned workspace variant: no allocation inside the call. The buffer
    // must be 64-byte aligned and at least workspace_bytes(M, K, N, b) long; its
    // contents need no initialisation and may be reused across calls.
    size_t workspace_bytes(size_t M, size_t K, size_t N, const Blocking& b);
    Support run_multiplication_ws(const float* A, const float* B, float* C,
                                  size_t M, size_t K, size_t N, const Blocking& b,
                                  void* ws, size_t ws_bytes);

} // namespace MAXMULSK_SOLO_NS
