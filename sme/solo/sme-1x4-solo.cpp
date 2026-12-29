#include "sme-1x4-solo.hpp"
// MaxMulSK Solo: the stream-pack engine on top of a copy of v5.1 (see the block above run_streaming).
#include "sme/support/lab_hooks.hpp"

#include <arm_sme.h>
#include <arm_sve.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <algorithm>

#define RESTRICT __restrict__

#ifndef MAXMULSK_V51_FILL
#define MAXMULSK_V51_FILL 0
#endif

// 0 = control build: packing is still hoisted, but no B row goes into an A
// chunk slot, so fuse_pack packs the A block and then the B block back to back.
#ifndef MAXMULSK_V51_FUSE
#define MAXMULSK_V51_FUSE 1
#endif

// Software prefetch distances in the fused pack (prfm pldl2keep; 0 = off).
// PFA: A chunks ahead on the same A row; PFB: B rows ahead. Chosen from a
// prefetch search of 2026-09-26: PFA = 1 helped or was neutral on every
// geometry, PFB > 0 helped far-strided B but cost 30-40% on contiguous B.
#ifndef MAXMULSK_V51_PFA
#define MAXMULSK_V51_PFA 1
#endif
#ifndef MAXMULSK_V51_PFB
#define MAXMULSK_V51_PFB 0
#endif

// v5.1 (2026-09-28): compute-phase prefetch of the NEXT A pack's source -- v5 plus this
// one change. While an Mc block computes, the A source rows of the A pack that follows it
// (the next Mc block, or the first A block of the next (kk, nn)) are prefetched (prfm
// pldl2keep), spread evenly over the block's tiles: before each tile's micro-kernel call the
// tile issues its share of 128-B lines. Measured (2026-09-28, v5 prefetch copy): 1.035x
// geomean over v5 on headline35 + 2 narrow shapes, 11 wins > 5 %, no loss > 5 %. The same
// idea applied to the next B pack's source lost 7-30 % on narrow shapes and is not included.

// =============================================================================
// v5 -- see the header. The packing macros and the micro-kernel below are carried
// over verbatim from the Nc-blocked v4 kernel (sme-1x4-kcout-ncblock-apack4za.cpp;
// macro prefix NB_ -> FK_, helpers static). The ZA -> C side was rewritten on
// 2026-09-27: ST1W stores, and later K panels add C into ZA with the SME2 FADD
// instead of v4's MOVA-based read-modify-write (see store_za and add_c_into_za).
// The driver is the fused-pack driver first built as
// sme/v4/sme-1x4-kcout-ncblock-fusepack.cpp (kept there as the milestone),
// without that file's column-order B and packed-B skew options.
// =============================================================================

// Output group g of the vertical drain is four consecutive vertical slices of
// one ZA tile: tile g/4, first column 4*(g%4). Both must be compile-time
// constants -- the tile operand of svread_ver_za32 is an immediate.
#define FK_T(g) ((g) / 4)
#define FK_C(g) (4 * ((g) % 4))
#define FK_GROUP(g)                                                            \
    svcreate4_f32(svread_ver_za32_f32_m(zu, pg, FK_T(g), FK_C(g) + 0),         \
                  svread_ver_za32_f32_m(zu, pg, FK_T(g), FK_C(g) + 1),         \
                  svread_ver_za32_f32_m(zu, pg, FK_T(g), FK_C(g) + 2),         \
                  svread_ver_za32_f32_m(zu, pg, FK_T(g), FK_C(g) + 3))

// One steady step: store the group a Z set already holds, then refill that same
// Z set with the group two ahead. Store operand is consumed before the refill,
// so the two x4 store streams never wait on each other.
#define FK_DRAIN(g)                                                            \
    svst1_f32_x4(p4, out + (g) * 64, s0);                                      \
    s0 = FK_GROUP((g) + 2);                                                    \
    svst1_f32_x4(p4, out + ((g) + 1) * 64, s1);                                \
    s1 = FK_GROUP((g) + 3);

#define FK_PACK_A_KP_CHUNK(SRC, STRIDE)                                           \
    do {                                                               \
        /* ---- HORIZONTAL FILL: memory -> Z -> ZA ------------- */    \
        /* No svzero_za here: every ZA element that is read back */    \
        /* below is written first -- all 16 slices of all four */      \
        /* tiles. Merging predication cannot expose stale ZA. */       \
        /* One x4 load brings the four consecutive 16-float */         \
        /* vectors of ONE source row, which land in tiles 0..3 at */   \
        /* the same slice. q0 and q1 are two independent four-Z */     \
        /* groups so a load is always in flight while ZA is */         \
        /* written. */                                                 \
        MAXMULSK_HOOK_BEGIN(pack_a_read_transform);                            \
        svfloat32x4_t q0 = svld1_f32_x4(p4, (SRC) + 0 * (STRIDE));             \
        svfloat32x4_t q1 = svld1_f32_x4(p4, (SRC) + 1 * (STRIDE));             \
        for (uint32_t r = 0; r < 14; r += 2) {                         \
            svwrite_hor_za32_f32_m(0, r, pg, svget4_f32(q0, 0));       \
            svwrite_hor_za32_f32_m(1, r, pg, svget4_f32(q0, 1));       \
            svwrite_hor_za32_f32_m(2, r, pg, svget4_f32(q0, 2));       \
            svwrite_hor_za32_f32_m(3, r, pg, svget4_f32(q0, 3));       \
            /* every component of q0 is consumed; refill it */         \
            q0 = svld1_f32_x4(p4, (SRC) + (r + 2) * (STRIDE));                 \
            svwrite_hor_za32_f32_m(0, r + 1, pg, svget4_f32(q1, 0));   \
            svwrite_hor_za32_f32_m(1, r + 1, pg, svget4_f32(q1, 1));   \
            svwrite_hor_za32_f32_m(2, r + 1, pg, svget4_f32(q1, 2));   \
            svwrite_hor_za32_f32_m(3, r + 1, pg, svget4_f32(q1, 3));   \
            q1 = svld1_f32_x4(p4, (SRC) + (r + 3) * (STRIDE));                 \
        }                                                              \
        /* DRAIN: rows 14 and 15 are already in q0/q1. No load of */   \
        /* rows 16/17 -- they do not exist in this 16-row panel. */    \
        svwrite_hor_za32_f32_m(0, 14, pg, svget4_f32(q0, 0));          \
        svwrite_hor_za32_f32_m(1, 14, pg, svget4_f32(q0, 1));          \
        svwrite_hor_za32_f32_m(2, 14, pg, svget4_f32(q0, 2));          \
        svwrite_hor_za32_f32_m(3, 14, pg, svget4_f32(q0, 3));          \
        svwrite_hor_za32_f32_m(0, 15, pg, svget4_f32(q1, 0));          \
        svwrite_hor_za32_f32_m(1, 15, pg, svget4_f32(q1, 1));          \
        svwrite_hor_za32_f32_m(2, 15, pg, svget4_f32(q1, 2));          \
        svwrite_hor_za32_f32_m(3, 15, pg, svget4_f32(q1, 3));          \
        /* ---- VERTICAL DRAIN: ZA -> Z -> packed_A ------------ */    \
        /* Reading tile t vertically is the transpose for free: */     \
        /* vertical slice c of tile t is A[m+0..15][kk+kp+16t+c], */   \
        /* which is exactly packed_A[(kp+16t+c)*16 + 0..15]. */        \
        /* Output group g = four vertical slices = 64 floats. */       \
        /* Groups 0-3 come from ZA0, 4-7 ZA1, 8-11 ZA2, 12-15 ZA3; */  \
        /* the pipeline is NOT restarted at a tile boundary. */        \
        MAXMULSK_HOOK_END(pack_a_read_transform);                              \
        MAXMULSK_HOOK_BEGIN(pack_a_transform_store);                           \
        float* const out = pA + kp * 16;                         \
        svfloat32x4_t s0 = FK_GROUP(0);                                \
        svfloat32x4_t s1 = FK_GROUP(1);                                \
        /* Static unroll: the tile operand of svread_ver_za32 must */  \
        /* be an immediate, so g cannot be a runtime variable. */      \
        FK_DRAIN(0)  FK_DRAIN(2)  FK_DRAIN(4)  FK_DRAIN(6)             \
        FK_DRAIN(8)  FK_DRAIN(10) FK_DRAIN(12)                         \
        /* DRAIN: s0 holds group 14 (ZA3 vertical 8..11), */           \
        /* s1 holds group 15 (ZA3 vertical 12..15). No further */      \
        /* extraction -- the two stores are back to back. */           \
        svst1_f32_x4(p4, out + 14 * 64, s0);                           \
        svst1_f32_x4(p4, out + 15 * 64, s1);                           \
        MAXMULSK_HOOK_END(pack_a_transform_store);                             \
    } while (0)

namespace MAXMULSK_SOLO_NS {

    // MICRO KERNEL 1x4-sym: SVL rows x 4*SVL cols using ZA accumulator.
    // ZA_i = A x B_i  -- single A vec, 4 different B panels per k-step.
    // K-unrolled by 4, software-pipelined as the A<->B mirror of 4x1.
    //
    // Per group of 4 k-steps:
    //   1 A x4 load   (covers 4 k-steps' SVL-wide A vecs)
    //   4 B x4 loads  (one per k-step, each = 4 B panels)
    //   16 svmopa
    //
    // Schedule per 4 k-steps:
    //   PROLOGUE: load A x4 (k+0..k+3), load B x4 (k+0)
    //   group k+0: ZA0(a0,b0), ZA1(a0,b1), [load B(k+1)], ZA2(a0,b2), ZA3(a0,b3)
    //   group k+1: ZA0(a1,b0), ZA1(a1,b1), [load B(k+2)], ZA2(a1,b2), ZA3(a1,b3)
    //   group k+2: ZA0(a2,b0), ZA1(a2,b1), [load B(k+3)], ZA2(a2,b2), ZA3(a2,b3)
    //   group k+3: ZA0(a3,b0), ZA1(a3,b1), [load next A x4], ZA2(a3,b2), ZA3(a3,b3)
    //   end-of-iter: load next iter's first B x4
    // Same-tile write gap: 4 svmopa slots + 1 load (matches 4x1).
    // =========================================================================
    __attribute__((noinline))
    static void micro_kernel_1x4(float* RESTRICT packed_A, float* RESTRICT packed_B,
                          size_t K_curr) __arm_inout("za") __arm_streaming {
        const size_t SVL = static_cast<size_t>(svcntsw());
        const svbool_t pg = svptrue_b32();
        const svcount_t pg4 = svptrue_c32();
        const size_t GS_B = 4 * SVL; // B group stride per k-step

        const float* pA = packed_A;
        const float* pB = packed_B;

        const size_t K_main = (K_curr / 4) * 4;

        if (K_main >= 4) {
            // PROLOGUE: load first A x4 (covers k+0..k+3) and first B x4 (k+0)
            svfloat32x4_t a_x4 = svld1_f32_x4(pg4, pA); pA += 4 * SVL;
            svfloat32_t a0 = svget4_f32(a_x4, 0);
            svfloat32_t a1 = svget4_f32(a_x4, 1);
            svfloat32_t a2 = svget4_f32(a_x4, 2);
            svfloat32_t a3 = svget4_f32(a_x4, 3);

            svfloat32x4_t b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;

            for (size_t k = 0; k < K_main - 4; k += 4) {
                // Extract current B panels (k-step k+0)
                svfloat32_t b0 = svget4_f32(b_x4, 0);
                svfloat32_t b1 = svget4_f32(b_x4, 1);
                svfloat32_t b2 = svget4_f32(b_x4, 2);
                svfloat32_t b3 = svget4_f32(b_x4, 3);

                // group k+0: ZA0, ZA1, [load B(k+1)], ZA2, ZA3
                svmopa_za32_f32_m(0, pg, pg, a0, b0);
                svmopa_za32_f32_m(1, pg, pg, a0, b1);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                svmopa_za32_f32_m(2, pg, pg, a0, b2);
                svmopa_za32_f32_m(3, pg, pg, a0, b3);

                b0 = svget4_f32(b_x4, 0);
                b1 = svget4_f32(b_x4, 1);
                b2 = svget4_f32(b_x4, 2);
                b3 = svget4_f32(b_x4, 3);

                // group k+1: ZA0, ZA1, [load B(k+2)], ZA2, ZA3
                svmopa_za32_f32_m(0, pg, pg, a1, b0);
                svmopa_za32_f32_m(1, pg, pg, a1, b1);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                svmopa_za32_f32_m(2, pg, pg, a1, b2);
                svmopa_za32_f32_m(3, pg, pg, a1, b3);

                b0 = svget4_f32(b_x4, 0);
                b1 = svget4_f32(b_x4, 1);
                b2 = svget4_f32(b_x4, 2);
                b3 = svget4_f32(b_x4, 3);

                // group k+2: ZA0, ZA1, [load B(k+3)], ZA2, ZA3
                svmopa_za32_f32_m(0, pg, pg, a2, b0);
                svmopa_za32_f32_m(1, pg, pg, a2, b1);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                svmopa_za32_f32_m(2, pg, pg, a2, b2);
                svmopa_za32_f32_m(3, pg, pg, a2, b3);

                b0 = svget4_f32(b_x4, 0);
                b1 = svget4_f32(b_x4, 1);
                b2 = svget4_f32(b_x4, 2);
                b3 = svget4_f32(b_x4, 3);

                // group k+3: ZA0, ZA1, [load next A x4], ZA2, ZA3
                svmopa_za32_f32_m(0, pg, pg, a3, b0);
                svmopa_za32_f32_m(1, pg, pg, a3, b1);
                a_x4 = svld1_f32_x4(pg4, pA); pA += 4 * SVL;
                svmopa_za32_f32_m(2, pg, pg, a3, b2);
                svmopa_za32_f32_m(3, pg, pg, a3, b3);

                a0 = svget4_f32(a_x4, 0);
                a1 = svget4_f32(a_x4, 1);
                a2 = svget4_f32(a_x4, 2);
                a3 = svget4_f32(a_x4, 3);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B; // prefetch next iter's first B
            }

            // EPILOGUE: last group of 4 (no next prefetch)
            {
                svfloat32_t b0 = svget4_f32(b_x4, 0);
                svfloat32_t b1 = svget4_f32(b_x4, 1);
                svfloat32_t b2 = svget4_f32(b_x4, 2);
                svfloat32_t b3 = svget4_f32(b_x4, 3);

                svmopa_za32_f32_m(0, pg, pg, a0, b0);
                svmopa_za32_f32_m(1, pg, pg, a0, b1);
                svmopa_za32_f32_m(2, pg, pg, a0, b2);
                svmopa_za32_f32_m(3, pg, pg, a0, b3);

                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1);
                b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);

                svmopa_za32_f32_m(0, pg, pg, a1, b0);
                svmopa_za32_f32_m(1, pg, pg, a1, b1);
                svmopa_za32_f32_m(2, pg, pg, a1, b2);
                svmopa_za32_f32_m(3, pg, pg, a1, b3);

                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1);
                b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);

                svmopa_za32_f32_m(0, pg, pg, a2, b0);
                svmopa_za32_f32_m(1, pg, pg, a2, b1);
                svmopa_za32_f32_m(2, pg, pg, a2, b2);
                svmopa_za32_f32_m(3, pg, pg, a2, b3);

                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1);
                b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);

                svmopa_za32_f32_m(0, pg, pg, a3, b0);
                svmopa_za32_f32_m(1, pg, pg, a3, b1);
                svmopa_za32_f32_m(2, pg, pg, a3, b2);
                svmopa_za32_f32_m(3, pg, pg, a3, b3);
            }
        }

        // K TAIL: remaining 0-3 iterations, one at a time.
        // Mirror of 4x1 K-tail: 1 A x1 load + 1 B x4 load + 4 svmopa.
        for (size_t k = K_main; k < K_curr; k++) {
            svfloat32_t a = svld1_f32(pg, pA); pA += SVL;
            svfloat32x4_t b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
            svmopa_za32_f32_m(0, pg, pg, a, svget4_f32(b_x4, 0));
            svmopa_za32_f32_m(1, pg, pg, a, svget4_f32(b_x4, 1));
            svmopa_za32_f32_m(2, pg, pg, a, svget4_f32(b_x4, 2));
            svmopa_za32_f32_m(3, pg, pg, a, svget4_f32(b_x4, 3));
        }

    }

    // ZA -> C writeback, lifted out of the micro-kernel.
    //
    // This OVERWRITES C rather than accumulating into it. That is sound here and
    // not in 1x4-sym: with K innermost, each C tile is stored exactly once with
    // the complete K sum, so there is nothing in C to preserve. Dropping the
    // read-modify-write removes 64 loads and 64 adds per tile (4 KiB of reads).
    //
    // CONSEQUENCE: run_multiplication computes C = A*B, not C += A*B. The caller
    // does NOT need to zero C first. This differs from the other MaxMulSK SME
    // kernels, which all accumulate.
    // Tiles stack horizontally: ZA_i -> C[0..SVL, i*SVL..(i+1)*SVL]
    // =========================================================================
    // v5 (2026-09-27): each ZA slice is stored straight to memory with ST1W
    // (svst1_hor_za32), 4 x 64 B per C row, instead of 4 MOVAs into Z registers
    // and one 256 B x4 store. Measured: writeback alone 110-118 ns -> 25-36
    // ns per tile; zero + micro-kernel + writeback -34% at K=64, -14% at K=256,
    // -2.7% at K=1024. Output is bit-identical (it is the same data, moved by a
    // different instruction).
    // Invariant: ZA tile t slice i holds C row i, columns 16t..16t+15 (SVL = 16
    // fp32 lanes, checked by the driver); all 16 rows x 64 floats are writable.
    __attribute__((noinline))
    static void store_za(float* RESTRICT C, size_t wide_of_C) __arm_in("za") __arm_streaming {
        const svbool_t pg = svptrue_b32();
        for (uint32_t i = 0; i < 16; i++) {
            float* const row = C + i * wide_of_C;
            svst1_hor_za32(0, i, pg, row + 0);
            svst1_hor_za32(1, i, pg, row + 16);
            svst1_hor_za32(2, i, pg, row + 32);
            svst1_hor_za32(3, i, pg, row + 48);
        }
    }

    // Later K panels: C += ZA without MOVA (fixed v5 behaviour since 2026-09-27).
    // svadd_za32_f32_vg1x4(s, z) adds z0..z3 to the ZA
    // array vectors of the 4-vector group at index s. With SVL = 16 fp32 lanes the
    // ZA array has 64 vectors and a 32-bit tile t slice i is array vector 4*i + t,
    // so the group at s = 4*i + t is slices i, i+4, i+8, i+12 of tile t. ZA holds
    // this K panel's product, so the result is C + (p0 + p1 + ...) as in v4 and C
    // stays bit-identical to v4 (checked on every measured shape).
    // Invariant: C points at a full 16x64 tile (row stride wide_of_C) and ZA holds
    // this panel's finished product; afterwards ZA holds the tile's running sum.
    __attribute__((noinline))
    static void add_c_into_za(const float* RESTRICT C, size_t wide_of_C) __arm_inout("za") __arm_streaming {
        const svbool_t pg = svptrue_b32();
        for (uint32_t t = 0; t < 4; t++)
            for (uint32_t i = 0; i < 4; i++) {
                const float* const c = C + t * 16;
                const svfloat32x4_t z = svcreate4_f32(
                    svld1_f32(pg, c + (i + 0) * wide_of_C), svld1_f32(pg, c + (i + 4) * wide_of_C),
                    svld1_f32(pg, c + (i + 8) * wide_of_C), svld1_f32(pg, c + (i + 12) * wide_of_C));
                svadd_za32_f32_vg1x4(4 * i + t, z);
            }
    }

    // Pulls the next full C tile's 16 rows (256 B each, two 128 B lines) towards L2
    // while this tile computes, so add_c_into_za does not wait on memory. Without it
    // reading C at the tile's end cost 3-5% on multi-panel shapes.
    __attribute__((always_inline)) static inline void prefetch_c_tile(const float* C, size_t wide_of_C) __arm_streaming_compatible {
        for (size_t i = 0; i < 16; i++) {
            const float* row = C + i * wide_of_C;
            __asm__ volatile("prfm pldl2keep, [%0]\n\tprfm pldl2keep, [%0, #128]" :: "r"(row));
        }
    }

    // Edge tiles only: drain the full 16x64 accumulator into a dense scratch
    // (row stride 64), from which the driver copies just the valid rows and
    // columns. Same ST1W body as store_za.
    __attribute__((noinline))
    static void store_za_tile(float* RESTRICT scratch) __arm_in("za") __arm_streaming {
        store_za(scratch, 64);
    }

    struct FreeDeleter { void operator()(void* p) { std::free(p); } };
    using AlignedBuffer = std::unique_ptr<float[], FreeDeleter>;

    int fill_slots_enabled() { return MAXMULSK_V51_FILL; }

    static Support fk_classify(size_t M, size_t K, size_t N, const Blocking& b) {
        if (M == 0 || K == 0 || N == 0)  return Support::Unsupported;
        if (b.Mc == 0 || b.Mc % 16 != 0) return Support::BadBlocking;
        if (b.Nc == 0 || b.Nc % 64 != 0) return Support::BadBlocking;
        if (b.Kc == 0 || b.Kc % 64 != 0) return Support::BadBlocking;
        return Support::Native;
    }

// One B row of the fused pack, software-pipelined by one: store the row loaded
// on the previous step, then load the next. Invariants the macro relies on:
//   * bp holds a row that has been loaded and not yet stored; its destination
//     is bd_prev. So every step stores exactly one row and loads exactly one.
//   * bleft counts rows not yet loaded; callers never step with bleft == 0.
//   * Packed B panel p starts at packed_B + p*Kc*64 (the ALLOCATED Kc, as in
//     the original driver) and row k of it is at +k*64, so within a panel the
//     destination advances by 64 and at k == kcl it jumps to the next panel
//     slot while the source moves 64 columns right.
// Like the original driver, every panel is read 64 columns wide, including the
// last one of a ragged N.
#define FK_BSTEP()                                                             \
    do {                                                                       \
        svst1_f32_x4(p4, bd_prev, bp);                                         \
        bp = svld1_f32_x4(p4, bs);                                             \
        bd_prev = bd; bleft--;                                                 \
        FK_BADVANCE();                                                         \
    } while (0)

// Moves the B cursor (bs source, bd destination) to the next 64-float piece, in
// row order: panel index bi runs 0..npanels-1 across row k (source +64,
// destination +Kc*64 to the next panel slot), then wraps to row k+1 (source +N
// from the row start, destination +64 from the row's panel-0 slot). Each B row
// is therefore read as one contiguous Nc-float run (column order
// cost 16-26% once the B row stride reached the 16 KiB page).
#define FK_BADVANCE()                                                          \
    do {                                                                       \
        if (++bi == npanels) { bi = 0; bsrc_row += N; bs = bsrc_row; bd_row += 64; bd = bd_row; } \
        else { bs += 64; bd += Kc * 64; }                                      \
        if (MAXMULSK_V51_PFB) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(bs + MAXMULSK_V51_PFB * N)); \
    } while (0)

// Prefetch of the A rows' next chunk(s), issued next to the FILL loads.
#define FK_PFA_ROW(ROWPTR)                                                     \
    do { if (MAXMULSK_V51_PFA) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"((ROWPTR) + MAXMULSK_V51_PFA * 64)); } while (0)

#define FK_SLOT(i)                                                             \
    do { for (uint32_t q_ = quota[i]; q_ && bleft; q_--) FK_BSTEP(); } while (0)

#if MAXMULSK_V51_FILL
#define FK_FILL_SLOT(i) FK_SLOT(i)
#else
#define FK_FILL_SLOT(i) ((void)0)
#endif

// FK_PACK_A_KP_CHUNK with B slots: 0-6 after each FILL step, 7 after the FILL
// tail, 8-14 after each DRAIN step, 15 after the final stores. The A work is
// the same instruction sequence as the original macro. ZA is scratch only:
// every slice read in the DRAIN was written in this chunk's FILL, so nothing is
// live across chunks and no zeroing is needed.
#define FK_PACK_A_KP_CHUNK_FUSED(SRC, STRIDE)                                  \
    do {                                                                       \
        svfloat32x4_t q0 = svld1_f32_x4(p4, (SRC) + 0 * (STRIDE));             \
        svfloat32x4_t q1 = svld1_f32_x4(p4, (SRC) + 1 * (STRIDE));             \
        for (uint32_t r = 0; r < 14; r += 2) {                                 \
            svwrite_hor_za32_f32_m(0, r, pg, svget4_f32(q0, 0));               \
            svwrite_hor_za32_f32_m(1, r, pg, svget4_f32(q0, 1));               \
            svwrite_hor_za32_f32_m(2, r, pg, svget4_f32(q0, 2));               \
            svwrite_hor_za32_f32_m(3, r, pg, svget4_f32(q0, 3));               \
            q0 = svld1_f32_x4(p4, (SRC) + (r + 2) * (STRIDE));                 \
            svwrite_hor_za32_f32_m(0, r + 1, pg, svget4_f32(q1, 0));           \
            svwrite_hor_za32_f32_m(1, r + 1, pg, svget4_f32(q1, 1));           \
            svwrite_hor_za32_f32_m(2, r + 1, pg, svget4_f32(q1, 2));           \
            svwrite_hor_za32_f32_m(3, r + 1, pg, svget4_f32(q1, 3));           \
            q1 = svld1_f32_x4(p4, (SRC) + (r + 3) * (STRIDE));                 \
            FK_PFA_ROW((SRC) + r * (STRIDE));                                  \
            FK_PFA_ROW((SRC) + (r + 1) * (STRIDE));                            \
            FK_FILL_SLOT(r / 2);                                               \
        }                                                                      \
        FK_PFA_ROW((SRC) + 14 * (STRIDE));                                     \
        FK_PFA_ROW((SRC) + 15 * (STRIDE));                                     \
        svwrite_hor_za32_f32_m(0, 14, pg, svget4_f32(q0, 0));                  \
        svwrite_hor_za32_f32_m(1, 14, pg, svget4_f32(q0, 1));                  \
        svwrite_hor_za32_f32_m(2, 14, pg, svget4_f32(q0, 2));                  \
        svwrite_hor_za32_f32_m(3, 14, pg, svget4_f32(q0, 3));                  \
        svwrite_hor_za32_f32_m(0, 15, pg, svget4_f32(q1, 0));                  \
        svwrite_hor_za32_f32_m(1, 15, pg, svget4_f32(q1, 1));                  \
        svwrite_hor_za32_f32_m(2, 15, pg, svget4_f32(q1, 2));                  \
        svwrite_hor_za32_f32_m(3, 15, pg, svget4_f32(q1, 3));                  \
        FK_FILL_SLOT(7);                                                       \
        float* const out = pA + kp * 16;                                       \
        svfloat32x4_t s0 = FK_GROUP(0);                                        \
        svfloat32x4_t s1 = FK_GROUP(1);                                        \
        FK_DRAIN(0)  FK_SLOT(8);  FK_DRAIN(2)  FK_SLOT(9);                     \
        FK_DRAIN(4)  FK_SLOT(10); FK_DRAIN(6)  FK_SLOT(11);                    \
        FK_DRAIN(8)  FK_SLOT(12); FK_DRAIN(10) FK_SLOT(13);                    \
        FK_DRAIN(12) FK_SLOT(14);                                              \
        svst1_f32_x4(p4, out + 14 * 64, s0);                                   \
        svst1_f32_x4(p4, out + 15 * 64, s1);                                   \
        FK_SLOT(15);                                                           \
    } while (0)

// Edge A chunk (rows < 16 or kr < 64), verbatim from the original driver: a
// dense zero-filled 16x64 staging block packed with the same macro at stride 64.
// Zeroing uses predicated SVE stores, never memset, which would lower to
// __arm_sc_memset inside streaming code.
#define FK_PACK_A_EDGE_CHUNK()                                                 \
    do {                                                                       \
        for (size_t r = 0; r < 16; r++) {                                      \
            const size_t have = (r < rows) ? kr : 0;                           \
            const float* srow = arow_base + (r < rows ? r : 0) * K + kp;       \
            float* drow = stage + r * 64;                                      \
            for (size_t j = 0; j < 64; j += SVL) {                             \
                const svbool_t pv = svwhilelt_b32_u64(j, have);                \
                svst1_f32(pg, drow + j, svld1_f32(pv, srow + j));              \
            }                                                                  \
        }                                                                      \
        FK_PACK_A_KP_CHUNK(stage, 64);                                         \
    } while (0)

    // Packs the Mc block starting at row mm into packed_A, one 16-row slot per
    // (ir/16) at stride Kc_pad*16 -- the slot layout of the original driver.
    // ZA is used as transpose scratch only (see the chunk macros).
    __attribute__((always_inline)) static inline
    void pack_A_block(const float* A, size_t K, size_t mm, size_t mcl,
                      size_t kk, size_t kcl, size_t Kc_pad,
                      float* packed_A, float* stage) __arm_streaming __arm_inout("za") {
        const svbool_t  pg = svptrue_b32();
        const svcount_t p4 = svptrue_c32();
        const svfloat32_t zu = svundef_f32();
        const size_t SVL = static_cast<size_t>(svcntsw());
        for (size_t ir = 0; ir < mcl; ir += 16) {
            float* const pA = packed_A + (ir / 16) * (Kc_pad * 16);
            const size_t rows = std::min<size_t>(16, mcl - ir);
            const float* const arow_base = A + (mm + ir) * K + kk;
            for (size_t kp = 0; kp < kcl; kp += 64) {
                const size_t kr = std::min<size_t>(64, kcl - kp);
                if (rows == 16 && kr == 64) {
                    const float* const arow = arow_base + kp;
                    FK_PACK_A_KP_CHUNK(arow, K);
                } else {
                    FK_PACK_A_EDGE_CHUNK();
                }
            }
        }
    }

    // Packs the whole (kcl x ncl) B block at columns nn into packed_B AND the Mc
    // block at row 0 into packed_A, with B rows spread over the slots of every
    // FULL A chunk. Rows left over when the full chunks run out (or all of B,
    // when there is no full chunk) are copied after the A work.
    __attribute__((always_inline)) static inline
    void fuse_pack(const float* A, const float* B, size_t K, size_t N,
                   size_t mcl, size_t nn, size_t ncl, size_t kk, size_t kcl,
                   size_t Kc, size_t Kc_pad,
                   float* packed_A, float* packed_B, float* stage) __arm_streaming __arm_inout("za") {
        const svbool_t  pg = svptrue_b32();
        const svcount_t p4 = svptrue_c32();
        const svfloat32_t zu = svundef_f32();
        const size_t SVL = static_cast<size_t>(svcntsw());

        const size_t npanels = (ncl + 63) / 64;
        const size_t full_chunks = (mcl / 16) * (kcl / 64);
        const size_t brows = npanels * kcl;

        uint32_t quota[16] = {0};
        if (full_chunks && MAXMULSK_V51_FUSE) {
            const uint32_t R = static_cast<uint32_t>((brows + full_chunks - 1) / full_chunks);
            const uint32_t first = MAXMULSK_V51_FILL ? 0 : 8;
            const uint32_t nslots = 16 - first;
            for (uint32_t i = 0; i < nslots; i++)
                quota[first + i] = R / nslots + (i < R % nslots ? 1 : 0);
        }

        const float* bsrc_row = B + kk * N + nn;
        const float* bs = bsrc_row;
        float* bd_row = packed_B;
        float* bd = bd_row;
        float* bd_prev = bd;
        size_t bi = 0;
        size_t bleft = brows;
        // Prime the pipeline: load the first piece without storing anything.
        svfloat32x4_t bp = svld1_f32_x4(p4, bs);
        bd_prev = bd; bleft--;
        FK_BADVANCE();

        for (size_t ir = 0; ir < mcl; ir += 16) {
            float* const pA = packed_A + (ir / 16) * (Kc_pad * 16);
            const size_t rows = std::min<size_t>(16, mcl - ir);
            const float* const arow_base = A + ir * K + kk;
            for (size_t kp = 0; kp < kcl; kp += 64) {
                const size_t kr = std::min<size_t>(64, kcl - kp);
                if (rows == 16 && kr == 64) {
                    const float* const arow = arow_base + kp;
                    FK_PACK_A_KP_CHUNK_FUSED(arow, K);
                } else {
                    FK_PACK_A_EDGE_CHUNK();
                }
            }
        }

        while (bleft) FK_BSTEP();
        svst1_f32_x4(p4, bd_prev, bp);
    }

    // A run of source rows to prefetch, walked in 128-byte lines. Invariant: the rows
    // [base, base + rows*ld) with lines_per_row lines each lie inside the caller's A or B
    // matrix (built from the same bounds the next pack will read); prfm never faults, but
    // no address outside the matrix is ever formed.
    struct PfCursor { const float* base; size_t ld, lines_per_row, total, next, per_tile; };
    __attribute__((always_inline)) static inline
    void pf_set(PfCursor& c, const float* base, size_t ld, size_t rows, size_t row_floats, size_t tiles) __arm_streaming_compatible {
        c.base = base; c.ld = ld; c.lines_per_row = (row_floats + 31) / 32; c.total = rows * c.lines_per_row; c.next = 0;
        c.per_tile = tiles ? (c.total + tiles - 1) / tiles : c.total;
    }
    __attribute__((always_inline)) static inline void pf_issue(PfCursor& c) __arm_streaming_compatible {
        for (size_t i = 0; i < c.per_tile && c.next < c.total; i++, c.next++) {
            const float* a = c.base + (c.next / c.lines_per_row) * c.ld + (c.next % c.lines_per_row) * 32;
            __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a));
        }
    }

    // Source of the A pack that follows the Mc block at row mm of (kk, nn): the next Mc block
    // of the same (kk, nn), else the first A block of the next (kk, nn); nothing after the
    // last. Rows / columns are clamped exactly as the packs clamp them.
    __attribute__((always_inline)) static inline
    void pf_next_a(PfCursor& c, const float* A, size_t M, size_t K, size_t N, size_t Mc, size_t Kc, size_t Nc,
                   size_t kk, size_t nn, size_t mm, size_t tiles) __arm_streaming_compatible {
        size_t r0, rows, k0;
        if (mm + Mc < M) { r0 = mm + Mc; rows = std::min(Mc, M - r0); k0 = kk; }
        else if (nn + Nc < N) { r0 = 0; rows = std::min(Mc, M); k0 = kk; }
        else if (kk + Kc < K) { r0 = 0; rows = std::min(Mc, M); k0 = kk + Kc; }
        else { c.total = 0; c.next = 0; return; }
        pf_set(c, A + r0 * K + k0, K, rows, std::min(Kc, K - k0), tiles);
    }

    // Computes the Mc block at row mm against the packed Nc block, in the same
    // tile order as the original driver (64-column panel outer, 16-row panel
    // inner) with the same ZA zeroing and the same full/edge writeback, so C is
    // bit-identical. packed_A / packed_B must already hold this block.
    __attribute__((always_inline)) static inline
    void compute_block(float* C, size_t N, size_t mm, size_t mcl,
                       size_t nn, size_t ncl, size_t kcl, bool first_k,
                       size_t Kc, size_t Kc_pad,
                       float* packed_A, float* packed_B, float* scratch,
                       PfCursor& pfa) __arm_streaming __arm_inout("za") {
        const size_t SVL = static_cast<size_t>(svcntsw());
        for (size_t nr = 0; nr < ncl; nr += 64) {
            float* const pB = packed_B + (nr / 64) * (Kc * 64);
            for (size_t ir = 0; ir < mcl; ir += 16) {
                float* const pA = packed_A + (ir / 16) * (Kc_pad * 16);
                const size_t rows = std::min<size_t>(16, mcl - ir);
                float* const dstC = C + (mm + ir) * N + (nn + nr);
                const size_t cols = std::min<size_t>(64, ncl - nr);
                const bool full = rows == 16 && cols == 64;
                MAXMULSK_HOOK_EVENT(za_init);
                MAXMULSK_HOOK_BEGIN(za_init);
                svzero_za();
                MAXMULSK_HOOK_END(za_init);
                // Later K panels read the next tile's C at its end; start pulling it now.
                if (!first_k) {
                    const size_t nir = ir + 16 < mcl ? ir + 16 : 0, nnr = ir + 16 < mcl ? nr : nr + 64;
                    if (nnr < ncl && nir + 16 <= mcl && nnr + 64 <= ncl)
                        prefetch_c_tile(C + (mm + nir) * N + (nn + nnr), N);
                }
                pf_issue(pfa);
                MAXMULSK_HOOK_EVENT(compute);
                MAXMULSK_HOOK_BEGIN(compute);
                micro_kernel_1x4(pA, pB, kcl);
                MAXMULSK_HOOK_END(compute);

                MAXMULSK_HOOK_EVENT(writeback);
                MAXMULSK_HOOK_BEGIN(writeback);
                if (full) {
                    if (!first_k) add_c_into_za(dstC, N);
                    store_za(dstC, N);
                } else {
                    store_za_tile(scratch);
                    for (size_t r = 0; r < rows; r++) {
                        const float* sr = scratch + r * 64;
                        float* cr = dstC + r * N;
                        for (size_t j = 0; j < cols; j += SVL) {
                            const svbool_t pv = svwhilelt_b32_u64(j, cols);
                            svfloat32_t v = svld1_f32(pv, sr + j);
                            if (!first_k) v = svadd_f32_m(pv, v, svld1_f32(pv, cr + j));
                            svst1_f32(pv, cr + j, v);
                        }
                    }
                }
                MAXMULSK_HOOK_END(writeback);
            }
        }
    }

    // =========================================================================
    // Stream-pack engine (2026-11-27; "mixed" = B and A are both packed in the stream; budgets
    // measured on the M4 per 16 FMOPAs, see the README). The next block's packing moves INTO
    // the FMOPA stream: every K-loop iteration of the micro-kernel (16 FMOPAs) may carry
    //   B piece : 2 prfm (piece D ahead, DRAM -> L2), 1 st1w x4 (the piece loaded one
    //             iteration earlier -> packed B of the next (kk, nn)), 1 ld1w x4 (next piece)
    //   A unit  : (MIXED only) 4 ld1w + 1 zip x4 + 1 st1w x4 -- one eighth of a 16x16
    //             transpose of the next A block (two zip stages through a 1 KiB scratch);
    //             ZA is never read inside the stream (measured: >= 4 cycles per MOVA).
    // Quotas are spread with a Bresenham accumulator, at most one B piece and one A unit
    // per iteration; whatever is left at the end of a region is finished serially.
    // Supported: M % 16 == 0, N % 64 == 0, K % 64 == 0 (every tile full, no edge chunks).
    // Packed layouts are v5.1's, so C is bit-identical to v5.1.
    // =========================================================================
#ifndef MAXMULSK_SP_MIXED
#define MAXMULSK_SP_MIXED 1  // 1 = Solo (B and A in the stream); 0 = B only, the first version
#endif
#ifndef MAXMULSK_SP_PFDIST
#define MAXMULSK_SP_PFDIST 256  // B prefetch lead in pieces of 256 B (64 KiB; measured: distance did not matter)
#endif

    // B piece cursor in v5.1's row order: row k of the block, panels 0..np-1, then row k+1.
    // Source piece (k, p) = srow + p*64 with srow = B + (kk + k)*N + nn; destination
    // = packed_B + p*Kc*64 + k*64. Invariant: `left` pieces remain and every one lies
    // inside B and inside packed_B (the block is full: N % 64 == 0).
    struct BStream {
        const float* srow; const float* src; float* drow; float* dst; size_t p;
        const float* pf_srow; const float* pf_src; size_t pf_p; size_t pf_left;
        size_t np, N, Kc64, left;
        uint64_t acc, num, den;
    };
    // A unit cursor: unit (s, kb, st): slot s (16 rows), 16-column block kb, step st 0..7.
    // st 0-3: stage 1, rows {g, g+4, g+8, g+12} (g = st) of the 16x16 block -> zip ->
    // scratch[g]; st 4-7: stage 2, vector j = st-4 of every scratch[g] -> zip -> packed A
    // columns 16kb+4j .. +3. Invariant: abase / dst point at the next A block (rows of
    // full slots, kcl % 16 == 0), scratch holds 4 x 64 floats.
    struct AStream {
        const float* abase; float* dst; float* scr; size_t K, Kc_pad, nslots, nkb;
        size_t s, kb, st, left;
        uint64_t acc, num, den;
    };

#define SP_BADV(SROW, SRC, P)                                                   \
    do { if (++(P) == np) { (P) = 0; (SROW) += Nst; (SRC) = (SROW); } else (SRC) += 64; } while (0)

    __attribute__((always_inline)) static inline
    void a_unit(AStream& a) __arm_streaming {
        const svbool_t pg = svptrue_b32();
        const svcount_t pn = svptrue_c32();
        if (a.st < 4) {
            const float* r0 = a.abase + (16 * a.s + a.st) * a.K + 16 * a.kb;
            const svfloat32x4_t v = svcreate4_f32(svld1_f32(pg, r0), svld1_f32(pg, r0 + 4 * a.K),
                                                  svld1_f32(pg, r0 + 8 * a.K), svld1_f32(pg, r0 + 12 * a.K));
            svst1_f32_x4(pn, a.scr + a.st * 64, svzip_f32_x4(v));
        } else {
            const size_t j = a.st - 4;
            const svfloat32x4_t v = svcreate4_f32(svld1_f32(pg, a.scr + 0 * 64 + j * 16), svld1_f32(pg, a.scr + 1 * 64 + j * 16),
                                                  svld1_f32(pg, a.scr + 2 * 64 + j * 16), svld1_f32(pg, a.scr + 3 * 64 + j * 16));
            svst1_f32_x4(pn, a.dst + a.s * (a.Kc_pad * 16) + (16 * a.kb + 4 * j) * 16, svzip_f32_x4(v));
        }
        if (++a.st == 8) { a.st = 0; if (++a.kb == a.nkb) { a.kb = 0; ++a.s; } }
        --a.left;
    }

    // v5.1's micro_kernel_1x4 with the stream steps in the K loop (the only change).
    // The B piece loaded in an iteration is stored in the next one; at return the pending
    // piece is stored, so nothing is live across calls.
    __attribute__((noinline))
    static void micro_kernel_stream(float* RESTRICT packed_A, float* RESTRICT packed_B, size_t K_curr,
                                    BStream& bsr, AStream& asr) __arm_inout("za") __arm_streaming {
        const size_t SVL = static_cast<size_t>(svcntsw());
        const svbool_t pg = svptrue_b32();
        const svcount_t pg4 = svptrue_c32();
        const size_t GS_B = 4 * SVL;
        const float* pA = packed_A;
        const float* pB = packed_B;
        const size_t K_main = (K_curr / 4) * 4;
        // stream state in locals for the loop
        BStream bs = bsr;
        const size_t np = bs.np, Nst = bs.N;
        svfloat32x4_t pend = svundef4_f32();
        float* pend_dst = nullptr;
        if (K_main >= 4) {
            svfloat32x4_t a_x4 = svld1_f32_x4(pg4, pA); pA += 4 * SVL;
            svfloat32_t a0 = svget4_f32(a_x4, 0), a1 = svget4_f32(a_x4, 1), a2 = svget4_f32(a_x4, 2), a3 = svget4_f32(a_x4, 3);
            svfloat32x4_t b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
            for (size_t k = 0; k < K_main - 4; k += 4) {
                bs.acc += bs.num;
                const bool go = bs.acc >= bs.den && bs.left != 0;
                if (bs.acc >= bs.den) bs.acc -= bs.den;
                svfloat32_t b0 = svget4_f32(b_x4, 0), b1 = svget4_f32(b_x4, 1), b2 = svget4_f32(b_x4, 2), b3 = svget4_f32(b_x4, 3);
                svmopa_za32_f32_m(0, pg, pg, a0, b0);
                svmopa_za32_f32_m(1, pg, pg, a0, b1);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                svmopa_za32_f32_m(2, pg, pg, a0, b2);
                svmopa_za32_f32_m(3, pg, pg, a0, b3);
                if (go && bs.pf_left) {
                    __asm__ volatile("prfm pldl2keep, [%0]\n\tprfm pldl2keep, [%0, #128]" :: "r"(bs.pf_src));
                    SP_BADV(bs.pf_srow, bs.pf_src, bs.pf_p); --bs.pf_left;
                }
                b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1); b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);
                svmopa_za32_f32_m(0, pg, pg, a1, b0);
                svmopa_za32_f32_m(1, pg, pg, a1, b1);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                svmopa_za32_f32_m(2, pg, pg, a1, b2);
                svmopa_za32_f32_m(3, pg, pg, a1, b3);
                if (pend_dst) { svst1_f32_x4(pg4, pend_dst, pend); pend_dst = nullptr; }
                b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1); b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);
                svmopa_za32_f32_m(0, pg, pg, a2, b0);
                svmopa_za32_f32_m(1, pg, pg, a2, b1);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                svmopa_za32_f32_m(2, pg, pg, a2, b2);
                svmopa_za32_f32_m(3, pg, pg, a2, b3);
                if (go) {
                    pend = svld1_f32_x4(pg4, bs.src); pend_dst = bs.dst;
                    if (bs.p + 1 == np) { bs.drow += 64; bs.dst = bs.drow; } else bs.dst += bs.Kc64;
                    SP_BADV(bs.srow, bs.src, bs.p); --bs.left;
                }
                b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1); b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);
                svmopa_za32_f32_m(0, pg, pg, a3, b0);
                svmopa_za32_f32_m(1, pg, pg, a3, b1);
                a_x4 = svld1_f32_x4(pg4, pA); pA += 4 * SVL;
                svmopa_za32_f32_m(2, pg, pg, a3, b2);
                svmopa_za32_f32_m(3, pg, pg, a3, b3);
#if MAXMULSK_SP_MIXED
                asr.acc += asr.num;
                if (asr.acc >= asr.den) { asr.acc -= asr.den; if (asr.left) a_unit(asr); }
#endif
                a0 = svget4_f32(a_x4, 0); a1 = svget4_f32(a_x4, 1); a2 = svget4_f32(a_x4, 2); a3 = svget4_f32(a_x4, 3);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
            }
            {   // EPILOGUE: last group of 4, as v5.1 (no stream steps)
                svfloat32_t b0 = svget4_f32(b_x4, 0), b1 = svget4_f32(b_x4, 1), b2 = svget4_f32(b_x4, 2), b3 = svget4_f32(b_x4, 3);
                svmopa_za32_f32_m(0, pg, pg, a0, b0); svmopa_za32_f32_m(1, pg, pg, a0, b1);
                svmopa_za32_f32_m(2, pg, pg, a0, b2); svmopa_za32_f32_m(3, pg, pg, a0, b3);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1); b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);
                svmopa_za32_f32_m(0, pg, pg, a1, b0); svmopa_za32_f32_m(1, pg, pg, a1, b1);
                svmopa_za32_f32_m(2, pg, pg, a1, b2); svmopa_za32_f32_m(3, pg, pg, a1, b3);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1); b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);
                svmopa_za32_f32_m(0, pg, pg, a2, b0); svmopa_za32_f32_m(1, pg, pg, a2, b1);
                svmopa_za32_f32_m(2, pg, pg, a2, b2); svmopa_za32_f32_m(3, pg, pg, a2, b3);
                b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
                b0 = svget4_f32(b_x4, 0); b1 = svget4_f32(b_x4, 1); b2 = svget4_f32(b_x4, 2); b3 = svget4_f32(b_x4, 3);
                svmopa_za32_f32_m(0, pg, pg, a3, b0); svmopa_za32_f32_m(1, pg, pg, a3, b1);
                svmopa_za32_f32_m(2, pg, pg, a3, b2); svmopa_za32_f32_m(3, pg, pg, a3, b3);
            }
        }
        for (size_t k = K_main; k < K_curr; k++) {  // K tail (unused: K % 64 == 0 here)
            svfloat32_t a = svld1_f32(pg, pA); pA += SVL;
            svfloat32x4_t b_x4 = svld1_f32_x4(pg4, pB); pB += GS_B;
            svmopa_za32_f32_m(0, pg, pg, a, svget4_f32(b_x4, 0)); svmopa_za32_f32_m(1, pg, pg, a, svget4_f32(b_x4, 1));
            svmopa_za32_f32_m(2, pg, pg, a, svget4_f32(b_x4, 2)); svmopa_za32_f32_m(3, pg, pg, a, svget4_f32(b_x4, 3));
        }
        if (pend_dst) svst1_f32_x4(pg4, pend_dst, pend);
        bsr = bs;
    }

    // Serial finish of whatever a region's quota did not cover.
    __attribute__((always_inline)) static inline void b_flush(BStream& bs) __arm_streaming {
        const svcount_t pn = svptrue_c32();
        const size_t np = bs.np, Nst = bs.N;
        while (bs.left) {
            svst1_f32_x4(pn, bs.dst, svld1_f32_x4(pn, bs.src));
            if (bs.p + 1 == np) { bs.drow += 64; bs.dst = bs.drow; } else bs.dst += bs.Kc64;
            SP_BADV(bs.srow, bs.src, bs.p); --bs.left;
        }
    }
    __attribute__((always_inline)) static inline void a_flush(AStream& a) __arm_streaming { while (a.left) a_unit(a); }

    static BStream b_set(const float* B, size_t N, size_t kk, size_t kcl, size_t nn, size_t ncl, size_t Kc,
                         float* dst, uint64_t den) {
        BStream b{};
        b.np = ncl / 64; b.N = N; b.Kc64 = Kc * 64; b.left = kcl * b.np;
        b.srow = B + kk * N + nn; b.src = b.srow; b.drow = dst; b.dst = dst; b.p = 0;
        b.pf_srow = b.srow; b.pf_src = b.src; b.pf_p = 0;
        const size_t lead = std::min<size_t>(MAXMULSK_SP_PFDIST, b.left);
        for (size_t i = 0; i < lead; i++) { if (++b.pf_p == b.np) { b.pf_p = 0; b.pf_srow += N; b.pf_src = b.pf_srow; } else b.pf_src += 64; }
        b.pf_left = b.left - lead;
        b.num = b.left; b.den = den ? den : 1; b.acc = 0;
        if (b.num > b.den) b.num = b.den;  // at most one piece per iteration; the rest is flushed
        return b;
    }
    static AStream a_set(const float* A, size_t K, size_t mm, size_t mcl, size_t kk, size_t kcl, size_t Kc_pad,
                         float* dst, float* scr, uint64_t den) {
        AStream a{};
        a.abase = A + mm * K + kk; a.dst = dst; a.scr = scr; a.K = K; a.Kc_pad = Kc_pad;
        a.nslots = mcl / 16; a.nkb = kcl / 16; a.s = a.kb = a.st = 0; a.left = a.nslots * a.nkb * 8;
        a.num = a.left; a.den = den ? den : 1; a.acc = 0;
        if (a.num > a.den) a.num = a.den;
        return a;
    }

    // v5.1's compute_block with the stream kernel (the only change).
    __attribute__((always_inline)) static inline
    void compute_block_stream(float* C, size_t N, size_t mm, size_t mcl, size_t nn, size_t ncl, size_t kcl, bool first_k,
                              size_t Kc, size_t Kc_pad, float* packed_A, float* packed_B, PfCursor& pfa,
                              BStream& bs, AStream& as) __arm_streaming __arm_inout("za") {
        for (size_t nr = 0; nr < ncl; nr += 64) {
            float* const pB = packed_B + (nr / 64) * (Kc * 64);
            for (size_t ir = 0; ir < mcl; ir += 16) {
                float* const pA = packed_A + (ir / 16) * (Kc_pad * 16);
                float* const dstC = C + (mm + ir) * N + (nn + nr);
                svzero_za();
                if (!first_k) {
                    const size_t nir = ir + 16 < mcl ? ir + 16 : 0, nnr = ir + 16 < mcl ? nr : nr + 64;
                    if (nnr < ncl && nir + 16 <= mcl && nnr + 64 <= ncl)
                        prefetch_c_tile(C + (mm + nir) * N + (nn + nnr), N);
                }
                pf_issue(pfa);
                micro_kernel_stream(pA, pB, kcl, bs, as);
                if (!first_k) add_c_into_za(dstC, N);
                store_za(dstC, N);
            }
        }
    }
    // Iterations of micro_kernel_stream's K loop in one Mc round (its stream budget).
    static uint64_t round_iters(size_t mcl, size_t ncl, size_t kcl) { return (uint64_t)(mcl / 16) * (ncl / 64) * (kcl / 4 - 1); }

    __arm_locally_streaming __arm_new("za")
    __attribute__((noinline))
    static bool run_streaming_sp(const float* A, const float* B, float* C, size_t M, size_t K, size_t N,
                                 float* pA2[2], float* pB2[2], float* stage, float* scr,
                                 size_t Kc, size_t Nc, size_t Mc) {
        if (static_cast<size_t>(svcntsw()) != 16) return false;
        const size_t Kc_pad = ((Kc + 63) / 64) * 64;
        PfCursor pfa{};
        int cb = 0, ca = 0;
        // prologue: first block packed serially, as v5.1
        fuse_pack(A, B, K, N, std::min(Mc, M), 0, std::min(Nc, N), 0, std::min(Kc, K), Kc, Kc_pad, pA2[0], pB2[0], stage);
        bool first_round = true;
        for (size_t kk = 0; kk < K; kk += Kc) {
            const size_t kcl = std::min(Kc, K - kk);
            const bool first_k = (kk == 0);
            for (size_t nn = 0; nn < N; nn += Nc) {
                const size_t ncl = std::min(Nc, N - nn);
                // next (kk, nn) block, in loop order
                size_t kk2 = kk, nn2 = nn + Nc; bool has_next = true;
                if (nn2 >= N) { nn2 = 0; kk2 = kk + Kc; if (kk2 >= K) has_next = false; }
                const size_t kcl2 = has_next ? std::min(Kc, K - kk2) : 0, ncl2 = has_next ? std::min(Nc, N - nn2) : 0;
                uint64_t block_iters = 0;
                for (size_t mm = 0; mm < M; mm += Mc) block_iters += round_iters(std::min(Mc, M - mm), ncl, kcl);
                BStream bs = has_next ? b_set(B, N, kk2, kcl2, nn2, ncl2, Kc, pB2[cb ^ 1], block_iters) : BStream{};
                for (size_t mm = 0; mm < M; mm += Mc) {
                    const size_t mcl = std::min(Mc, M - mm);
                    AStream as{};
#if MAXMULSK_SP_MIXED
                    // next A block: next Mc round of this (kk, nn), else round 0 of the next block
                    const bool a_next = mm + Mc < M || has_next;
                    const size_t mm2 = mm + Mc < M ? mm + Mc : 0, kka = mm + Mc < M ? kk : kk2;
                    const size_t mcl2 = std::min(Mc, M - mm2), kcla = mm + Mc < M ? kcl : kcl2;
                    if (a_next) as = a_set(A, K, mm2, mcl2, kka, kcla, Kc_pad, pA2[ca ^ 1], scr, round_iters(mcl, ncl, kcl));
#else
                    if (!first_round) pack_A_block(A, K, mm, mcl, kk, kcl, Kc_pad, pA2[ca], stage);
#endif
                    first_round = false;
                    pf_next_a(pfa, A, M, K, N, Mc, Kc, Nc, kk, nn, mm, (mcl / 16) * (ncl / 64));
                    compute_block_stream(C, N, mm, mcl, nn, ncl, kcl, first_k, Kc, Kc_pad, pA2[ca], pB2[cb], pfa, bs, as);
#if MAXMULSK_SP_MIXED
                    a_flush(as);
                    if (a_next) ca ^= 1;
#endif
                }
                b_flush(bs);
                if (has_next) cb ^= 1;
            }
        }
        return true;
    }

    // One streaming region for the whole GEMM. The mm = 0 round is peeled out of
    // the Mc loop so the fused pack needs no branch: it runs exactly once per
    // (kk, nn), where both a fresh B block and a fresh A block are needed.
    __arm_locally_streaming __arm_new("za")
    __attribute__((noinline))
    static bool run_streaming(const float* A, const float* B, float* C,
                              size_t M, size_t K, size_t N,
                              float* packed_A, float* packed_B,
                              float* stage, float* scratch,
                              size_t Kc, size_t Nc, size_t Mc) {
        if (static_cast<size_t>(svcntsw()) != 16) return false;
        const size_t Kc_pad = ((Kc + 63) / 64) * 64;

        PfCursor pfa{};

        for (size_t kk = 0; kk < K; kk += Kc) {
            const size_t kcl = std::min(Kc, K - kk);
            const bool first_k = (kk == 0);
            for (size_t nn = 0; nn < N; nn += Nc) {
                const size_t ncl = std::min(Nc, N - nn);

                const size_t mcl0 = std::min(Mc, M);
                // Profiling scope pack_b here covers the WHOLE fused pack (B block plus
                // the mm = 0 A block); pack_a covers only the A-only packs below.
                MAXMULSK_HOOK_EVENT(pack_b);
                MAXMULSK_HOOK_BEGIN(pack_b);
                fuse_pack(A, B, K, N, mcl0, nn, ncl, kk, kcl, Kc, Kc_pad, packed_A, packed_B, stage);
                MAXMULSK_HOOK_END(pack_b);
                pf_next_a(pfa, A, M, K, N, Mc, Kc, Nc, kk, nn, 0, ((mcl0 + 15) / 16) * ((ncl + 63) / 64));
                compute_block(C, N, 0, mcl0, nn, ncl, kcl, first_k, Kc, Kc_pad, packed_A, packed_B, scratch, pfa);

                for (size_t mm = Mc; mm < M; mm += Mc) {
                    const size_t mcl = std::min(Mc, M - mm);
                    MAXMULSK_HOOK_EVENT(pack_a);
                    MAXMULSK_HOOK_BEGIN(pack_a);
                    pack_A_block(A, K, mm, mcl, kk, kcl, Kc_pad, packed_A, stage);
                    MAXMULSK_HOOK_END(pack_a);
                    pf_next_a(pfa, A, M, K, N, Mc, Kc, Nc, kk, nn, mm, ((mcl + 15) / 16) * ((ncl + 63) / 64));
                    compute_block(C, N, mm, mcl, nn, ncl, kcl, first_k, Kc, Kc_pad, packed_A, packed_B, scratch, pfa);
                }
            }
        }
        return true;
    }

    // Workspace layout shared by both entry points: packed A (Mc x Kc_pad), packed
    // B (Nc x Kc), the 16x64 staging block and the 16x64 C scratch -- each region rounded up to 64
    // bytes so every pointer handed to the streaming code is 64-byte aligned.
    struct Layout { size_t Kc, Nc, Mc, Kc_pad, a_bytes, b_bytes, tile_bytes, total; };
    static Layout layout(size_t M, size_t K, size_t N, const Blocking& b) {
        Layout l;
        l.Kc = std::min(b.Kc, K);
        l.Nc = std::min(b.Nc, ((N + 63) / 64) * 64);
        // Balanced N blocks (2026-11-28). Same block count as the plan's Nc, panels split
        // evenly, so no short N-tail block precedes a full one (the tail's ~1000 iterations could not
        // carry the next 4 MiB block: ~21 % of ds-id1's time went to b_flush).
        {
            const size_t panels = (N + 63) / 64, n_blocks = (N + l.Nc - 1) / l.Nc;
            l.Nc = (panels + n_blocks - 1) / n_blocks * 64;
        }
        l.Mc = std::min(b.Mc, ((M + 15) / 16) * 16);
        l.Kc_pad = ((l.Kc + 63) / 64) * 64;
        const auto r64 = [](size_t x) { return (x + 63) / 64 * 64; };
        l.a_bytes = r64(l.Mc * l.Kc_pad * sizeof(float));
        l.b_bytes = r64(l.Nc * l.Kc * sizeof(float));
        l.tile_bytes = 16 * 64 * sizeof(float);
        l.total = 2 * l.a_bytes + 2 * l.b_bytes + 2 * l.tile_bytes + 4096;  // stream-pack: two A, two B, transpose scratch
        return l;
    }

    size_t workspace_bytes(size_t M, size_t K, size_t N, const Blocking& b) {
        return fk_classify(M, K, N, b) == Support::Native ? layout(M, K, N, b).total : 0;
    }

    // Invariant: ws is 64-byte aligned and holds at least workspace_bytes() bytes;
    // nothing in it needs to be initialised (every packed slot and the staging
    // block are written before they are read, as in the allocating path).
    Support run_multiplication_ws(const float* A, const float* B, float* C,
                                  size_t M, size_t K, size_t N, const Blocking& b,
                                  void* ws, size_t ws_bytes) {
        const Support s = fk_classify(M, K, N, b);
        if (s != Support::Native) return s;
        if (M % 16 || N % 64 || K % 64) return Support::Unsupported;  // full tiles only (edges: future work)
        const Layout l = layout(M, K, N, b);
        if (!ws || ws_bytes < l.total || reinterpret_cast<uintptr_t>(ws) % 64 != 0) return Support::AllocationFailed;
        char* p = static_cast<char*>(ws);
        float* pA2[2] = {reinterpret_cast<float*>(p), reinterpret_cast<float*>(p + l.a_bytes)};
        float* pB2[2] = {reinterpret_cast<float*>(p + 2 * l.a_bytes), reinterpret_cast<float*>(p + 2 * l.a_bytes + l.b_bytes)};
        float* stage  = reinterpret_cast<float*>(p + 2 * l.a_bytes + 2 * l.b_bytes);
        float* scr    = reinterpret_cast<float*>(p + 2 * l.a_bytes + 2 * l.b_bytes + 2 * l.tile_bytes);
        return run_streaming_sp(A, B, C, M, K, N, pA2, pB2, stage, scr, l.Kc, l.Nc, l.Mc)
                   ? Support::Native : Support::UnsupportedVectorLength;
    }

    Blocking choose(size_t M, size_t K, size_t N) {
        (void)M; (void)K; (void)N;
        return Blocking{64, 1024, 1024};
    }

    Support run_multiplication(const float* A, const float* B, float* C,
                               size_t M, size_t K, size_t N) {
        // Qualified: Blocking is v4's type, so ADL would also find v4's overload.
        return MAXMULSK_SOLO_NS::run_multiplication(A, B, C, M, K, N, choose(M, K, N));
    }

    // Allocating entry point: one allocation per call, freed on return.
    Support run_multiplication(const float* A, const float* B, float* C,
                               size_t M, size_t K, size_t N, const Blocking& b) {
        const Support s = fk_classify(M, K, N, b);
        if (s != Support::Native) return s;
        const size_t bytes = layout(M, K, N, b).total;
        std::unique_ptr<char[], FreeDeleter> ws(static_cast<char*>(std::aligned_alloc(64, bytes)));
        if (!ws) return Support::AllocationFailed;
        return run_multiplication_ws(A, B, C, M, K, N, b, ws.get(), bytes);
    }

} // namespace MAXMULSK_SOLO_NS
