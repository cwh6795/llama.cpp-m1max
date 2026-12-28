#include "common.h"

constant bool FC_topk_moe_with_norm [[function_constant(FC_TOPK_MOE + 0)]];
constant int  FC_topk_moe_n_expert  [[function_constant(FC_TOPK_MOE + 1)]];
constant int  FC_topk_moe_top_k     [[function_constant(FC_TOPK_MOE + 2)]];
constant int  FC_topk_moe_gating    [[function_constant(FC_TOPK_MOE + 3)]];
constant bool FC_topk_moe_pbias     [[function_constant(FC_TOPK_MOE + 4)]];

constant int  FC_moe_reduce_n_expert_used [[function_constant(FC_MOE_REDUCE + 0)]];

// bitonic sort implementation following the CUDA kernels as reference
typedef void (argsort_t)(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_f32_i32(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    // bitonic sort
    const int col = tpitg[0];
    const int ib  = tgpig[0] / args.ne01;

    const int i00 = ib*ntg.x;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    // initialize indices
    shmem_i32[col] = i00 + col;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 2; k <= ntg.x; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    if (shmem_i32[col] >= args.ne00 ||
                       (shmem_i32[ixj] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                } else {
                    if (shmem_i32[ixj] >= args.ne00 ||
                       (shmem_i32[col] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int64_t i0 = ib*args.top_k;

    // copy the result to dst without the padding
    if (i0 + col < args.ne0 && col < args.top_k) {
        dst += i0 + args.ne0*i01 + args.ne0*args.ne1*i02 + args.ne0*args.ne1*args.ne2*i03;

        dst[col] = shmem_i32[col];
    }
}

template [[host_name("kernel_argsort_f32_i32_asc")]]  kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_f32_i32_desc")]] kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_DESC>;

typedef void (argsort_merge_t)(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_merge_f32_i32(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const int im  = tgpig[0] / args.ne01;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    const int start = im * (2 * args.len);

    const int len0 = MIN(args.len, MAX(0, args.ne0 - (int)(start)));
    const int len1 = MIN(args.len, MAX(0, args.ne0 - (int)(start + args.len)));

    const int total = len0 + len1;

    device const int32_t * tmp0 = tmp + start
        + i01*args.ne0
        + i02*args.ne0*args.ne01
        + i03*args.ne0*args.ne01*args.ne02;

    device const int32_t * tmp1 = tmp0 + args.len;

    dst += start
        + i01*args.top_k
        + i02*args.top_k*args.ne01
        + i03*args.top_k*args.ne01*args.ne02;

    device const float * src0_row = (device const float *)(src0
        + args.nb01*i01
        + args.nb02*i02
        + args.nb03*i03);

    if (total == 0) {
        return;
    }

    const int chunk = (total + ntg.x - 1) / ntg.x;

    const int k0 = tpitg.x * chunk;
    const int k1 = MIN(MIN(k0 + chunk, total), args.top_k);

    if (k0 >= args.top_k) {
        return;
    }

    if (k0 >= total) {
        return;
    }

    int low  = k0 > len1 ? k0 - len1 : 0;
    int high = MIN(k0, len0);

    // binary-search partition (i, j) such that i + j = k
    while (low < high) {
        const int mid = (low + high) >> 1;

        const int32_t idx0 = tmp0[mid];
        const int32_t idx1 = tmp1[k0 - mid - 1];

        const float val0 = src0_row[idx0];
        const float val1 = src0_row[idx1];

        bool take_left;
        if (order == GGML_SORT_ORDER_ASC) {
            take_left = (val0 <= val1);
        } else {
            take_left = (val0 >= val1);
        }

        if (take_left) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    int i = low;
    int j = k0 - i;

    // keep the merge fronts into registers
    int32_t idx0 = 0;
    float   val0 = 0.0f;
    if (i < len0) {
        idx0 = tmp0[i];
        val0 = src0_row[idx0];
    }

    int32_t idx1 = 0;
    float   val1 = 0.0f;
    if (j < len1) {
        idx1 = tmp1[j];
        val1 = src0_row[idx1];
    }

    for (int k = k0; k < k1; ++k) {
        int32_t out_idx;

        if (i >= len0) {
            while (k < k1) {
                dst[k++] = tmp1[j++];
            }
            break;
        } else if (j >= len1) {
            while (k < k1) {
                dst[k++] = tmp0[i++];
            }
            break;
        } else {
            bool take_left;

            if (order == GGML_SORT_ORDER_ASC) {
                take_left = (val0 <= val1);
            } else {
                take_left = (val0 >= val1);
            }

            if (take_left) {
                out_idx = idx0;
                ++i;
                if (i < len0) {
                    idx0 = tmp0[i];
                    val0 = src0_row[idx0];
                }
            } else {
                out_idx = idx1;
                ++j;
                if (j < len1) {
                    idx1 = tmp1[j];
                    val1 = src0_row[idx1];
                }
            }
        }

        dst[k] = out_idx;
    }
}

template [[host_name("kernel_argsort_merge_f32_i32_asc")]]  kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_merge_f32_i32_desc")]] kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_DESC>;

static inline uint ggml_top_k_f2ui(float x) {
    uint y = as_type<uint>(x);
    if ((y & 0x80000000u) != 0u) {
        y ^= 0xFFFFFFFFu; // negative floats: flip all bits
    } else {
        y |= 0x80000000u; // positive floats: set the sign bit
    }
    return y;
}

kernel void kernel_top_k_f32_i32(
        constant   ggml_metal_kargs_top_k & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup atomic_uint * histo     [[threadgroup(0)]],
        threadgroup        uint * sh_bucket [[threadgroup(1)]],
        threadgroup        uint * sh_above  [[threadgroup(2)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const uint ncols = args.ne00;
    const uint top_k = args.top_k;
    const uint i01   = tgpig[0];
    const uint i02   = tgpig[1];
    const uint i03   = tgpig[2];

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    device int32_t * dst_row = dst + top_k*(i01 + args.ne01*i02 + args.ne01*args.ne02*i03);

    const uint tid = tpitg.x;
    const uint ntg_x = ntg.x;

    uint prefix  = 0;     // fixed high bits of the threshold key
    uint desired = top_k; // count still needed from the candidate range

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < 256; i += ntg_x) {
            atomic_store_explicit(&histo[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hi_mask   = (shift + 8 >= 32) ? 0u : (0xFFFFFFFFu << uint(shift + 8));
        const uint prefix_hi = prefix & hi_mask;

        for (uint i = tid; i < ncols; i += ntg_x) {
            const uint key = ggml_top_k_f2ui(src0_row[i]);
            if ((key & hi_mask) == prefix_hi) {
                atomic_fetch_add_explicit(&histo[(key >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // top-down scan for the bucket holding the k-th value: each lane of the first
        // simdgroup sums 8 bins, the lane whose range reaches desired scans its own bins
        if (tid < 32) {
            const uint top = 255 - 8*tid;

            uint c[8];
            uint sum = 0;
            for (uint j = 0; j < 8; ++j) {
                c[j] = atomic_load_explicit(&histo[top - j], memory_order_relaxed);
                sum += c[j];
            }
            uint acc = simd_prefix_exclusive_sum(sum);

            const simd_vote::vote_t hit = simd_vote::vote_t(simd_ballot(acc + sum >= desired));
            if (tid == (uint) ctz(hit)) {
                uint b = top;
                for (uint j = 0; j < 8; ++j) {
                    if (acc + c[j] >= desired) {
                        b = top - j;
                        break;
                    }
                    acc += c[j];
                }
                *sh_bucket = b;
                *sh_above  = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix  |= *sh_bucket << uint(shift);
        desired -= *sh_above;

        // ensure every thread has consumed sh_bucket/sh_above before the next pass
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // deterministic compaction: rank the kept elements by column order, so the
    // result does not depend on the thread scheduling
    const uint threshold = prefix;

    // each warp scans a contiguous chunk of the row, and the lanes of the warp
    // interleave within the chunk with stride 32 to keep the accesses coalesced
    const uint lane  = tid & 31u;
    const uint wg    = tid >> 5u;
    const uint nw    = ntg_x >> 5u;
    const uint wlo   = wg*((ncols + nw - 1) / nw);
    const uint whi   = MIN(wlo + (ncols + nw - 1) / nw, ncols);
    const uint wlen  = wlo < whi ? whi - wlo : 0;
    const uint nstep = (wlen + 31) >> 5;

    uint ca = 0; // elements above the threshold in this lane's substream
    uint ct = 0; // elements tied with the threshold in this lane's substream
    for (uint i = wlo + lane; i < whi; i += 32u) {
        const uint key = ggml_top_k_f2ui(src0_row[i]);
        ca += (key >  threshold) ? 1u : 0u;
        ct += (key == threshold) ? 1u : 0u;
    }

    // per-warp totals into the now unused histogram, so that the first warp can
    // compute the exclusive base of each warp with a scan across its lanes
    const uint wca = simd_sum(ca);
    const uint wct = simd_sum(ct);
    if (lane == 0) {
        atomic_store_explicit(&histo[wg],      wca, memory_order_relaxed);
        atomic_store_explicit(&histo[32 + wg], wct, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32) {
        const bool valid = tid < nw;
        const uint sa = valid ? atomic_load_explicit(&histo[tid],      memory_order_relaxed) : 0u;
        const uint st = valid ? atomic_load_explicit(&histo[32 + tid], memory_order_relaxed) : 0u;
        const uint ea = simd_prefix_exclusive_sum(sa);
        const uint et = simd_prefix_exclusive_sum(st);
        if (valid) {
            atomic_store_explicit(&histo[tid],      ea, memory_order_relaxed);
            atomic_store_explicit(&histo[32 + tid], et, memory_order_relaxed);
        }
        const uint ta = simd_sum(sa);
        const uint tt = simd_sum(st);
        if (tid == 0) {
            *sh_bucket = ta; // total above the threshold
            *sh_above  = tt; // total tied with the threshold
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint above_total = *sh_bucket;
    const uint tie_total   = *sh_above;
    const uint base_wa = atomic_load_explicit(&histo[wg],      memory_order_relaxed);
    const uint base_wt = above_total + atomic_load_explicit(&histo[32 + wg], memory_order_relaxed);

    // the lanes write their kept elements at lane-major ranks, which does not
    // depend on the thread scheduling. with more tied candidates than remaining
    // slots, the ties are instead ranked in column order with a per-step
    // cross-lane scan, so that the lowest tied indices are the ones kept
    const uint excl_a = simd_prefix_exclusive_sum(ca);
    const uint excl_t = simd_prefix_exclusive_sum(ct);

    if (tie_total <= top_k - above_total) {
        uint na = 0;
        uint nt = 0;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            const uint key = ggml_top_k_f2ui(src0_row[i]);
            if (key > threshold) {
                dst_row[base_wa + excl_a + na] = (int32_t) i;
                ++na;
            } else if (key == threshold) {
                dst_row[base_wt + excl_t + nt] = (int32_t) i;
                ++nt;
            }
        }
    } else {
        uint na = 0;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            if (ggml_top_k_f2ui(src0_row[i]) > threshold) {
                dst_row[base_wa + excl_a + na] = (int32_t) i;
                ++na;
            }
        }

        uint tt = 0; // tied elements in the earlier steps of this warp
        for (uint s = 0; s < nstep; ++s) {
            const uint i   = wlo + 32u*s + lane;
            const bool ok  = i < whi;
            const bool t   = ok && ggml_top_k_f2ui(src0_row[i]) == threshold;
            const uint pos = base_wt + tt + simd_prefix_exclusive_sum((uint) t);
            if (t && pos < top_k) {
                dst_row[pos] = (int32_t) i;
            }
            tt += simd_sum((uint) t);
        }
    }
}

// streams[3, n] = mix[3, 3]*streams[3, n] + w[3]*update[n], 4 columns per thread
kernel void kernel_stream_write_f32(
        device const void          * mix,
        device const packed_float4 * src,
        device const float         * w,
        device const packed_float4 * upd,
        device       packed_float4 * dst,
        constant     int           & mix_bf16,
        uint tpig[[thread_position_in_grid]]) {
    // the bf16 values are widened exactly, all the math is in f32
    float m[9];
    FOR_UNROLL (short i = 0; i < 9; ++i) {
        m[i] = mix_bf16 ? as_type<float>((uint) ((device const ushort *) mix)[i] << 16) : ((device const float *) mix)[i];
    }

    const float4 s0 = src[3*tpig + 0];
    const float4 s1 = src[3*tpig + 1];
    const float4 s2 = src[3*tpig + 2];

    const float4 u = upd[tpig];

    const float4 x = float4(s0[0], s0[3], s1[2], s2[1]);
    const float4 y = float4(s0[1], s1[0], s1[3], s2[2]);
    const float4 z = float4(s0[2], s1[1], s2[0], s2[3]);

    const float4 a = (m[0]*x + m[1]*y + m[2]*z) + w[0]*u;
    const float4 b = (m[3]*x + m[4]*y + m[5]*z) + w[1]*u;
    const float4 c = (m[6]*x + m[7]*y + m[8]*z) + w[2]*u;

    dst[3*tpig + 0] = float4(a[0], b[0], c[0], a[1]);
    dst[3*tpig + 1] = float4(b[1], c[1], a[2], b[2]);
    dst[3*tpig + 2] = float4(c[2], a[3], b[3], c[3]);
}

// top-k of a single long row, split over many threadgroups
// same radix-select and same selected set as kernel_top_k_f32_i32, the kept elements are written in column order
//
// tmp: state [8][2], histograms [4][n_tg][256], counts [n_tg*8][2]
#define TKS_NSG 8   // simdgroups per threadgroup
#define TKS_NB  128 // elements per step of a simdgroup

static inline uint4 ggml_top_k_f2ui4(uint4 y) {
    return select(y | 0x80000000u, ~y, (y & 0x80000000u) != 0u);
}

static inline device uint * top_k_split_histo_ptr(device uint * tmp, int n_tg, int pass, int itg) {
    return tmp + 16 + (pass*n_tg + itg)*256;
}

// high bits of the threshold key and the count still needed, from the histograms of the previous pass
static inline uint2 top_k_split_state(
        constant ggml_metal_kargs_top_k_split & args,
        device uint * tmp,
        threadgroup uint * h,
        threadgroup uint * res,
        int pass,
        uint itg,
        ushort tid) {
    if (pass == 0) {
        return uint2(0, args.top_k);
    }

    // the state of the first pass is constant and not stored
    const uint2 prev = pass == 1 ? uint2(0, args.top_k) : uint2(tmp[2*(pass - 1)], tmp[2*(pass - 1) + 1]);

    uint sum = 0;
    for (int i = 0; i < args.n_tg; ++i) {
        sum += top_k_split_histo_ptr(tmp, args.n_tg, pass - 1, i)[tid];
    }
    h[tid] = sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32) {
        const uint top = 255 - 8*tid;

        uint s = 0;
        for (uint j = 0; j < 8; ++j) {
            s += h[top - j];
        }

        uint acc = simd_prefix_exclusive_sum(s);

        if (acc < prev[1] && acc + s >= prev[1]) {
            for (uint j = 0; j < 8; ++j) {
                if (acc + h[top - j] >= prev[1]) {
                    res[0] = top - j;
                    res[1] = acc;
                    break;
                }
                acc += h[top - j];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint2 cur = uint2(prev[0] | (res[0] << uint(32 - 8*pass)), prev[1] - res[1]);

    if (itg == 0 && tid == 0) {
        tmp[2*pass]     = cur[0];
        tmp[2*pass + 1] = cur[1];
    }

    return cur;
}

kernel void kernel_top_k_split_histo(
        constant ggml_metal_kargs_top_k_split & args,
        device const packed_uint4 * src0,
        device uint * tmp,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup uint h[256];
    threadgroup uint res[2];
    threadgroup atomic_uint histo[256];

    const int pass = args.pass;

    const uint2 state = top_k_split_state(args, tmp, h, res, pass, tgpig.x, tiitg);

    const uint shift   = 24 - 8*pass;
    const uint hi_mask = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));

    atomic_store_explicit(&histo[tiitg], 0u, memory_order_relaxed);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb  = args.ne00/TKS_NB;
    const int nsg = args.n_tg*TKS_NSG;
    const int isg = tgpig.x*TKS_NSG + sgitg;

    for (int b = (nb*isg)/nsg; b < (nb*(isg + 1))/nsg; ++b) {
        const uint4 key = ggml_top_k_f2ui4(uint4(src0[b*(TKS_NB/4) + tiisg]));
        const bool4 ok  = (key & hi_mask) == state[0];
        const uint4 bin = (key >> shift) & 0xFFu;

        // most often all elements share the high bits
        const uint first = simd_broadcast_first(bin[0]);
        if (simd_all(all(ok) && all(bin == first))) {
            if (tiisg == 0) {
                atomic_fetch_add_explicit(&histo[first], (uint) TKS_NB, memory_order_relaxed);
            }
            continue;
        }

        FOR_UNROLL (short i = 0; i < 4; ++i) {
            if (ok[i]) {
                atomic_fetch_add_explicit(&histo[bin[i]], 1u, memory_order_relaxed);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    top_k_split_histo_ptr(tmp, args.n_tg, pass, tgpig.x)[tiitg] = atomic_load_explicit(&histo[tiitg], memory_order_relaxed);
}

kernel void kernel_top_k_split_count(
        constant ggml_metal_kargs_top_k_split & args,
        device const packed_uint4 * src0,
        device uint * tmp,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup uint h[256];
    threadgroup uint res[2];

    const uint threshold = top_k_split_state(args, tmp, h, res, 4, tgpig.x, tiitg)[0];

    const int nb  = args.ne00/TKS_NB;
    const int nsg = args.n_tg*TKS_NSG;
    const int isg = tgpig.x*TKS_NSG + sgitg;

    uint4 ca = 0; // above the threshold
    uint4 ct = 0; // tied with the threshold

    for (int b = (nb*isg)/nsg; b < (nb*(isg + 1))/nsg; ++b) {
        const uint4 key = ggml_top_k_f2ui4(uint4(src0[b*(TKS_NB/4) + tiisg]));

        ca += select(uint4(0), uint4(1), key >  threshold);
        ct += select(uint4(0), uint4(1), key == threshold);
    }

    const uint sa = simd_sum(ca[0] + ca[1] + ca[2] + ca[3]);
    const uint st = simd_sum(ct[0] + ct[1] + ct[2] + ct[3]);

    if (tiisg == 0) {
        device uint * counts = top_k_split_histo_ptr(tmp, args.n_tg, 4, 0);

        counts[2*isg]     = sa;
        counts[2*isg + 1] = st;
    }
}

kernel void kernel_top_k_split_write(
        constant ggml_metal_kargs_top_k_split & args,
        device const packed_uint4 * src0,
        device uint * tmp,
        device int32_t * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint threshold = tmp[8];

    device const uint * counts = top_k_split_histo_ptr(tmp, args.n_tg, 4, 0);

    const int nb  = args.ne00/TKS_NB;
    const int nsg = args.n_tg*TKS_NSG;
    const int isg = tgpig.x*TKS_NSG + sgitg;

    uint3 acc = 0; // above before this simdgroup, tied before this simdgroup, above in total
    for (int i = tiisg; i < nsg; i += 32) {
        acc[0] += i < isg ? counts[2*i]     : 0;
        acc[1] += i < isg ? counts[2*i + 1] : 0;
        acc[2] += counts[2*i];
    }

    uint pos_a = simd_sum(acc[0]);
    uint pos_t = simd_sum(acc[1]) + simd_sum(acc[2]);

    for (int b = (nb*isg)/nsg; b < (nb*(isg + 1))/nsg; ++b) {
        const uint4 key = ggml_top_k_f2ui4(uint4(src0[b*(TKS_NB/4) + tiisg]));

        const bool4 fa = key >  threshold;
        const bool4 ft = key == threshold;

        if (!simd_any(any(fa || ft))) {
            continue;
        }

        const uint na = (uint) fa[0] + (uint) fa[1] + (uint) fa[2] + (uint) fa[3];
        const uint nt = (uint) ft[0] + (uint) ft[1] + (uint) ft[2] + (uint) ft[3];

        uint ja = pos_a + simd_prefix_exclusive_sum(na);
        uint jt = pos_t + simd_prefix_exclusive_sum(nt);

        FOR_UNROLL (short i = 0; i < 4; ++i) {
            const int32_t col = b*TKS_NB + tiisg*4 + i;

            if (fa[i]) {
                dst[ja++] = col;
            } else if (ft[i]) {
                // with more ties than remaining slots, the lowest indices are kept
                if (jt < (uint) args.top_k) {
                    dst[jt] = col;
                }
                ++jt;
            }
        }

        pos_a += simd_sum(na);
        pos_t += simd_sum(nt);
    }
}

#undef TKS_NSG
#undef TKS_NB

// fused SOFT_MAX or sqrt(softplus) + top-k + GET_ROWS (+ optional norm/scale) for MoE routing.
// One SIMDgroup handles one token row; n_expert is limited to 1024 by the host.
kernel void kernel_topk_moe_f32(
        constant   ggml_metal_kargs_topk_moe & args,
        device const char * src0,
        device       float * weights,
        device      int32_t * ids,
        device const float * probs_bias,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const int row = (int) tgpig.x;
    if (row >= args.ne01) {
        return;
    }

    const int n_expert   = FC_topk_moe_n_expert;
    const int top_k      = FC_topk_moe_top_k;
    const int lane       = (int) tiisg;
    const int n_per_lane = (n_expert + 31) / 32;

    device const float * logits_row = (device const float *) (src0 + row * args.nb01);
    device       float * weights_row = weights + row * top_k;
    device      int32_t * ids_row   = ids + row * (args.nb1_ids / sizeof(int32_t));

    float wt[32];
    float output_weights[32];
    FOR_UNROLL (int i = 0; i < 32; ++i) {
        wt[i]            = -INFINITY;
        output_weights[i] = 0.0f;
    }

    for (int i = lane; i < n_expert; i += 32) {
        const float v = logits_row[i];
        wt[i / 32] = isnan(v) ? -FLT_MAX : v;
    }

    if (FC_topk_moe_gating == 1) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const float v = wt[i];
            wt[i] = sqrt(v > 20.0f ? v : log(1.0f + exp(v)));
        }
    } else if (FC_topk_moe_gating == 2) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] = 1.0f / (1.0f + exp(-wt[i]));
        }
    } else {
        // softmax over the expert logits
        float max_val = -INFINITY;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            max_val = max(max_val, wt[i]);
        }
        max_val = simd_max(max_val);

        float sum_val = 0.0f;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] = exp(wt[i] - max_val);
            sum_val += wt[i];
        }
        sum_val = simd_sum(sum_val);

        const float inv_sum = 1.0f / sum_val;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] *= inv_sum;
        }
    }

    // the ranking keys add the selection bias, the output weights stay unbiased
    float sel[32];
    if (FC_topk_moe_pbias) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int expert = lane + i * 32;
            sel[i] = expert < n_expert ? wt[i] + probs_bias[expert] : -INFINITY;
        }
    }

    float wt_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_val  = -INFINITY;
        float best_key  = -INFINITY;
        int   best_expert = -1;

        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int   expert = lane + i * 32;
            const float key    = FC_topk_moe_pbias ? sel[i] : wt[i];
            if (expert < n_expert && (key > best_key || (key == best_key && expert < best_expert))) {
                best_val    = wt[i];
                best_key    = key;
                best_expert = expert;
            }
        }

        FOR_UNROLL (int mask = 16; mask > 0; mask >>= 1) {
            const float val    = simd_shuffle_xor(best_val, mask);
            const float key    = simd_shuffle_xor(best_key, mask);
            const int   expert = simd_shuffle_xor(best_expert, mask);
            if (key > best_key || (key == best_key && expert < best_expert)) {
                best_val    = val;
                best_key    = key;
                best_expert = expert;
            }
        }

        if ((best_expert & 31) == lane) {
            wt[best_expert / 32] = -INFINITY;
            if (FC_topk_moe_pbias) {
                sel[best_expert / 32] = -INFINITY;
            }
        }

        if ((k & 31) == lane) {
            output_weights[k / 32] = best_val;
        }

        if ((best_expert & 31) == lane) {
            ids_row[k] = best_expert;
            if (FC_topk_moe_with_norm) {
                wt_sum += best_val;
            }
        }
    }

    if (FC_topk_moe_with_norm) {
        wt_sum = simd_sum(wt_sum);
        wt_sum = max(wt_sum, args.clamp) + args.bias;
        const float inv = 1.0f / wt_sum;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            output_weights[i] *= inv;
        }
    }

    FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
        const int idx = i * 32 + lane;
        if (idx < top_k) {
            weights_row[idx] = output_weights[i] * args.scale;
        }
    }
}

// fused MoE expert weighting + reduction: weighted = sum(experts[e] * weights[e]).
// The host guarantees all tensors are contiguous F32.
kernel void kernel_moe_reduce_f32(
        constant   ggml_metal_kargs_moe_reduce & args,
        device const float * experts,
        device const float * weights,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t token = tgpig.x;
    const int64_t col   = (int64_t) tgpig.y * ntg.x + tpitg.x;
    if (token >= args.ne02 || col >= args.ne00) {
        return;
    }

    const int n_expert_used = FC_moe_reduce_n_expert_used;

    const int64_t base = token * (int64_t) n_expert_used * args.ne00 + col;
    float sum = 0.0f;
    FOR_UNROLL (int e = 0; e < n_expert_used; ++e) {
        sum += experts[base + e * args.ne00] * weights[token * n_expert_used + e];
    }
    dst[token * args.ne00 + col] = sum;
}
