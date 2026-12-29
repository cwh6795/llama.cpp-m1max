#include "common.h"
#include "dequantize.h"

// dequantize a quantized KV cache tensor to contiguous F16 before running the F16 flash attention kernels
// - one thread per block; dispatched separately for K and V
// - ref: https://github.com/ggml-org/llama.cpp/pull/27390
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_kv_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char * x,
        device       half * x_dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/QK;
    const uint i0 = gid%nb;
    uint ib       = gid/nb;
    const uint i1 = ib%args.ne1;
    ib /= args.ne1;
    const uint i2 = ib%args.ne2;
    const uint i3 = ib/args.ne2;

    const uint64_t offs = i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    device const block_t * src = (device const block_t *) (x + offs);
    device half4 * dst = (device half4 *) x_dst + (QK/4)*gid;

    for (short i = 0; i < QK/16; ++i) {
        float4x4 reg;
        deq_t4x4(src, i, reg);
        dst[4*i + 0] = (half4) reg[0];
        dst[4*i + 1] = (half4) reg[1];
        dst[4*i + 2] = (half4) reg[2];
        dst[4*i + 3] = (half4) reg[3];
    }
}

typedef decltype(kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_kv_f16_t;

template [[host_name("kernel_flash_attn_ext_kv_q4_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_kv_q4_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_kv_q5_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_kv_q5_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_kv_q8_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>;

// gather the K/V cache rows referenced by the kv_rows lists into contiguous buffers
// - one threadgroup per (row, stream); the attention is then run as a standard dense op over the
//   gathered rows, which avoids the per-tile K/V gather in the main kernels
// - negative rows are padding: filled with zeros, their mask entries are -INF so they contribute nothing
// - T is the K/V cache type, or F16 for the dequantized scratch
template <typename T>
kernel void kernel_flash_attn_ext_rows(
        constant ggml_metal_kargs_flash_attn_ext_rows & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int64_t i1 = tgpig[0]; // row index
    const int64_t i3 = tgpig[1]; // stream

    const int64_t row = rows[i1 + i3*args.ne11];

    // gathered layout: [DK, n_rows, n_head_kv, n_streams] and [DV, n_rows, n_head_kv, n_streams]
    device T4 * k_dst = (device T4 *) (dst + i3*args.ne_12_2*args.ne11*args.ne10*sizeof(T));
    device T4 * v_dst = (device T4 *) (dst + args.v_off + i3*args.ne_12_2*args.ne11*args.ne20*sizeof(T));

    // note: the K/V cache is shared by all streams (ne13 = ne23 = 1), the row list selects the rows
    // each thread copies up to 4 T4 values (32 bytes) to keep the memory transactions large

    // K: all heads of this row
    {
        const int64_t per_head = args.ne10/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = k_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (k_src + row*args.nb11 + i2*args.nb12) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }

    // V: all heads of this row
    {
        const int64_t per_head = args.ne20/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = v_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (v_src + row*args.nb21 + i2*args.nb22) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_rows<half>) kernel_flash_attn_ext_rows_t;

template [[host_name("kernel_flash_attn_ext_rows_f16")]]  kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_rows_bf16")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<bfloat>;
#endif
template [[host_name("kernel_flash_attn_ext_rows_f8_e4m3")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<uint8_t>;

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];
constant bool FC_flash_attn_ext_pad_has_rows [[function_constant(FC_FLASH_ATTN_EXT_PAD + 1)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// pad the last chunk of C elements of k and v into a an extra pad buffer
// - with kv_rows, the rows of the last chunk are gathered through the row list (the K/V cache is shared by all streams)
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        device const int  * rows,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        // the row list of this stream selects the K/V cache rows of the last chunk
        // note: the cache rows can span all K/V heads, so only the per-head bytes are copied
        const int64_t ic  = ic0 + i1;
        const int64_t row = FC_flash_attn_ext_pad_has_rows && ic < args.ne11 ? rows[ic + (int64_t) i3*args.ne11] : -1;

        const bool pad = FC_flash_attn_ext_pad_has_rows ? row < 0 : i1 >= icp;

        const uint64_t nb_k = FC_flash_attn_ext_pad_has_rows && args.nb12 < args.nb11 ? args.nb12 : args.nb11;
        const uint64_t nb_v = FC_flash_attn_ext_pad_has_rows && args.nb22 < args.nb21 ? args.nb22 : args.nb21;

        if (pad) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            device const char * k_src = FC_flash_attn_ext_pad_has_rows
                ? k + (int64_t) row*args.nb11 + args.nb12*i2
                : k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
            device const char * v_src = FC_flash_attn_ext_pad_has_rows
                ? v + (int64_t) row*args.nb21 + args.nb22*i2
                : v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 || i1*Q + Q > args.ne31 ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}
// compress the finite entries of each KQ mask row into a list of KV indices (ascending order),
// padded with -1 up to n_kv_max_padded (a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG)
// one threadgroup per mask row; the mask remains the single source of truth for the values
// sparse attention with matrix multiplications
//
// each threadgroup computes 16 heads of a single token. K, V and the mask have no head dimension, so the KV rows in the
// index list of the token are the same for all heads: they are gathered once and multiplied with all heads together
//
//   for each chunk of 128 listed rows:
//     P = Q*K^T              the simdgroups split the rows
//     online softmax of P    the simdgroups split the heads
//     O = diag(ms)*O + P*V   the simdgroups split the columns of V, O stays in registers
//
// same number formats as kernel_flash_attn_ext_vec: Q, K, V are f16, everything else is f32
// attention without a mask: larger tiles than kernel_flash_attn_ext, so the K and V rows are read fewer times
// NQ queries, C cells per step, NSG simdgroups. each simdgroup computes C/NSG columns of Q*K^T
// and D/NSG columns of the result, which stay in registers
template<short D, short NQ, short C, short NSG>
kernel void kernel_flash_attn_ext_dense_mm_f16(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NB = NQ/8;       // blocks of 8 queries
    constexpr short NO = D/(8*NSG);  // blocks of 8 result columns per simdgroup
    constexpr short NK = C/(8*NSG);  // blocks of 8 cells per simdgroup
    constexpr short NR = NQ/NSG;     // softmax rows per simdgroup
    constexpr short NW = C/32;

    const int iq1 = tgpig[0]*NQ;
    const int iq2 = tgpig[1];
    const int iq3 = tgpig[2];

    const int ikv2 = iq2/(args.ne02/args.ne_12_2);
    const int ikv3 = iq3/(args.ne03/args.ne_12_3);

    q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;
    k += ikv2*args.nb12 + ikv3*args.nb13;
    v += ikv2*args.nb22 + ikv3*args.nb23;

    threadgroup float * sp = (threadgroup float *) (shmem);           // [NQ][C]
    threadgroup float * sd = (threadgroup float *) (sp + NQ*C);       // [NB][8][8] diagonal
    threadgroup int   * sf = (threadgroup int   *) (sd + NB*64);      // [8] the reference has changed
    threadgroup half  * sq = (threadgroup half  *) (sf + 8);          // [NQ][D]

    for (short i = tiitg; i < NQ*D/4; i += 32*NSG) {
        const short iq = i/(D/4);

        ((threadgroup half4 *) sq)[i] = iq1 + iq < args.ne01 ? (half4) ((device const float4 *) (q + iq*args.nb01))[i%(D/4)] : 0.0h;
    }

    for (short i = tiitg; i < NB*64; i += 32*NSG) {
        sd[i] = 0.0f;
    }

    simdgroup_float8x8 lo[NB][NO];
    FOR_UNROLL (short b = 0; b < NB; ++b) {
        FOR_UNROLL (short c = 0; c < NO; ++c) {
            lo[b][c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    // M is a reference, not the exact maximum: it is moved only when the scores grow far above it
    float S[NR];
    float M[NR];
    FOR_UNROLL (short j = 0; j < NR; ++j) {
        S[j] = 0.0f;
        M[j] = -FLT_MAX;
    }

    const ulong nk = args.ns10;
    const ulong nv = args.ns20;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ic0 = 0; ic0 < args.ne11; ic0 += C) {
        // the last step is moved back to stay inside of the cache, its first cells are already done
        const int   ic   = min(ic0, args.ne11 - C);
        const short skip = ic0 - ic;

        // P = Q*K^T
        {
            device const half * pk = (device const half *) (k + (ic + sgitg*(C/NSG))*args.nb11);

            simdgroup_float8x8 mp[NB][NK];
            FOR_UNROLL (short b = 0; b < NB; ++b) {
                FOR_UNROLL (short c = 0; c < NK; ++c) {
                    mp[b][c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }

            #pragma unroll(4)
            for (short i = 0; i < D/8; ++i) {
                simdgroup_half8x8 mk[NK];

                FOR_UNROLL (short c = 0; c < NK; ++c) {
                    simdgroup_load(mk[c], pk + 8*i + c*8*nk, nk, 0, true);
                }

                FOR_UNROLL (short b = 0; b < NB; ++b) {
                    simdgroup_half8x8 mq;
                    simdgroup_load(mq, sq + b*8*D + 8*i, D);

                    FOR_UNROLL (short c = 0; c < NK; ++c) {
                        simdgroup_multiply_accumulate(mp[b][c], mq, mk[c], mp[b][c]);
                    }
                }
            }

            FOR_UNROLL (short b = 0; b < NB; ++b) {
                FOR_UNROLL (short c = 0; c < NK; ++c) {
                    simdgroup_store(mp[b][c], sp + b*8*C + sgitg*(C/NSG) + c*8, C);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (skip > 0) {
            for (short i = tiitg; i < NQ*C; i += 32*NSG) {
                if (i%C < skip) {
                    sp[i] = -INFINITY;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // softmax
        int moved = 0;

        FOR_UNROLL (short j = 0; j < NR; ++j) {
            const short jj = sgitg*NR + j;

            threadgroup float * p = sp + jj*C + tiisg;

            float e[NW];
            float mx = -INFINITY;

            FOR_UNROLL (short c = 0; c < NW; ++c) {
                e[c] = p[c*32]*args.scale;
                mx   = max(mx, e[c]);
            }

            mx = simd_max(mx);

            float ms = 1.0f;
            if (mx > M[j] + 32.0f) {
                ms    = exp(M[j] - mx);
                M[j]  = mx;
                moved = 1;
            }

            float sum = 0.0f;
            FOR_UNROLL (short c = 0; c < NW; ++c) {
                e[c] = exp(e[c] - M[j]);
                sum += e[c];

                p[c*32] = e[c];
            }

            S[j] = S[j]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sd[(jj/8)*64 + (jj%8)*9] = ms;
            }
        }

        if (tiisg == 0) {
            sf[sgitg] = moved;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        int any = 0;
        FOR_UNROLL (short i = 0; i < NSG; ++i) {
            any |= sf[i];
        }

        if (ic0 > 0 && any) {
            FOR_UNROLL (short b = 0; b < NB; ++b) {
                simdgroup_float8x8 md;
                simdgroup_load(md, sd + b*64, 8);

                FOR_UNROLL (short c = 0; c < NO; ++c) {
                    simdgroup_multiply(lo[b][c], md, lo[b][c]);
                }
            }
        }

        // O += P*V
        {
            device const half * pv = (device const half *) (v + ic*args.nb21) + sgitg*(D/NSG);

            #pragma unroll(2)
            for (short r = 0; r < C/8; ++r) {
                simdgroup_half8x8  mv[NO];
                simdgroup_float8x8 mp[NB];

                FOR_UNROLL (short c = 0; c < NO; ++c) {
                    simdgroup_load(mv[c], pv + r*8*nv + c*8, nv);
                }

                FOR_UNROLL (short b = 0; b < NB; ++b) {
                    simdgroup_load(mp[b], sp + b*8*C + r*8, C);
                }

                FOR_UNROLL (short b = 0; b < NB; ++b) {
                    FOR_UNROLL (short c = 0; c < NO; ++c) {
                        simdgroup_multiply_accumulate(lo[b][c], mp[b], mv[c], lo[b][c]);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // O = diag(1/S)*O
    if (tiisg == 0) {
        FOR_UNROLL (short j = 0; j < NR; ++j) {
            const short jj = sgitg*NR + j;

            sd[(jj/8)*64 + (jj%8)*9] = S[j] == 0.0f ? 0.0f : 1.0f/S[j];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * dst1 = (device float *) dst + ((int64_t) (iq3*args.ne2 + iq1)*args.ne1 + iq2)*D + sgitg*(D/NSG);

    const ulong nd = (ulong) args.ne1*D;

    FOR_UNROLL (short b = 0; b < NB; ++b) {
        const int nr = args.ne01 - iq1 - b*8; // the rows that exist

        if (nr <= 0) {
            break;
        }

        simdgroup_float8x8 md;
        simdgroup_load(md, sd + b*64, 8);

        FOR_UNROLL (short c = 0; c < NO; ++c) {
            simdgroup_multiply(lo[b][c], md, lo[b][c]);

            if (nr >= 8) {
                simdgroup_store(lo[b][c], dst1 + b*8*nd + c*8, nd);
            } else {
                threadgroup float * st = sp + sgitg*64;

                simdgroup_store(lo[b][c], st, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                for (short i = tiisg; i < nr*8; i += 32) {
                    dst1[(b*8 + i/8)*nd + c*8 + i%8] = st[i];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_dense_mm_f16<128, 32, 128, 8>) kernel_flash_attn_ext_dense_mm_f16_t;

template [[host_name("kernel_flash_attn_ext_dense_mm_f16_dk128_dv128")]] kernel kernel_flash_attn_ext_dense_mm_f16_t kernel_flash_attn_ext_dense_mm_f16<128, 32, 128, 8>;

#define SMM_NH 16  // heads
#define SMM_NC 32 // cells per step
#define SMM_GR  8 // rows per simdgroup
#define SMM_D  256 // head size

// gather 8 rows of 64 values from the KV cache
static inline void smm_gather(
        threadgroup half4 * dst,
        device const char * src,
        uint64_t nb1,
        threadgroup const int * idx,
        short col,
        ushort tiisg) {
    const short r = tiisg*SMM_GR/32;
    const short c = (tiisg%(32/SMM_GR))*(SMM_GR/2);

    const int i = idx[r];

    if (i >= 0) {
        device const half4 * p = (device const half4 *) (src + i*nb1) + col/4 + c;
        FOR_UNROLL (short j = 0; j < SMM_GR/2; ++j) {
            dst[r*16 + c + j] = p[j];
        }
    } else {
        FOR_UNROLL (short j = 0; j < SMM_GR/2; ++j) {
            dst[r*16 + c + j] = 0.0h;
        }
    }
}

kernel void kernel_flash_attn_ext_sparse_mm_f16_dk256_dv256(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        device const int  * idx,
        device const int  * rows,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const int iq1 = tgpig[0];        // token
    const int iq2 = tgpig[1]*SMM_NH; // the first head
    const int iq3 = tgpig[2];

    q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

    const int ikv3 = iq3/(args.ne03/args.ne_12_3);

    k += ikv3*args.nb13;
    v += ikv3*args.nb23;

    device const half * pm = (device const half *) (mask + iq1*args.nb31 + (iq3%args.ne33)*args.nb33);

    idx += ((int64_t)(iq3%args.ne33)*args.ne31 + iq1)*args.n_kv_max_padded;

    threadgroup half  * sq = (threadgroup half  *) (shmem);                                                  // [SMM_NH][SMM_D]
    threadgroup float * sp = (threadgroup float *) (sq + SMM_NH*SMM_D);                                      // [SMM_NH][SMM_NC]
    threadgroup half  * sg = (threadgroup half  *) (sp + SMM_NH*SMM_NC) + sgitg*SMM_GR*64;                       // [16][64] per simdgroup
    threadgroup float * sd = (threadgroup float *) ((threadgroup half *) (sp + SMM_NH*SMM_NC) + 4*SMM_GR*64);    // [2][8][8] diagonal
    threadgroup int   * si = (threadgroup int   *) (sd + 2*64);                                              // [SMM_NC]
    threadgroup half  * sm = (threadgroup half  *) (si + SMM_NC);                                            // [SMM_NC]

    // the queries
    for (short i = tiitg; i < SMM_NH*SMM_D/4; i += 128) {
        ((threadgroup half4 *) sq)[i] = (half4) ((device const float4 *) (q + (i/(SMM_D/4))*args.nb02))[i%(SMM_D/4)];
    }

    sd[tiitg] = 0.0f;

    simdgroup_float8x8 lo[2][8];
    FOR_UNROLL (short h = 0; h < 2; ++h) {
        FOR_UNROLL (short c = 0; c < 8; ++c) {
            lo[h][c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    // softmax state of the 4 heads of this simdgroup
    float S[4];
    float M[4];
    FOR_UNROLL (short h = 0; h < 4; ++h) {
        S[h] = 0.0f;
        M[h] = -FLT_MAX/2;
    }

    const short h0 = sgitg*4;

    for (int ic = 0; ic < args.n_kv_max_padded; ic += SMM_NC) {
        // the list is compact, the padding (-1) is at the end
        if (idx[ic] < 0) {
            break;
        }

        if (tiitg < SMM_NC) {
            const int i = ic + tiitg < args.n_kv_max_padded ? idx[ic + tiitg] : -1;

            // the list holds columns of the mask
            si[tiitg] = i >= 0 && args.has_rows ? rows[i] : i;
            sm[tiitg] = i >= 0 ? pm[i] : -MAXHALF;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // P = Q*K^T, 32 rows per simdgroup
        FOR_UNROLL (short r = 0; r < SMM_NC/4/SMM_GR; ++r) {
            const short r0 = sgitg*(SMM_NC/4) + r*SMM_GR;

            simdgroup_float8x8 mp[2][SMM_GR/8];
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                FOR_UNROLL (short g = 0; g < SMM_GR/8; ++g) {
                    mp[h][g] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }

            for (short c = 0; c < SMM_D; c += 64) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                smm_gather((threadgroup half4 *) sg, k, args.nb11, si + r0, c, tiisg);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                FOR_UNROLL (short j = 0; j < 8; ++j) {
                    simdgroup_half8x8 mq[2];
                    simdgroup_half8x8 mk[SMM_GR/8];

                    simdgroup_load(mq[0], sq + c + j*8,           SMM_D);
                    simdgroup_load(mq[1], sq + c + j*8 + 8*SMM_D, SMM_D);

                    FOR_UNROLL (short g = 0; g < SMM_GR/8; ++g) {
                        simdgroup_load(mk[g], sg + j*8 + g*8*64, 64, ulong2(0, 0), true);
                    }

                    FOR_UNROLL (short g = 0; g < SMM_GR/8; ++g) {
                        simdgroup_multiply_accumulate(mp[0][g], mq[0], mk[g], mp[0][g]);
                        simdgroup_multiply_accumulate(mp[1][g], mq[1], mk[g], mp[1][g]);
                    }
                }
            }

            FOR_UNROLL (short h = 0; h < 2; ++h) {
                FOR_UNROLL (short g = 0; g < SMM_GR/8; ++g) {
                    simdgroup_store(mp[h][g], sp + h*8*SMM_NC + r0 + g*8, SMM_NC);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax, 4 heads per simdgroup
        FOR_UNROLL (short h = 0; h < 4; ++h) {
            threadgroup float * p = sp + (h0 + h)*SMM_NC + tiisg;

            float s[SMM_NC/32];
            float mx = M[h];
            FOR_UNROLL (short j = 0; j < SMM_NC/32; ++j) {
                s[j] = fma(p[j*32], args.scale, (float) sm[j*32 + tiisg]);
                mx = max(mx, s[j]);
            }

            const float m = M[h];

            M[h] = simd_max(mx);

            const float ms = exp(m - M[h]);

            float sum = 0.0f;
            FOR_UNROLL (short j = 0; j < SMM_NC/32; ++j) {
                const float vs = exp(s[j] - M[h]);
                sum += vs;
                p[j*32] = vs;
            }

            S[h] = S[h]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sd[((h0 + h)/8)*64 + ((h0 + h)%8)*9] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V, 64 columns per simdgroup
        FOR_UNROLL (short h = 0; h < 2; ++h) {
            simdgroup_float8x8 md;
            simdgroup_load(md, sd + h*64, 8);

            FOR_UNROLL (short c = 0; c < 8; ++c) {
                simdgroup_multiply(lo[h][c], md, lo[h][c]);
            }
        }

        for (short r = 0; r < SMM_NC; r += SMM_GR) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            smm_gather((threadgroup half4 *) sg, v, args.nb21, si + r, sgitg*64, tiisg);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mp[2][SMM_GR/8];
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                FOR_UNROLL (short g = 0; g < SMM_GR/8; ++g) {
                    simdgroup_load(mp[h][g], sp + h*8*SMM_NC + r + g*8, SMM_NC);
                }
            }

            FOR_UNROLL (short c = 0; c < 8; ++c) {
                FOR_UNROLL (short g = 0; g < SMM_GR/8; ++g) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, sg + c*8 + g*8*64, 64);

                    simdgroup_multiply_accumulate(lo[0][c], mp[0][g], mv, lo[0][c]);
                    simdgroup_multiply_accumulate(lo[1][c], mp[1][g], mv, lo[1][c]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // O = diag(1/S)*O
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        FOR_UNROLL (short h = 0; h < 4; ++h) {
            sd[((h0 + h)/8)*64 + ((h0 + h)%8)*9] = S[h] == 0.0f ? 0.0f : 1.0f/S[h];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * dst1 = (device float *) dst + ((int64_t) (iq3*args.ne2 + iq1)*args.ne1 + iq2)*SMM_D + sgitg*64;

    FOR_UNROLL (short h = 0; h < 2; ++h) {
        simdgroup_float8x8 md;
        simdgroup_load(md, sd + h*64, 8);

        FOR_UNROLL (short c = 0; c < 8; ++c) {
            simdgroup_multiply(lo[h][c], md, lo[h][c]);
            simdgroup_store(lo[h][c], dst1 + h*8*SMM_D + c*8, SMM_D);
        }
    }
}

kernel void kernel_flash_attn_ext_vec_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max finite positions kept in registers per thread

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const half * pm  = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const int n  = args.ne30;
    const int q  = n/ntg.x;
    const int r  = n%ntg.x;

    // each thread handles a contiguous slice of the mask row
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    // count the finite entries in the slice and keep their positions in registers (single mask read)
    int cnt = 0;  // total finite entries in the slice
    int nloc = 0; // finite entries kept in registers
    int local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        if (isfinite((float) pm[i])) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it
    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    // base offset of this thread's slice in the output list (exclusive scan within the simdgroup)
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    // exclusive prefix scan of the per-thread counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    int j = 0;
    for (; j < nloc && base + j < args.n_kv_max; ++j) {
        pidx[base + j] = local[j];
    }

    // a dense mask may have more than NLOCAL finite entries in a slice; re-read the mask to write the rest
    if (cnt > nloc && base + nloc < args.n_kv_max) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (isfinite((float) pm[i])) {
                if (j2 >= nloc) {
                    pidx[base + j2] = i;
                }
                j2++;
                if (base + j2 >= args.n_kv_max) {
                    break;
                }
            }
        }
    }

    // pad the tail of the list with -1
    const int count = min(total, args.n_kv_max);
    for (int i = count + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

// same lists as kernel_flash_attn_ext_vec_idx, for mask rows with a multiple of 128 entries
// each simdgroup reads its slice of the mask row 128 contiguous entries at a time
kernel void kernel_flash_attn_ext_vec_idx_b128(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const char * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NB = 128;

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const ushort4 * pm   = (device const ushort4 *) (mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device       int     * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const short nsg = ntg.x/32;

    const int nb = args.ne30/NB;
    const int q  = nb/nsg;
    const int r  = nb%nsg;

    // blocks of this simdgroup
    const int b0 = q*sgitg + min((int) sgitg, r);
    const int b1 = b0 + q + (sgitg < r ? 1 : 0);

    int4 cnt4 = 0;
    for (int b = b0; b < b1; ++b) {
        cnt4 += select(int4(0), int4(1), (pm[b*(NB/4) + tiisg] & 0x7C00) != 0x7C00);
    }

    threadgroup int tcount[8];

    const int sg_sum = simd_sum(cnt4[0] + cnt4[1] + cnt4[2] + cnt4[3]);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    int base  = 0;
    for (short s = 0; s < nsg; ++s) {
        base  += s < sgitg ? tcount[s] : 0;
        total += tcount[s];
    }

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    const int end = min(base + sg_sum, args.n_kv_max);

    for (int b = b0; b < b1 && base < end; ++b) {
        const bool4 f = (pm[b*(NB/4) + tiisg] & 0x7C00) != 0x7C00;

        const int c = (int) f[0] + (int) f[1] + (int) f[2] + (int) f[3];
        const int n = simd_sum(c);

        if (n == 0) {
            continue;
        }

        int j = base + simd_prefix_exclusive_sum(c);

        FOR_UNROLL (short i = 0; i < 4; ++i) {
            if (f[i]) {
                if (j < args.n_kv_max) {
                    pidx[j] = b*NB + tiisg*4 + i;
                }
                ++j;
            }
        }

        base += n;
    }

    // pad the tail of the list with -1
    for (int i = min(total, args.n_kv_max) + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

// the list of kernel_flash_attn_ext_vec_idx_b128 for a single long mask row, built by several threadgroups:
// count the finite entries of each simdgroup's slice, then write them behind the slices before it
kernel void kernel_flash_attn_ext_vec_idx_split_count(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const ushort4 * pm,
        device       int     * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   ntgg[[threadgroups_per_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NB = 128;

    device uint * counts = (device uint *) (idx + args.n_kv_max_padded);

    const int nb  = args.ne30/NB;
    const int nsg = ntgg.x*(ntg.x/32);
    const int isg = tgpig.x*(ntg.x/32) + sgitg;

    const int b0 = (nb*isg)/nsg;
    const int b1 = (nb*(isg + 1))/nsg;

    int4 cnt4 = 0;
    for (int b = b0; b < b1; ++b) {
        cnt4 += select(int4(0), int4(1), (pm[b*(NB/4) + tiisg] & 0x7C00) != 0x7C00);
    }

    const uint s = simd_sum(cnt4[0] + cnt4[1] + cnt4[2] + cnt4[3]);
    if (tiisg == 0) {
        counts[isg] = s;
    }
}

kernel void kernel_flash_attn_ext_vec_idx_split_write(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const ushort4 * pm,
        device       int     * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   ntgg[[threadgroups_per_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NB = 128;

    device uint * counts = (device uint *) (idx + args.n_kv_max_padded);

    const int nb  = args.ne30/NB;
    const int nsg = ntgg.x*(ntg.x/32);
    const int isg = tgpig.x*(ntg.x/32) + sgitg;

    const int b0 = (nb*isg)/nsg;
    const int b1 = (nb*(isg + 1))/nsg;

    uint2 acc = 0; // before this simdgroup, in total
    for (int i = tiisg; i < nsg; i += 32) {
        acc[0] += i < isg ? counts[i] : 0;
        acc[1] += counts[i];
    }

    int       base  = simd_sum(acc[0]);
    const int total = simd_sum(acc[1]);

    // if the hint is violated, keep only the first n_kv_max entries
    const int end = min(base + (int) counts[isg], args.n_kv_max);

    for (int b = b0; b < b1 && base < end; ++b) {
        const bool4 f = (pm[b*(NB/4) + tiisg] & 0x7C00) != 0x7C00;

        const int c = (int) f[0] + (int) f[1] + (int) f[2] + (int) f[3];
        const int n = simd_sum(c);

        if (n == 0) {
            continue;
        }

        int j = base + simd_prefix_exclusive_sum(c);

        FOR_UNROLL (short i = 0; i < 4; ++i) {
            if (f[i]) {
                if (j < args.n_kv_max) {
                    idx[j] = b*NB + tiisg*4 + i;
                }
                ++j;
            }
        }

        base += n;
    }

    // pad the tail of the list with -1
    const int nth = ntgg.x*ntg.x;
    for (int i = min(total, args.n_kv_max) + tgpig.x*ntg.x + tiitg; i < args.n_kv_max_padded; i += nth) {
        idx[i] = -1;
    }
}

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = ss[rid*(2*NWG) + 2*iwg + 0];
    float M = ss[rid*(2*NWG) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(htmp4[i*NWG + iwg]*ms);

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }

#undef NWG
#undef DV
}

// true if a row of the mask hides all of the n cells (n % 4 == 0): cells that are empty or belong to another sequence
// a visible cell is usually found at once, so this costs next to nothing when there is something to compute
static inline bool lightning_indexer_hidden(device const half4 * pm, int n) {
    for (int i = 0; i < n/4; ++i) {
        if (any(as_type<ushort4>(pm[i]) != ushort4(0xFC00))) { // -INFINITY, compared as bits: fast math may drop the comparison
            return false;
        }
    }
    return true;
}

// 4 heads, f16 keys: 8 tokens x 1024 keys per threadgroup of 4 simdgroups, 256 keys each
// same number formats and order of sums per score as kernel_lightning_indexer
// the threadgroups of a key block come first in the grid: they read the same keys, which stay in the cache
kernel void kernel_lightning_indexer_h4_f16(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const int  * rows,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK = OP_LIGHTNING_INDEXER_DK;
    constexpr short NH = 4;
    constexpr short NT = 8;  // tokens per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.y*1024 + sgitg*256;
    const int i_batch0 = tgpig.x*NT;

    threadgroup half4   sq4[NT*NH*DK/4];
    threadgroup half  * sq = (threadgroup half *) sq4;
    threadgroup float   sw[NT*NH];
    threadgroup float   sp[4*32*16];

    for (short i = tiitg; i < NT*NH*DK/4; i += 128) {
        const short ir = i/(DK/4);
        const int   ib = i_batch0 + ir/NH;

        sq4[i] = ib < args.n_batch ?
            half4(((device const float4 *) (q + ib*args.nbq2 + i_stream*args.nbq3 + (ir%NH)*args.nbq1))[i%(DK/4)]) : half4(0.0h);
    }

    if (tiitg < NT*NH) {
        const int ib = i_batch0 + tiitg/NH;

        sw[tiitg] = ib < args.n_batch ? ((device const float *) (w + ib*args.nbw1 + i_stream*args.nbw3))[tiitg%NH] : 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the scores of hidden cells are -INFINITY whatever the keys are: do not read the keys of a block without visible cells
    // only after the barrier above: the simdgroups fill sq together. n_kv % 16 == 0. each lane looks at one row of the mask
    {
        const int  n  = min(256, args.n_kv - i_kv_0);
        const int  ib = i_batch0 + tiisg;

        if (n <= 0) {
            return;
        }

        device const char * pm0 = m + (i_stream % args.mask_ne3)*args.nbm3 + i_kv_0*sizeof(half);

        const bool hidden = tiisg >= NT || ib >= args.n_batch || lightning_indexer_hidden((device const half4 *) (pm0 + ib*args.nbm1), n);

        if (simd_all(hidden)) {
            for (int t = 0; t < NT && i_batch0 + t < args.n_batch; ++t) {
                device float4 * pd = (device float4 *) (dst + (i_batch0 + t)*args.nb1 + i_stream*args.nb3 + i_kv_0*sizeof(float));
                for (int i = tiisg; i < n/4; i += 32) {
                    pd[i] = float4(-INFINITY);
                }
            }
            return;
        }
    }

    // the 256 columns are consecutive rows of k
    const int i_key_0 = args.has_rows ? rows[i_kv_0] : i_kv_0;

    threadgroup float * pqk = sp + sgitg*32*16;

    const short it = tiisg/4;
    const short ic = tiisg%4;

    for (short ik = 0; ik < 256 && i_kv_0 + ik < args.n_kv; ik += 16) {
        const int i_kv = i_kv_0 + ik;

        device const half * kp = (device const half *) (k + (i_key_0 + ik)*args.nbk2 + i_stream*args.nbk3);

        simdgroup_float8x8 mc[4][2];
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            mc[a][0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            mc[a][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        FOR_UNROLL (short i = 0; i < DK/8; ++i) {
            simdgroup_half8x8 mk[2];
            simdgroup_half8x8 mq[4];

            simdgroup_load(mk[0], kp + 8*i,        DK, 0, true);
            simdgroup_load(mk[1], kp + 8*i + 8*DK, DK, 0, true);

            FOR_UNROLL (short a = 0; a < 4; ++a) {
                simdgroup_load(mq[a], sq + a*8*DK + 8*i, DK, 0, false);
            }

            FOR_UNROLL (short a = 0; a < 4; ++a) {
                simdgroup_multiply_accumulate(mc[a][0], mq[a], mk[0], mc[a][0]);
                simdgroup_multiply_accumulate(mc[a][1], mq[a], mk[1], mc[a][1]);
            }
        }

        FOR_UNROLL (short a = 0; a < 4; ++a) {
            simdgroup_store(mc[a][0], pqk + a*8*16,     16, 0, false);
            simdgroup_store(mc[a][1], pqk + a*8*16 + 8, 16, 0, false);
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);

        const int ib = i_batch0 + it;

        if (ib < args.n_batch) {
            threadgroup const float4 * p4 = (threadgroup const float4 *) pqk + it*NH*4 + ic;

            float4 score = 0.0f;

            FOR_UNROLL (short ih = 0; ih < NH; ++ih) {
                score += max(p4[ih*4], 0.0f)*sw[it*NH + ih];
            }

            device const half4  * pm = (device const half4  *) (m   + ib*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3) + i_kv/4 + ic;
            device       float4 * pd = (device       float4 *) (dst + ib*args.nb1  + i_stream*args.nb3)                    + i_kv/4 + ic;

            *pd = score + (float4) *pm;
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4 heads, f16 keys, a few tokens (decode): a simdgroup reads one key at a time, 4 components per lane,
// and the query stays in registers. same number formats per score as the kernels around it, other order of sums
kernel void kernel_lightning_indexer_h4_few_f16(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const int  * rows,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK4 = OP_LIGHTNING_INDEXER_DK/4;

    const int i_batch  = tgpig.y;
    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*1024 + sgitg*256;

    device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
    float4x4 t;
    FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
        t[ih] = float4(half4(((device const float4 *) (pq + ih*args.nbq1))[tiisg]));
    }
    const float4x4 mq = transpose(t);

    const float4 sw = *((device const float4 *) (w + i_batch*args.nbw1 + i_stream*args.nbw3));

    device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3) + i_kv_0;
    device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3)                    + i_kv_0;

    // as above: skip a block without visible cells
    {
        const int n = min(256, args.n_kv - i_kv_0);

        if (n <= 0) {
            return;
        }

        bool hidden = true;
        for (int i = tiisg; i < n/4 && hidden; i += 32) {
            hidden = all(as_type<ushort4>(((device const half4 *) pm)[i]) == ushort4(0xFC00));
        }

        if (simd_all(hidden)) {
            for (int i = tiisg; i < n/4; i += 32) {
                ((device float4 *) pd)[i] = float4(-INFINITY);
            }
            return;
        }
    }

    // the 256 columns are consecutive rows of k
    const int i_key_0 = args.has_rows ? rows[i_kv_0] : i_kv_0;

    device const half4 * kp = (device const half4 *) (k + i_key_0*args.nbk2 + i_stream*args.nbk3) + tiisg;

    for (short ik = 0; ik < 256 && i_kv_0 + ik < args.n_kv; ik += 16) {
        float mine = 0.0f;

        FOR_UNROLL (short j = 0; j < 16; ++j) {
            const float4 r = max(simd_sum(mq*float4(kp[(ik + j)*DK4])), 0.0f)*sw;
            if (tiisg == j) {
                mine = r[0] + r[1] + r[2] + r[3];
            }
        }

        if (tiisg < 16) {
            pd[ik + tiisg] = mine + (float) pm[ik + tiisg];
        }
    }
}

constant short FC_lightning_indexer_nh [[function_constant(FC_LIGHTNING_INDEXER + 0)]];

template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const int  * rows,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup
    const int i_kv     = i_kv_0 + sgitg*NKPSG;  // first key of this simdgroup

    threadgroup half sk[NK * DK16 * 16];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            const int i_key = args.has_rows ? rows[i_kv_0 + ik] : i_kv_0 + ik;

            device const kd4x4_t * kr = (device const kd4x4_t *) (k + i_key*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        sk4x4[i] = tmp;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
    }

    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];

    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);

    // with few heads, the Q tile has room for the heads of several tokens
    if (NH <= NHPTG/2) {
        const short NT = NH == 1 ? NHPTG : (NH == 2 ? NHPTG/2 : NHPTG/NH); // tokens  per Q tile
        const short NR = NHPTG/NT;                                         // Q rows  per token

        for (short ib = 0; ib < n_batch; ib += NT) {
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ir = i/DK4;
                const short it = ir/NR;
                const short ih = ir%NR;

                if (ih < NH && ib + it < n_batch) {
                    device const float4 * q4 = (device const float4 *) (q + (i_batch_0 + ib + it)*args.nbq2 + i_stream*args.nbq3 + ih*args.nbq1);

                    sq4[i] = half4(q4[i%DK4]);
                } else {
                    sq4[i] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                const short it = tiitg/NR;
                const short ih = tiitg%NR;

                sw[tiitg] = ih < NH && ib + it < n_batch ?
                    ((device const float *) (w + (i_batch_0 + ib + it)*args.nbw1 + i_stream*args.nbw3))[ih] : 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int ik = i_kv + tiisg;

            if (tiisg < NKPSG && ik < args.n_kv) {
                for (short it = 0; it < NT && ib + it < n_batch; ++it) {
                    const int i_batch = i_batch_0 + ib + it;

                    float score = 0.0f;

                    for (short ih = 0; ih < NR; ++ih) {
                        score += max(pqk[(it*NR + ih)*NKPSG + tiisg], 0.0f)*sw[it*NR + ih];
                    }

                    device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                    device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                    pd[ik] = score + (float) pm[ik];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        return;
    }

    for (short ib = 0; ib < n_batch; ++ib) {
        const int i_batch = i_batch_0 + ib;

        device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + i_batch*args.nbw1 + i_stream*args.nbw3;

        float score = 0.0f;

        FOR_UNROLL (short i_head = 0; i_head < NH; i_head += NHPTG) {
            // stage the Q tile [DK, NHPTG] and the (prescaled) head weights, heads past NH are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (i_head + ih < NH) {
                    device const float4 * q4 = (device const float4 *) (pq + (i_head + ih)*args.nbq1);

                    sq4[ih*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ih*DK4 + i4] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                sw[tiitg] = i_head + tiitg < NH ? ((device const float *) pw)[i_head + tiitg] : 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: ReLU, apply the head weight and accumulate over the head tile
            if (tiisg < NKPSG) {
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    score += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG) {
            const int ik = i_kv + tiisg;
            if (ik < args.n_kv) {
                device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                pd[ik] = score + (float) pm[ik];
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_t;

template [[host_name("kernel_lightning_indexer_f32")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_f16")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_bf16")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_q4_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_q4_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_q5_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_q5_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_q8_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_lightning_indexer_f8_e4m3")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_f8_e4m3, 2, dequantize_f8_e4m3>;
