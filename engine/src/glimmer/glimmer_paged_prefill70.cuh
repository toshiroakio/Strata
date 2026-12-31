#pragma once
// engine/src/glimmer/glimmer_paged_prefill70.cuh - paged/SWA-ring variant of the Volta (sm_70)
// SMEM-tiled WMMA prefill attention for the multi-GPU batch chunk path.
// The structure mirrors k_prefill_attention70 (glimmer_prefill70.cuh): a block takes 8 tokens
// of one K/V head, a warp one token's 16 heads, K/V tiles of 64 keys are double-buffered into
// shared memory and the online softmax runs on WMMA accumulator fragments. Differences:
//   - per-row slot/position from d_slot_ids/d_slot_pos; a row with slot<0 or pos<0 writes
//     exact zeros, the same contract as k_gqa16_paged_batched_decode,
//   - KV addressing: SWA layers (swa_cap>0) use the per-slot ring
//     (slot*swa_cap + sw_slot_fast); global layers walk the page table and a missing page
//     (phys_page<0) masks that key out of the softmax instead of contributing,
//   - the attn_gate sigmoid multiplication is fused into the store (gate has the out layout).
// Single-slot invariant: the dispatch gate (!is_batched_decode chunk prefill) only reaches
// this kernel from forward_paged_tokens_slot / forward_paged_embeddings_slot, which fill one
// slot into every row of the call. The shared K/V tiles are fetched for the block's slot (the
// first valid row's slot); a row whose slot differs cannot be computed from the shared tiles
// and gets NaN poison - fail loud, never silent wrong numbers. Read-only on the KV cache.
// Opt-in only (GLIMMER_EXPERIMENTAL_PAGED_PREFILL70, default OFF); the scalar paged decode
// kernel remains the default and fallback path.

#include <cuda_fp16.h>
#include <mma.h>
#include "glimmer_prefill70.cuh"

namespace strata::glimmer::kernels {

namespace paged_prefill70 {
constexpr int kRowMetaBytes = 2 * prefill70::kWarps * static_cast<int>(sizeof(int));  // slot+pos per warp
constexpr int kValidBytes = 2 * prefill70::kKeys;                                     // key validity per tile buffer
constexpr int kSmemBytes = prefill70::kSmemBytes + kRowMetaBytes + kValidBytes;       // 88256 (opt-in above 48 KB)
static_assert(kSmemBytes <= 98304, "paged prefill70 must fit V100 96 KiB opt-in shared memory");
}  // namespace paged_prefill70

template <bool kQ8, bool kSwa>
__global__ void __launch_bounds__(prefill70::kWarps * 32, 1) k_paged_prefill_attention70(
    const float* __restrict__ q, const void* __restrict__ cache_k, const void* __restrict__ cache_v,
    const float* __restrict__ attn_gate, float* __restrict__ out,
    const int* __restrict__ d_slot_ids, const int* __restrict__ d_slot_pos,
    const int* __restrict__ d_page_tables, int max_pages_per_slot, int page_size,
    int T, int n_head, int n_kv, int sw_win, int swa_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    using namespace nvcuda;
    using namespace prefill70;
    constexpr int kDim = 128, kSteps = kKeys * (kDim / 8) / (kWarps * 32);   // of 8 values, a thread and tile
    extern __shared__ __align__(128) unsigned char smem[];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    auto tile_k = [&](int b) { return reinterpret_cast<__half*>(smem + b * kTileBytes); };
    auto tile_v = [&](int b) { return reinterpret_cast<__half*>(smem + b * kTileBytes) + kKeys * kLd; };
    __half* s_p = reinterpret_cast<__half*>(smem + 2 * kTileBytes) + warp * 16 * kLdP;
    int* s_slot = reinterpret_cast<int*>(smem + kSmemBytes - paged_prefill70::kRowMetaBytes);
    int* s_pos = s_slot + kWarps;
    uint8_t* s_valid = reinterpret_cast<uint8_t*>(smem + kSmemBytes - paged_prefill70::kValidBytes);

    const int row_base = static_cast<int>(blockIdx.x) * kWarps, row = row_base + warp;
    const int kv_h = static_cast<int>(blockIdx.y), h_base = kv_h * 16, nv = n_kv * kDim;
    const bool row_in = row < T;
    // This row's slot/position; invalid rows write exact zeros (the scalar kernel's contract).
    const int my_slot = row_in ? d_slot_ids[row] : -1;
    const int my_pos = row_in ? d_slot_pos[row] : -1;
    const bool my_valid = (my_slot >= 0 && my_pos >= 0);
    if (lane == 0) { s_slot[warp] = my_slot; s_pos[warp] = my_pos; }
    __syncthreads();
    // The block's slot for the tile fetch: the first valid row's slot.
    int slot_blk = -1;
    for (int i = 0; i < kWarps && slot_blk < 0; ++i)
        if (s_slot[i] >= 0) slot_blk = s_slot[i];
    // The block's key range: the union of the rows' causal/SWA windows.
    int blk_beg = 0x7fffffff, blk_end = -0x7fffffff - 1;
    for (int i = 0; i < kWarps; ++i) {
        if (s_slot[i] < 0) continue;
        const int e = s_pos[i] + 1;
        const int bg = (sw_win > 0 && e > sw_win) ? e - sw_win : 0;
        blk_beg = min(blk_beg, bg);
        blk_end = max(blk_end, e);
    }
    const bool any_row = (blk_end > blk_beg);
    // This row's own window - the same formula as the scalar paged decode kernel.
    const int k_end = my_valid ? my_pos + 1 : 0;
    const int k_beg = (my_valid && sw_win > 0 && k_end > sw_win) ? k_end - sw_win : 0;
    const bool my_compute = any_row && my_valid && (my_slot == slot_blk);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[8];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) wmma::fill_fragment(o[dt], 0.0f);
    if (row_in) {                                            // staged where the first K/V tile goes afterwards
        __half* s_q = reinterpret_cast<__half*>(smem) + warp * 16 * kLd;
        const float* qp = q + (static_cast<size_t>(row) * n_head + h_base) * kDim;
        for (int i = lane; i < 16 * 32; i += 32) {
            const int r = i >> 5, c = (i & 31) * 4;
            const float4 v = *reinterpret_cast<const float4*>(qp + r * kDim + c);
            __half2* dst = reinterpret_cast<__half2*>(s_q + r * kLd + c);
            dst[0] = __floats2half2_rn(v.x, v.y);
            dst[1] = __floats2half2_rn(v.z, v.w);
        }
        __syncwarp();
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) wmma::load_matrix_sync(qa[kc], s_q + kc * 16, kLd);
    }
    __syncthreads();

    // A tile on its way from the cache to shared memory: 8 values of K and of V a step (q8: bytes
    // and their scale) plus whether the key's page exists. Holes and past-the-end keys stay zeroed
    // and are masked to -inf in the score step, so they add nothing to S or P V.
    struct Moving { int4 k, v; bool ok; };
    Moving mv[kSteps];
    const int stride = kQ8 ? kv8_stride(n_kv, kDim) : nv * 2;
    const int sw_mask = kSwa ? sw_pow2_mask(swa_cap) : -1;
    const int* slot_pt = (!kSwa && slot_blk >= 0)
        ? d_page_tables + static_cast<size_t>(slot_blk) * static_cast<size_t>(max_pages_per_slot)
        : nullptr;
    auto fetch = [&](int kt0) {
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int idx = tid + s * kWarps * 32, t = kt0 + (idx >> 4), e = kv_h * kDim + (idx & 15) * 8;
            mv[s].k = mv[s].v = make_int4(0, 0, 0, 0);
            mv[s].ok = false;
            if (t >= blk_end || slot_blk < 0) continue;
            size_t phys_tok = 0;
            if constexpr (kSwa) {
                phys_tok = static_cast<size_t>(slot_blk) * static_cast<size_t>(swa_cap) +
                           static_cast<size_t>(sw_slot_fast(t, swa_cap, sw_mask));
                mv[s].ok = true;
            } else {
                const int p_idx = (page_size == 64) ? (t >> 6) : (t / page_size);
                const int p_off = (page_size == 64) ? (t & 63) : (t - p_idx * page_size);
                const int phys_page = (p_idx >= 0 && p_idx < max_pages_per_slot) ? slot_pt[p_idx] : -1;
                if (phys_page < 0) continue;                  // page hole: zeros, masked out of the softmax
                phys_tok = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) +
                           static_cast<size_t>(p_off);
                mv[s].ok = true;
            }
            const int8_t* kc = static_cast<const int8_t*>(cache_k) + phys_tok * stride;
            const int8_t* vc = static_cast<const int8_t*>(cache_v) + phys_tok * stride;
            if constexpr (kQ8) {
                const int2 kb = *reinterpret_cast<const int2*>(kc + e), vb = *reinterpret_cast<const int2*>(vc + e);
                mv[s].k = make_int4(kb.x, kb.y, *reinterpret_cast<const unsigned short*>(kc + nv + (e >> 5) * 2), 0);
                mv[s].v = make_int4(vb.x, vb.y, *reinterpret_cast<const unsigned short*>(vc + nv + (e >> 5) * 2), 0);
            } else {
                mv[s].k = *reinterpret_cast<const int4*>(kc + e * 2);
                mv[s].v = *reinterpret_cast<const int4*>(vc + e * 2);
            }
        }
    };
    auto widen = [](const int4& b) {
        if constexpr (!kQ8) return b;
        const unsigned short bits = static_cast<unsigned short>(b.z);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&bits));
        __align__(16) half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int w = (j < 2 ? b.x : b.y) >> (16 * (j & 1));
            h[j] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w)) * sc, static_cast<float>(static_cast<int8_t>(w >> 8)) * sc);
        }
        return *reinterpret_cast<const int4*>(h);
    };
    auto land = [&](int b) {
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int idx = tid + s * kWarps * 32, at = (idx >> 4) * kLd + (idx & 15) * 8;
            *reinterpret_cast<int4*>(tile_k(b) + at) = widen(mv[s].k);
            *reinterpret_cast<int4*>(tile_v(b) + at) = widen(mv[s].v);
            if ((idx & 15) == 0) s_valid[b * kKeys + (idx >> 4)] = mv[s].ok ? 1u : 0u;
        }
    };

    // The rows (r, r + 2) and first column of this lane's Volta accumulator fragment values.
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4 + ((lane >> 2) & 1) * 8;
    const int c0 = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8;
    const float lscale = scale * 1.4426950408889634f;        // the softmax in powers of 2
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};

    if (any_row) {
        fetch(blk_beg);
        land(0);
        __syncthreads();
        int b = 0;
        for (int kt0 = blk_beg; kt0 < blk_end; kt0 += kKeys, b ^= 1) {
            const bool more = kt0 + kKeys < blk_end;
            if (more) fetch(kt0 + kKeys);
            if (my_compute && kt0 < k_end && kt0 + kKeys > k_beg) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf[kKeys / 16];
#pragma unroll
                for (int nt = 0; nt < kKeys / 16; ++nt) wmma::fill_fragment(sf[nt], 0.0f);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
#pragma unroll
                    for (int nt = 0; nt < kKeys / 16; ++nt) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                        wmma::load_matrix_sync(kb, tile_k(b) + nt * 16 * kLd + kc * 16, kLd);
                        wmma::mma_sync(sf[nt], qa[kc], kb, sf[nt]);
                    }
                }
                // A whole tile needs no range mask only on SWA rings, which have no page holes;
                // paged tiles are checked per key even when whole.
                const bool whole = kSwa && kt0 >= k_beg && kt0 + kKeys <= k_end;
                float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
                for (int nt = 0; nt < kKeys / 16; ++nt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float x = sf[nt].x[e] * lscale;
                        if (!whole) {
                            const int t = kt0 + nt * 16 + c0 + (e & 1) + (e & 4);
                            bool bad = (t < k_beg || t >= k_end);
                            if (!bad && !kSwa) bad = (s_valid[b * kKeys + (t - kt0)] == 0);
                            if (bad) x = -INFINITY;
                        }
                        sf[nt].x[e] = x;
                        mx[(e >> 1) & 1] = fmaxf(mx[(e >> 1) & 1], x);
                    }
                }
                float al[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                    mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 8));
                    const float n = fmaxf(m[i], mx[i]);
                    al[i] = (n > -INFINITY) ? exp2f(m[i] - n) : 0.0f;   // a fully masked tile keeps the state at zero
                    m[i] = n;
                    l[i] *= al[i];
                }
#pragma unroll
                for (int nt = 0; nt < kKeys / 16; ++nt) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {                // (r, c), (r + 2, c), (r, c + 4), (r + 2, c + 4)
                        const int i = g & 1;
                        const float s0 = sf[nt].x[2 * g], s1 = sf[nt].x[2 * g + 1];
                        const float p0 = (s0 == -INFINITY) ? 0.0f : exp2f(s0 - m[i]);
                        const float p1 = (s1 == -INFINITY) ? 0.0f : exp2f(s1 - m[i]);
                        l[i] += p0 + p1;
                        *reinterpret_cast<half2*>(s_p + (r0 + 2 * i) * kLdP + nt * 16 + c0 + (g >> 1) * 4) = __floats2half2_rn(p0, p1);
                    }
                }
                __syncwarp();
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) o[dt].x[e] *= al[(e >> 1) & 1];
                }
#pragma unroll
                for (int kk = 0; kk < kKeys / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                    wmma::load_matrix_sync(pa, s_p + kk * 16, kLdP);
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                        wmma::load_matrix_sync(vb, tile_v(b) + kk * 16 * kLd + dt * 16, kLd);
                        wmma::mma_sync(o[dt], pa, vb, o[dt]);
                    }
                }
                __syncwarp();
            }
            if (more) land(b ^ 1);                               // the tile before this one is no longer read
            __syncthreads();
        }
    }
    if (!row_in) return;
    float* op = out + (static_cast<size_t>(row) * n_head + h_base) * kDim;
    if (!my_valid) {                                             // inactive slot: exact zeros, no gate
#pragma unroll
        for (int i = lane; i < 16 * 32; i += 32) {
            const int r = i >> 5, c = (i & 31) * 4;
            *reinterpret_cast<float4*>(op + r * kDim + c) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }
    if (my_slot != slot_blk) {                                   // mixed-slot block: the shared tiles do not cover this row
        const float nan = __int_as_float(0x7fc00000);
#pragma unroll
        for (int i = lane; i < 16 * 32; i += 32) {
            const int r = i >> 5, c = (i & 31) * 4;
            *reinterpret_cast<float4*>(op + r * kDim + c) = make_float4(nan, nan, nan, nan);
        }
        return;
    }
    float inv[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 8);
        inv[i] = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;           // every key masked: zeros (scalar contract)
    }
    const float* gp = (attn_gate != nullptr)
        ? attn_gate + (static_cast<size_t>(row) * n_head + h_base) * kDim : nullptr;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float v = o[dt].x[e] * inv[(e >> 1) & 1];
            if (gp != nullptr) {
                // Volta accumulator layout: element e is row r0 + 2*((e>>1)&1), column
                // dt*16 + c0 + ((e>>2)&1)*4 + (e&1) - the mapping the score mask above uses.
                const int hr = r0 + 2 * ((e >> 1) & 1);
                const int dc = dt * 16 + c0 + ((e >> 2) & 1) * 4 + (e & 1);
                const float g = gp[hr * kDim + dc];
                v *= 1.0f / (1.0f + expf(-g));
            }
            o[dt].x[e] = v;
        }
        wmma::store_matrix_sync(op + dt * 16, o[dt], kDim, wmma::mem_row_major);
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)attn_gate; (void)out;
    (void)d_slot_ids; (void)d_slot_pos; (void)d_page_tables; (void)max_pages_per_slot;
    (void)page_size; (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)swa_cap; (void)scale;
#endif
}

// Paged/SWA-ring WMMA prefill for the batch chunk path. Returns false (and launches nothing)
// when the geometry or format is unsupported, so the caller can fall back to the scalar paged
// decode kernel. A failed launch configuration also returns false after clearing the error.
inline bool launch_gqa_paged_prefill70(
    KvCacheFmt fmt, const float* q, const void* cache_k, const void* cache_v,
    const float* attn_gate, float* out,
    const int* d_slot_ids, const int* d_slot_pos,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int B, int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale, cudaStream_t stream) {
    if (B <= 0 || n_kv <= 0 || n_head != 16 * n_kv || head_dim != 128 ||
        page_size <= 0 || !q || !cache_k || !cache_v || !out || !d_slot_ids || !d_slot_pos)
        return false;
    const bool is_swa = (swa_cap > 0);
    if (!is_swa && (d_page_tables == nullptr || max_pages_per_slot <= 0)) return false;
    const dim3 grid(static_cast<unsigned>((B + prefill70::kWarps - 1) / prefill70::kWarps),
                    static_cast<unsigned>(n_kv));
    const dim3 block(prefill70::kWarps * 32);
#define GLIMMER_LAUNCH_PAGED_PREFILL70(Q8, SWA)                                                              \
    k_paged_prefill_attention70<Q8, SWA><<<grid, block, paged_prefill70::kSmemBytes, stream>>>(               \
        q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables,                           \
        max_pages_per_slot, page_size, B, n_head, n_kv, sw_win, swa_cap, scale)
    if (is_swa) {
        switch (fmt) {
            case KvCacheFmt::Fp16: GLIMMER_LAUNCH_PAGED_PREFILL70(false, true); break;
            case KvCacheFmt::Q8_0: GLIMMER_LAUNCH_PAGED_PREFILL70(true, true); break;
            default: return false;
        }
    } else {
        switch (fmt) {
            case KvCacheFmt::Fp16: GLIMMER_LAUNCH_PAGED_PREFILL70(false, false); break;
            case KvCacheFmt::Q8_0: GLIMMER_LAUNCH_PAGED_PREFILL70(true, false); break;
            default: return false;
        }
    }
#undef GLIMMER_LAUNCH_PAGED_PREFILL70
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { cudaGetLastError(); return false; }   // clear + let the caller fall back
    return true;
}

}  // namespace strata::glimmer::kernels