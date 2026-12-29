//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// One-query attention with the relative bias built in, in two kernels.
//
// MLX's one-pass decode attention runs one threadgroup per query head, 24
// here, each streaming its head's whole K/V on one GPU core, and it reads
// every K/V head once per query head of its group. The first kernel here
// splits the keys into blocks: per (kv head, block) one simdgroup per query
// head of the group, so a K/V row is read once for all of them, with
// attnBlocksPerGroup blocks to a threadgroup. A block's scores sit one per
// lane, so its K and V rows load in batches rather than one dependent
// online-softmax step per key. Each live key's bias is computed as
// relBiasSource does. The second kernel merges the blocks' partial softmax
// sums the way MLX's two-pass attention does.
//
// Past attnWideKeys the first kernel's shuffles, one reduction per key and
// head, cost more than its loads, and a wider variant takes over: one
// simdgroup per (kv head, block) computes every query head of the group,
// with CPL channels of a row per lane and D / CPL lanes sharing it, so a
// score reduces over those lanes only and the values need no shuffle, the
// softmax weights passing through threadgroup memory. Its blocks grow with
// the buffer to spread their fixed cost. It also reads grouped int8 K/V
// (kernels_kvq8.go), applying each row's scale per key in the lane-per-key
// phase: to the score for K, to the softmax weight for V.

// attnPartialSource: q [HQ, D] (unscaled), k, v [HKV, CAP, D] dtype KT,
// sinks [HQ], rel [HQ, DR], rscale [HQ, DR] dtype ST,
// thresh [1], tau [1], proj [DR, R] dtype PT, idx [N] int32, inRange [N],
// band [N] float32 (0 or -1e9), qscale [1]; outputs po [HQ, B, D], pm,
// ps [HQ, B].
const attnPartialSource = `
    constexpr int PER = D / 32;
    constexpr int CHUNK = (N + B - 1) / B;
    constexpr int S = (CHUNK + 31) / 32;
    constexpr int TK = TKV;
    uint kvh = threadgroup_position_in_grid.x / (B / BPT);
    uint blk = threadgroup_position_in_grid.x % (B / BPT) * BPT + simdgroup_index_in_threadgroup / G;
    uint g = simdgroup_index_in_threadgroup % G;
    uint lane = thread_index_in_simdgroup;
    uint h = kvh * G + g;
    int n0 = blk * CHUNK;
    // Keys past N in the last block load row N - 1 and are dropped as dead.
    int last = N - 1 - n0;

    // Key n0 + 32 * s + lane is lane's slot s: its mask, bias and score.
    bool live[S];
    bool anyLive = false;
    #pragma unroll
    for (int sl = 0; sl < S; sl++) {
        int j = 32 * sl + int(lane);
        int nj = n0 + j;
        live[sl] = j < CHUNK && nj < N && band[min(nj, N - 1)] > -1e8f;
        anyLive = anyLive || live[sl];
    }
    size_t base = size_t(h) * B + blk;
    // A block past the live keys, as in a buffer padded beyond the
    // context, skips its K/V reads; a later block holds no sink.
    if (blk != 0 && !simd_any(anyLive)) {
        for (int i = 0; i < PER; i++) {
            po[base * D + lane * PER + i] = 0.0f;
        }
        if (lane == 0) {
            pm[base] = -INFINITY;
            ps[base] = 0.0f;
        }
        return;
    }

    float vr[DR];
    float rs = 0.0f;
    for (int d = 0; d < DR; d++) {
        vr[d] = float(rel[h * DR + d]) * float(rscale[h * DR + d]);
        rs += vr[d] * vr[d];
    }
    float rr = min(thresh[0] / (metal::sqrt(rs) + 1e-6f), 1.0f) * tau[0];
    float qv[PER];
    for (int i = 0; i < PER; i++) {
        qv[i] = qscale[0] * float(q[h * D + lane * PER + i]);
    }
    const device KT* kb = k + (size_t(kvh) * CAP + n0) * D + lane * PER;
    const device KT* vb = v + (size_t(kvh) * CAP + n0) * D + lane * PER;

    float score[S];
    #pragma unroll
    for (int sl = 0; sl < S; sl++) {
        int j = 32 * sl + int(lane);
        int nj = n0 + j;
        score[sl] = -INFINITY;
        float bias = 0.0f;
        if (live[sl]) {
            int col = idx[nj];
            float acc = 0.0f;
            for (int d = 0; d < DR; d++) {
                acc += (vr[d] * rr) * float(PROJT ? proj[col * DR + d] : proj[d * R + col]);
            }
            bias = acc * inRange[nj] + band[nj];
        }
        int span = min(32, CHUNK - 32 * sl);
        for (int j0 = 0; j0 < span; j0 += TK) {
            float kr[TK][PER];
            #pragma unroll
            for (int t = 0; t < TK; t++) {
                int jj = min(32 * sl + j0 + t, last);
                for (int i = 0; i < PER; i++) {
                    kr[t][i] = float(kb[jj * D + i]);
                }
            }
            #pragma unroll
            for (int t = 0; t < TK; t++) {
                float sj = 0.0f;
                for (int i = 0; i < PER; i++) {
                    sj += qv[i] * kr[t][i];
                }
                sj = simd_sum(sj);
                if (lane == uint(j0 + t)) {
                    score[sl] = sj + bias;
                }
            }
        }
        if (!live[sl]) {
            score[sl] = -INFINITY;
        }
    }

    float mx = blk == 0 ? float(sinks[h]) : -INFINITY;
    #pragma unroll
    for (int sl = 0; sl < S; sl++) {
        mx = max(mx, simd_max(score[sl]));
    }
    float e[S];
    float sm = blk == 0 ? metal::fast::exp(float(sinks[h]) - mx) : 0.0f;
    #pragma unroll
    for (int sl = 0; sl < S; sl++) {
        e[sl] = live[sl] ? metal::fast::exp(score[sl] - mx) : 0.0f;
        sm += simd_sum(e[sl]);
    }

    float o[PER];
    for (int i = 0; i < PER; i++) {
        o[i] = 0.0f;
    }
    #pragma unroll
    for (int sl = 0; sl < S; sl++) {
        int span = min(32, CHUNK - 32 * sl);
        for (int j0 = 0; j0 < span; j0 += TK) {
            float vv[TK][PER];
            #pragma unroll
            for (int t = 0; t < TK; t++) {
                int jj = min(32 * sl + j0 + t, last);
                for (int i = 0; i < PER; i++) {
                    vv[t][i] = float(vb[jj * D + i]);
                }
            }
            #pragma unroll
            for (int t = 0; t < TK; t++) {
                float ej = simd_shuffle(e[sl], j0 + t);
                for (int i = 0; i < PER; i++) {
                    o[i] += ej * vv[t][i];
                }
            }
        }
    }
    for (int i = 0; i < PER; i++) {
        po[base * D + lane * PER + i] = o[i];
    }
    if (lane == 0) {
        pm[base] = mx;
        ps[base] = sm;
    }
`

// attnPartialWideSource is attnPartialSource for long buffers: q [HQ, D] (unscaled), k, v [HKV, CAP, D] dtype KT,
// sinks [HQ], rel [HQ, DR], rscale [HQ, DR] dtype ST, thresh [1], tau [1],
// proj [DR, R] dtype PT, idx [N] int32, inRange [N], band [N] float32 (0 or
// -1e9), qscale [1]; outputs po [HQ, B, D], pm, ps [HQ, B] for B blocks of
// CHUNK keys.
const attnPartialWideSource = kvQ8RowSource + `
    constexpr int LPR = D / CPL;
    constexpr int RPS = 32 / LPR;
    constexpr int S = (CHUNK + 31) / 32;
    constexpr int STEPS = (CHUNK + RPS - 1) / RPS;
    constexpr int TK = TKV;
    // The scores take CPLK channels a lane, D / CPLK lanes to a row, which
    // shortens their reductions; the values CPL, which keeps the output's
    // registers few.
    constexpr int LPRK = D / CPLK;
    constexpr int RPSK = 32 / LPRK;
    constexpr int STEPSK = (CHUNK + RPSK - 1) / RPSK;
    // A lane's values of a row load as 32-bit words, 16 bytes at a time
    // where they fill them, and unpack four at a time.
    constexpr int W = CPL * int(sizeof(KT)) / 4;
    constexpr int WK = CPLK * int(sizeof(KT)) / 4;
    #define LOAD_ROW(dst, ptr, NW) do { \
        const device uint* src_ = (const device uint*)(ptr); \
        for (int w_ = 0; w_ < NW; w_ += (NW % 4 == 0 ? 4 : 2)) { \
            if (NW % 4 == 0) { \
                uint4 u_ = *(const device uint4*)(src_ + w_); \
                dst[w_] = u_.x; dst[w_ + 1] = u_.y; dst[w_ + 2] = u_.z; dst[w_ + 3] = u_.w; \
            } else { \
                uint2 u_ = *(const device uint2*)(src_ + w_); \
                dst[w_] = u_.x; dst[w_ + 1] = u_.y; \
            } \
        } \
    } while (0)
    #define UNPACK(wd, c, NW) (sizeof(KT) == 1 ? float4(as_type<char4>(wd[min(c, NW - 1)])) \
        : sizeof(KT) == 2 ? float4(as_type<half4>(uint2(wd[min(2 * (c), NW - 1)], wd[min(2 * (c) + 1, NW - 1)]))) \
        : as_type<float4>(uint4(wd[min(4 * (c), NW - 1)], wd[min(4 * (c) + 1, NW - 1)], wd[min(4 * (c) + 2, NW - 1)], wd[min(4 * (c) + 3, NW - 1)])))
    uint kvh = threadgroup_position_in_grid.x / (B / BPT);
    uint sg = simdgroup_index_in_threadgroup;
    uint blk = threadgroup_position_in_grid.x % (B / BPT) * BPT + sg;
    uint lane = thread_index_in_simdgroup;
    uint rg = lane / LPR;
    uint c0 = lane % LPR * CPL;
    uint rgk = lane / LPRK;
    uint c0k = lane % LPRK * CPLK;
    int n0 = blk * CHUNK;
    // Keys past N in the last block load row N - 1 and are dropped as dead.
    int last = N - 1 - n0;

    // Key n0 + 32 * s + lane is lane's slot s: its mask, bias and score.
    bool live[S];
    bool anyLive = false;
    #pragma unroll
    for (int sl = 0; sl < S; sl++) {
        int j = 32 * sl + int(lane);
        int nj = n0 + j;
        live[sl] = j < CHUNK && nj < N && band[min(nj, N - 1)] > -1e8f;
        anyLive = anyLive || live[sl];
    }
    // A block past the live keys, as in a buffer padded beyond the
    // context, skips its K/V reads; a later block holds no sink.
    if (blk != 0 && !simd_any(anyLive)) {
        for (int g = 0; g < G; g++) {
            size_t base = size_t(kvh * G + g) * B + blk;
            for (int i = int(lane); i < D; i += 32) {
                po[base * D + i] = 0.0f;
            }
            if (lane == 0) {
                pm[base] = -INFINITY;
                ps[base] = 0.0f;
            }
        }
        return;
    }

    // Each head's bias weights, clipped and scaled, and the block's scores,
    // then its softmax weights, one row per head.
    threadgroup float wr[BPT][G][DR];
    threadgroup float sc[BPT][G][CHUNK];
    for (int g = 0; g < G; g++) {
        uint h = kvh * G + g;
        float rs = 0.0f;
        for (int d = 0; d < DR; d++) {
            float x = float(rel[h * DR + d]) * float(rscale[h * DR + d]);
            rs += x * x;
        }
        float rr = min(thresh[0] / (metal::sqrt(rs) + 1e-6f), 1.0f) * tau[0];
        for (int d = int(lane); d < DR; d += 32) {
            wr[sg][g][d] = float(rel[h * DR + d]) * float(rscale[h * DR + d]) * rr;
        }
    }

    // Scores: LPR lanes share a key's row, CPL channels each, so a step
    // covers RPS keys and a dot product reduces over LPR lanes.
    float4 qv[G][CPLK / 4];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        #pragma unroll
        for (int c = 0; c < CPLK / 4; c++) {
            uint at = (kvh * G + g) * D + c0k + 4 * c;
            qv[g][c] = qscale[0] * float4(float(q[at]), float(q[at + 1]), float(q[at + 2]), float(q[at + 3]));
        }
    }
    // A Q8 head holds CAP * (D + 4) bytes, its positions grouped as
    // kvPackSource lays them out; a block starts on a group, so its rows'
    // offsets from the block's first fit in 32 bits.
    constexpr int DP = Q8 ? D + 4 : D;
    size_t blkOff = size_t(kvh) * CAP * DP + (Q8 ? Q8_CODES(n0, D) : size_t(n0) * D);
    const device KT* kb = k + blkOff;
    const device KT* vb = v + blkOff;
    #define ROW(j) (Q8 ? ((j) / 32) * (32 * (D + 4)) + ((j) % 32) * D : (j) * D)
    #define SCALE(j) (((j) / 32) * (32 * (D + 4)) + 32 * D + ((j) % 32) * 4)
    for (int st0 = 0; st0 < STEPSK; st0 += TKK) {
        uint kr[TKK][WK];
        #pragma unroll
        for (int t = 0; t < TKK; t++) {
            int jj = min(min((st0 + t) * RPSK + int(rgk), CHUNK - 1), last);
            LOAD_ROW(kr[t], kb + ROW(jj) + c0k, WK);
        }
        #pragma unroll
        for (int t = 0; t < TKK; t++) {
            int row = (st0 + t) * RPSK + int(rgk);
            #pragma unroll
            for (int g = 0; g < G; g++) {
                float p = 0.0f;
                #pragma unroll
                for (int c = 0; c < CPLK / 4; c++) {
                    p += dot(qv[g][c], UNPACK(kr[t], c, WK));
                }
                #pragma unroll
                for (int off = LPRK / 2; off > 0; off /= 2) {
                    p += simd_shuffle_xor(p, off);
                }
                if (c0k == 0 && row < CHUNK) {
                    sc[sg][g][row] = p;
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Q8 rows' scales apply per key: K's to the scores, V's to the softmax
    // weights the values take.
    float score[G][S];
    float vsc[S];
    #pragma unroll
    for (int sl = 0; sl < S; sl++) {
        int j = 32 * sl + int(lane);
        int nj = n0 + j;
        for (int g = 0; g < G; g++) {
            score[g][sl] = -INFINITY;
        }
        vsc[sl] = Q8 && live[sl] ? *(const device float*)(vb + SCALE(j)) : 1.0f;
        if (live[sl]) {
            float ksc = Q8 ? *(const device float*)(kb + SCALE(j)) : 1.0f;
            float inr = inRange[nj];
            float bd = band[nj];
            float bias[G];
            for (int g = 0; g < G; g++) {
                bias[g] = 0.0f;
            }
            if (inr != 0.0f) {
                int col = idx[nj];
                for (int d = 0; d < DR; d++) {
                    float pr = float(PROJT ? proj[col * DR + d] : proj[d * R + col]);
                    for (int g = 0; g < G; g++) {
                        bias[g] += wr[sg][g][d] * pr;
                    }
                }
            }
            for (int g = 0; g < G; g++) {
                score[g][sl] = sc[sg][g][j] * ksc + (bias[g] * inr + bd);
            }
        }
    }

    float mx[G], sm[G];
    for (int g = 0; g < G; g++) {
        float sink = float(sinks[kvh * G + g]);
        mx[g] = blk == 0 ? sink : -INFINITY;
        #pragma unroll
        for (int sl = 0; sl < S; sl++) {
            mx[g] = max(mx[g], simd_max(score[g][sl]));
        }
        sm[g] = blk == 0 ? metal::fast::exp(sink - mx[g]) : 0.0f;
        #pragma unroll
        for (int sl = 0; sl < S; sl++) {
            int j = 32 * sl + int(lane);
            float e = live[sl] ? metal::fast::exp(score[g][sl] - mx[g]) : 0.0f;
            sm[g] += simd_sum(e);
            if (j < CHUNK) {
                sc[sg][g][j] = e * vsc[sl];
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Values in the scores' layout; the RPS row groups' sums combine last.
    float4 o[G][CPL / 4];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        #pragma unroll
        for (int c = 0; c < CPL / 4; c++) {
            o[g][c] = 0.0f;
        }
    }
    for (int st0 = 0; st0 < STEPS; st0 += TK) {
        uint vv[TK][W];
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            int jj = min(min((st0 + t) * RPS + int(rg), CHUNK - 1), last);
            LOAD_ROW(vv[t], vb + ROW(jj) + c0, W);
        }
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            int row = (st0 + t) * RPS + int(rg);
            #pragma unroll
            for (int g = 0; g < G; g++) {
                float ej = row < CHUNK ? sc[sg][g][row] : 0.0f;
                #pragma unroll
                for (int c = 0; c < CPL / 4; c++) {
                    o[g][c] += ej * UNPACK(vv[t], c, W);
                }
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < G; g++) {
        #pragma unroll
        for (int c = 0; c < CPL / 4; c++) {
            #pragma unroll
            for (int off = LPR; off < 32; off *= 2) {
                o[g][c] += simd_shuffle_xor(o[g][c], off);
            }
        }
        size_t base = size_t(kvh * G + g) * B + blk;
        if (rg == 0) {
            #pragma unroll
            for (int c = 0; c < CPL / 4; c++) {
                *(device float4*)(po + base * D + c0 + 4 * c) = o[g][c];
            }
        }
        if (lane == 0) {
            pm[base] = mx[g];
            ps[base] = sm[g];
        }
    }
    #undef ROW
    #undef SCALE
    #undef LOAD_ROW
    #undef UNPACK
`

// attnMergeSource: po [HQ, B, D], pm, ps [HQ, B]; out [HQ, D]. One thread
// per (head, channel). MERGE_OUT stores the result.
const attnMergeSource = `
    uint t = thread_position_in_grid.x;
    if (t >= HQ * D) {
        return;
    }
    uint h = t / D;
    uint c = t % D;
    float mx = -INFINITY;
    for (int b = 0; b < B; b++) {
        mx = max(mx, pm[h * B + b]);
    }
    float sum = 0.0f;
    float acc = 0.0f;
    for (int b = 0; b < B; b++) {
        float f = metal::fast::exp(pm[h * B + b] - mx);
        sum += ps[h * B + b] * f;
        acc += po[(size_t(h) * B + b) * D + c] * f;
    }
    MERGE_OUT(t, sum == 0.0f ? acc : acc / sum);
`

// The merge's stores: plain, or times the sigmoid of gate [HQ * D] dtype GT,
// computed and rounded as MLX's Sigmoid op so the product matches the
// backend's.
const (
	attnMergeStorePlain = "#define MERGE_OUT(t, r) out[t] = r\n"
	attnMergeStoreGate  = `#define MERGE_OUT(t, r) do { \
        float gx_ = gate[t]; \
        float gy_ = 1 / (1 + metal::precise::exp(metal::abs(gx_))); \
        out[t] = (r) * float(GT(gx_ < 0 ? gy_ : 1 - gy_)); \
    } while (0)
`
)

// decodeAttnKernel selects decodeAttention for the compiled one-token step.
var decodeAttnKernel = true

var (
	attnPartialKernel *mlx.MetalKernel
	attnWideKernel    *mlx.MetalKernel
	attnMergeKernel   *mlx.MetalKernel
	attnMergeGateKern *mlx.MetalKernel
)

// decodeAttention is one query's attention over the K/V buffers with the
// relative bias of relBias as its mask: q [1, HQ, 1, D] float32, kBuf and
// vBuf [1, HKV, CAP, D] float32, float16 or bfloat16, or grouped int8 as
// packKVQ8 builds them, sinks HQ values, rel, relScale, tau,
// relProj, idx, inRange and band as relBias takes them. Returns
// [1, HQ, 1, D] float32, times sigmoid(gate) when gate [HQ * D] float32 is
// given.
func (m *Model) decodeAttention(q, kBuf, vBuf, sinks, rel, relScale, tau, relProj, relProjRows, idx, inRange, band, gate tensor.Array, threshold float32) (tensor.Array, error) {
	qs, ks, ss, ps := q.Shape(), kBuf.Shape(), relScale.Shape(), relProj.Shape()
	if len(qs) != 4 || len(ks) != 4 || qs[2] != 1 || kvBufWidth(kBuf) != qs[3] || vBuf.Shape()[3] != ks[3] || vBuf.Size() != kBuf.Size() || len(ss) != 2 || len(ps) != 2 {
		return nil, fmt.Errorf("inkling2: decode attention shapes q %v k %v", qs, ks)
	}
	hq, d, hkv, capacity := qs[1], qs[3], ks[1], kvBufPositions(kBuf)
	n := band.Size()
	if n >= attnMaxKeys {
		return nil, fmt.Errorf("inkling2: decode attention leaves %d keys to the backend", n)
	}
	if hq%hkv != 0 || d%32 != 0 || n > capacity || idx.Size() != n || inRange.Size() != n || sinks.Size() != hq ||
		ss[0] != hq || rel.Size() != hq*ss[1] || ps[0] != ss[1] || tau.Size() != 1 {
		return nil, fmt.Errorf("inkling2: decode attention inputs do not fit")
	}
	q8 := isKVQ8(kBuf)
	if kBuf.Dtype() != vBuf.Dtype() || (kBuf.Dtype() != tensor.Float32 && kBuf.Dtype() != tensor.Float16 && kBuf.Dtype() != tensor.BFloat16 && !q8) {
		return nil, fmt.Errorf("inkling2: decode attention K/V dtype %v", kBuf.Dtype())
	}
	for _, a := range []tensor.Array{q, sinks, rel} {
		if a.Dtype() != tensor.Float32 && a.Dtype() != tensor.BFloat16 {
			return nil, fmt.Errorf("inkling2: decode attention input dtype %v", a.Dtype())
		}
	}
	for _, a := range []tensor.Array{tau, inRange, band} {
		if a.Dtype() != tensor.Float32 {
			return nil, fmt.Errorf("inkling2: decode attention needs float32 inputs")
		}
	}
	if idx.Dtype() != tensor.Int32 {
		return nil, fmt.Errorf("inkling2: decode attention needs int32 key distances")
	}
	proj, projT := relProj, false
	if relProjRows != nil && relProjRows.Dtype() == relProj.Dtype() && relProjRows.Size() == relProj.Size() {
		proj, projT = relProjRows, true
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	// Only the wide kernel reads int8 rows, in blocks that start on a group.
	wide := n >= attnWideKeys || q8
	if wide && kBuf.Dtype() == tensor.BFloat16 {
		return nil, fmt.Errorf("inkling2: the wide decode attention kernel reads fp32, fp16 or int8 K/V")
	}
	if q8 && attnBlockKeys(n)%kvQ8Group != 0 {
		return nil, fmt.Errorf("inkling2: int8 decode attention needs blocks of whole groups")
	}
	partIn := []string{"q", "k", "v", "sinks", "rel", "rscale", "thresh", "tau", "proj", "idx", "inRange", "band", "qscale"}
	part, err := m.rowKernel(&attnPartialKernel, "inkling2_attn_partial", partIn, []string{"po", "pm", "ps"}, attnPartialSource)
	if wide {
		part, err = m.rowKernel(&attnWideKernel, "inkling2_attn_partial_wide", partIn, []string{"po", "pm", "ps"}, attnPartialWideSource)
	}
	if err != nil {
		return nil, err
	}
	if gate != nil && (gate.Size() != hq*d || (gate.Dtype() != tensor.Float32 && gate.Dtype() != tensor.BFloat16)) {
		return nil, fmt.Errorf("inkling2: decode attention gate %v does not fit", gate.Shape())
	}
	mergeIn := []string{"po", "pm", "ps"}
	merge, err := m.rowKernel(&attnMergeKernel, "inkling2_attn_merge", mergeIn, []string{"out"}, attnMergeStorePlain+attnMergeSource)
	if gate != nil {
		merge, err = m.rowKernel(&attnMergeGateKern, "inkling2_attn_merge_gate", append(mergeIn, "gate"), []string{"out"}, attnMergeStoreGate+attnMergeSource)
	}
	if err != nil {
		return nil, err
	}
	g := hq / hkv
	bpt := max(1, min(attnBlocksPerGroup, 1024/(32*g)))
	sgs, tk := g, attnTK
	if wide {
		// A threadgroup's blocks keep their scores and bias weights in its
		// 32 KB of threadgroup memory.
		bpt, sgs, tk = attnBlocksPerGroup, 1, attnWideTK
		for bpt > 1 && bpt*g*(attnBlockKeys(n)+ss[1])*4 > 32768 {
			bpt /= 2
		}
		if g*(attnBlockKeys(n)+ss[1])*4 > 32768 || attnChannelsPerLane%4 != 0 || d%attnChannelsPerLane != 0 || 32%(d/attnChannelsPerLane) != 0 {
			return nil, fmt.Errorf("inkling2: decode attention block does not fit")
		}
	}
	blocks := (attnBlocks(n) + bpt - 1) / bpt * bpt
	arr := func(a tensor.Array) *mlx.Array { return a.(*mlx.Array) }

	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	for _, err := range []error{
		cfg.AddOutputArg([]int{hq, blocks, d}, mlx.Float32),
		cfg.AddOutputArg([]int{hq, blocks}, mlx.Float32),
		cfg.AddOutputArg([]int{hq, blocks}, mlx.Float32),
		cfg.SetGrid(hkv*blocks*32*sgs, 1, 1),
		cfg.SetThreadGroup(32*sgs*bpt, 1, 1),
		cfg.AddTemplateArgInt("BPT", bpt),
		cfg.AddTemplateArgInt("D", d),
		cfg.AddTemplateArgInt("G", g),
		cfg.AddTemplateArgInt("B", blocks),
		cfg.AddTemplateArgInt("TKV", tk),
		cfg.AddTemplateArgInt("N", n),
		cfg.AddTemplateArgInt("CAP", capacity),
		cfg.AddTemplateArgInt("DR", ss[1]),
		cfg.AddTemplateArgInt("R", ps[1]),
		cfg.AddTemplateArgDtype("ST", mlx.Dtype(relScale.Dtype())),
		cfg.AddTemplateArgDtype("PT", mlx.Dtype(relProj.Dtype())),
		cfg.AddTemplateArgBool("PROJT", projT),
		cfg.AddTemplateArgDtype("KT", mlx.Dtype(kBuf.Dtype())),
	} {
		if err != nil {
			return nil, err
		}
	}
	if wide {
		// fp16 rows read at bandwidth with the values' split; int8 rows,
		// half the bytes, left the scores' reductions as the cost.
		cplk, tkk := attnChannelsPerLane, attnWideTK
		if q8 {
			cplk, tkk = attnScoreChannelsPerLane, attnScoreTK
		}
		for _, err := range []error{
			cfg.AddTemplateArgInt("CPL", attnChannelsPerLane),
			cfg.AddTemplateArgInt("CPLK", cplk),
			cfg.AddTemplateArgInt("TKK", tkk),
			cfg.AddTemplateArgBool("Q8", q8),
			cfg.AddTemplateArgInt("CHUNK", attnBlockKeys(n)),
		} {
			if err != nil {
				return nil, err
			}
		}
	}
	scale := float32(1 / math.Sqrt(float64(d)))
	outs, err := part.Apply([]*mlx.Array{arr(q), arr(kBuf), arr(vBuf), arr(sinks), arr(rel), arr(relScale),
		arr(m.o.scalar(threshold)), arr(tau), arr(proj), arr(idx), arr(inRange), arr(band), arr(m.o.scalar(scale))}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: attention partials: %w", err)
	}
	defer func() {
		for _, o := range outs {
			o.Free()
		}
	}()

	cfg2 := mlx.NewMetalKernelConfig()
	defer cfg2.Free()
	for _, err := range []error{
		cfg2.AddOutputArg([]int{1, hq, 1, d}, mlx.Float32),
		cfg2.SetGrid(hq*d, 1, 1),
		cfg2.SetThreadGroup(min(hq*d, 256), 1, 1),
		cfg2.AddTemplateArgInt("HQ", hq),
		cfg2.AddTemplateArgInt("D", d),
		cfg2.AddTemplateArgInt("B", blocks),
	} {
		if err != nil {
			return nil, err
		}
	}
	mergeArgs := []*mlx.Array{outs[0], outs[1], outs[2]}
	if gate != nil {
		mergeArgs = append(mergeArgs, arr(gate))
		if err := cfg2.AddTemplateArgDtype("GT", mlx.Dtype(gate.Dtype())); err != nil {
			return nil, err
		}
	}
	res, err := merge.Apply(mergeArgs, cfg2, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: attention merge: %w", err)
	}
	return res[0], nil
}

// attnBlocks is the number of key blocks for n keys.
func attnBlocks(n int) int {
	k := attnBlockKeys(n)
	return max(1, (n+k-1)/k)
}

// attnBlockKeys is the keys per block for a buffer of n keys: 32, a
// simdgroup's lanes, for the first kernel, more for the wide one, whose
// block setup and partial sums cost the same at any size. At 124K keys its
// 256 per block ran in 1.6 ms against the first kernel's 2.0; at 65K, 128
// per block in 0.9 against 1.1. A block's key range depends only on n's
// size class, so growing the buffer within one keeps the sums' order.
func attnBlockKeys(n int) int {
	switch {
	case attnKeysPerBlock > 0:
		return attnKeysPerBlock
	case n < attnWideKeys:
		return 32
	case n < 98304:
		return 128
	}
	return 256
}

// attnKeysPerBlock, when set, overrides attnBlockKeys. attnTK is the keys
// whose K or V rows the first kernel's lanes load at once, attnWideTK the
// steps of rows the wide kernel's do, and attnChannelsPerLane the channels
// of a row a wide lane holds; for int8 rows the scores take
// attnScoreChannelsPerLane, attnScoreTK steps at once (124K keys: 1.24 ->
// 1.08 ms against the values' split). attnBlocksPerGroup blocks share a
// threadgroup: past the context most blocks are empty, and launching each
// alone cost more than its exit. Below attnWideKeys the first kernel's
// three simdgroups per block fill the GPU better: at a 400-token prompt the
// wide one decoded 3.5% slower.
var (
	attnKeysPerBlock         = 0
	attnTK                   = 8
	attnWideTK               = 4
	attnBlocksPerGroup       = 4
	attnChannelsPerLane      = 8
	attnScoreChannelsPerLane = 16
	attnScoreTK              = 1
	attnWideKeys             = 8192
)

// attnMaxKeys is where MLX's two-pass attention would take over. The
// kernels here skip the buffer's padding past the context and read fp16 K/V
// directly, so they stay ahead of it at every length the context allows (at
// 50K keys they ran at twice its tokens per second).
var attnMaxKeys = 1 << 20
