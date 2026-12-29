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
// attnBlocksPerGroup blocks to a threadgroup. A block's scores sit one per lane, so its K and V rows load in
// batches rather than one dependent online-softmax step per key. Each live
// key's bias is computed as relBiasSource does. The second kernel merges the
// blocks' partial softmax sums the way MLX's two-pass attention does.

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
	attnMergeKernel   *mlx.MetalKernel
	attnMergeGateKern *mlx.MetalKernel
)

// decodeAttention is one query's attention over the K/V buffers with the
// relative bias of relBias as its mask: q [1, HQ, 1, D] float32, kBuf and
// vBuf [1, HKV, CAP, D] float32, sinks HQ values, rel, relScale, tau,
// relProj, idx, inRange and band as relBias takes them. Returns
// [1, HQ, 1, D] float32, times sigmoid(gate) when gate [HQ * D] float32 is
// given.
func (m *Model) decodeAttention(q, kBuf, vBuf, sinks, rel, relScale, tau, relProj, relProjRows, idx, inRange, band, gate tensor.Array, threshold float32) (tensor.Array, error) {
	qs, ks, ss, ps := q.Shape(), kBuf.Shape(), relScale.Shape(), relProj.Shape()
	if len(qs) != 4 || len(ks) != 4 || qs[2] != 1 || ks[3] != qs[3] || vBuf.Size() != kBuf.Size() || len(ss) != 2 || len(ps) != 2 {
		return nil, fmt.Errorf("inkling2: decode attention shapes q %v k %v", qs, ks)
	}
	hq, d, hkv, capacity := qs[1], qs[3], ks[1], ks[2]
	n := band.Size()
	if n >= attnMaxKeys {
		return nil, fmt.Errorf("inkling2: decode attention leaves %d keys to the backend", n)
	}
	if hq%hkv != 0 || d%32 != 0 || n > capacity || idx.Size() != n || inRange.Size() != n || sinks.Size() != hq ||
		ss[0] != hq || rel.Size() != hq*ss[1] || ps[0] != ss[1] || tau.Size() != 1 {
		return nil, fmt.Errorf("inkling2: decode attention inputs do not fit")
	}
	if kBuf.Dtype() != vBuf.Dtype() || (kBuf.Dtype() != tensor.Float32 && kBuf.Dtype() != tensor.Float16 && kBuf.Dtype() != tensor.BFloat16) {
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
	part, err := m.rowKernel(&attnPartialKernel, "inkling2_attn_partial",
		[]string{"q", "k", "v", "sinks", "rel", "rscale", "thresh", "tau", "proj", "idx", "inRange", "band", "qscale"},
		[]string{"po", "pm", "ps"}, attnPartialSource)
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
	blocks := (attnBlocks(n) + bpt - 1) / bpt * bpt
	arr := func(a tensor.Array) *mlx.Array { return a.(*mlx.Array) }

	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	for _, err := range []error{
		cfg.AddOutputArg([]int{hq, blocks, d}, mlx.Float32),
		cfg.AddOutputArg([]int{hq, blocks}, mlx.Float32),
		cfg.AddOutputArg([]int{hq, blocks}, mlx.Float32),
		cfg.SetGrid(hkv*blocks*32*g, 1, 1),
		cfg.SetThreadGroup(32*g*bpt, 1, 1),
		cfg.AddTemplateArgInt("BPT", bpt),
		cfg.AddTemplateArgInt("D", d),
		cfg.AddTemplateArgInt("G", g),
		cfg.AddTemplateArgInt("B", blocks),
		cfg.AddTemplateArgInt("TKV", attnTK),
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

// attnBlocks is the number of key blocks for n keys: one simdgroup's lanes
// hold a block's scores, so a block has at most 32 keys.
func attnBlocks(n int) int {
	return max(1, (n+attnKeysPerBlock-1)/attnKeysPerBlock)
}

// attnKeysPerBlock and attnTK are the first kernel's keys per block and
// the keys whose K or V rows each lane loads at once. attnBlocksPerGroup
// blocks share a threadgroup: past the context most blocks are empty, and
// launching each alone cost more than its exit.
var (
	attnKeysPerBlock   = 32
	attnTK             = 8
	attnBlocksPerGroup = 4
)

// attnMaxKeys is where MLX's two-pass attention would take over. The
// kernels here skip the buffer's padding past the context and read fp16 K/V
// directly, so they stay ahead of it at every length the context allows (at
// 50K keys they ran at twice its tokens per second).
var attnMaxKeys = 1 << 20
