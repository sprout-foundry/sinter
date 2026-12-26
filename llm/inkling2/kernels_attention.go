//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"math"
	"sync"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// Fused prefill attention for Inkling's relative-position bias.
//
// The eager path materializes a [heads, L, S+1] fp32 bias gathered by
// distance, a band mask over the same shape, and the scores inside
// fast.scaled_dot_product_attention, then adds a zero key row for the sink.
// This kernel is a flash-attention port of the one in mlx-lm's Inkling 2
// model (ml-explore/mlx-lm PR #2086, MIT): one threadgroup owns 32 queries
// of one (batch, head), tiles the keys in blocks of 16, applies the bias by
// distance and the sliding window without materializing either, and seeds
// each row's online softmax with its sink logit. The matrix products run on
// simdgroup_matrix, the GPU's 8x8 MMA.
//
// The threadgroup is 128 threads: 4 simdgroups, each owning 8 of the 32
// queries.

const (
	relAttnQueriesPerGroup = 32
	relAttnThreads         = 128
	relAttnKeyTile         = 16
	relAttnKernelName      = "inkling2_relative_attention"
)

var (
	relAttnKernelMu sync.Mutex
	relAttnKernel   *mlx.MetalKernel
)

const relAttnSource = `
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int LDK = D + 8;
    constexpr int LDV = D + 8;
    const int L = sizes[0];
    const int S = sizes[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int batch = threadgroup_position_in_grid.z;
    const int head = threadgroup_position_in_grid.y;
    const int kv_head = head / (HQ / HKV);
    const int q0 = threadgroup_position_in_grid.x * BQ;
    const int start = key_start[batch];
    const float qscale = scale[0] * LOG2E;

    // The lane holds row fm and columns fn, fn+1 of each 8x8 fragment.
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const int diag = S - L + row;

    // q and k are clipped and v has unit RMS, so half holds them.
    threadgroup half Ks[BK * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            const device T* qp = q + batch * q_strides[0] + head * q_strides[1]
                + row * q_strides[2] + db * 8 + fn;
            qv = half2(float(qp[0]), float(qp[1]));
        }
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }
    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    // The online softmax starts from the sink, which stands for a key with
    // value zero, so it contributes to the normalizer and never to acc.
    float row_max = row_ok ? float(sinks[(batch * L + row) * HQ + head]) * LOG2E : 0.0f;
    float row_sum = 1.0f;
    const int bias_row = batch * L + (row_ok ? row : 0);
    const device T* bias = rel + (size_t(bias_row) * HQ + head) * R;

    const int first_diag = S - L + q0;
    const int last_diag = S - L + min(q0 + BQ, L) - 1;
    int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
    first_key = max(first_key, start);
    const device T* k_head = k + batch * k_strides[0] + kv_head * k_strides[1];
    const device T* v_head = v + batch * v_strides[0] + kv_head * v_strides[1];

    for (int k0 = first_key / BK * BK; k0 <= last_diag; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int it = 0; it < BK * D / 8 / TG; ++it) {
            const int c = int(tid) + it * TG;
            const int r = c / (D / 8);
            const int col = (c % (D / 8)) * 8;
            const int key = k0 + r;
            vec<T, 4> kv[2] = {vec<T, 4>(0), vec<T, 4>(0)};
            vec<T, 4> vv[2] = {vec<T, 4>(0), vec<T, 4>(0)};
            if (key < S) {
                auto kp = (const device vec<T, 4>*)(k_head + key * k_strides[2] + col);
                auto vp = (const device vec<T, 4>*)(v_head + key * v_strides[2] + col);
                kv[0] = kp[0];
                kv[1] = kp[1];
                vv[0] = vp[0];
                vv[1] = vp[1];
            }
            auto kd = (threadgroup half4*)(Ks + r * LDK + col);
            auto vd = (threadgroup half4*)(Vs + r * LDV + col);
            kd[0] = half4(kv[0]);
            kd[1] = half4(kv[1]);
            vd[0] = half4(vv[0]);
            vd[1] = half4(vv[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= L) {
            continue;
        }

        simdgroup_float8x8 scores[BK / 8];
        #pragma unroll
        for (int kb = 0; kb < BK / 8; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, Ks + kb * 8 * LDK + db * 8, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }

        float tile_max = -INFINITY;
        // A tile every row of this simdgroup sees whole, farther than R
        // from all of them, needs neither the mask nor the bias.
        const int sg_first_diag = S - L + q0 + int(sg) * 8;
        const bool far = (WINDOW == 0 || WINDOW > R) && q0 + int(sg) * 8 + 7 < L && k0 >= start
            && sg_first_diag - (k0 + BK - 1) >= R
            && (WINDOW == 0 || sg_first_diag + 7 - k0 < WINDOW);
        if (far) {
            #pragma unroll
            for (int kb = 0; kb < BK / 8; ++kb) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float s = scores[kb].thread_elements()[e] * qscale;
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
        } else {
            #pragma unroll
            for (int kb = 0; kb < BK / 8; ++kb) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int key = k0 + kb * 8 + fn + e;
                    const int d = diag - key;
                    const bool visible = row_ok && d >= 0 && key >= start
                        && (WINDOW == 0 || d < WINDOW);
                    float s = -INFINITY;
                    if (visible) {
                        s = scores[kb].thread_elements()[e] * qscale;
                        if (d < R) {
                            s += float(bias[d]) * LOG2E;
                        }
                    }
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
        }
        // The 4 lanes of a row are lane ^ 1 and lane ^ 8 apart.
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        const float new_max = max(row_max, tile_max);
        const float factor = fast::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_half8x8 probs[BK / 8];
        #pragma unroll
        for (int kb = 0; kb < BK / 8; ++kb) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float p = fast::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = half(p);
                tile_sum += p;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;
        #pragma unroll
        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            #pragma unroll
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }

    if (row_ok) {
        device float* op = out + (size_t(batch * L + row) * HQ + head) * D;
        #pragma unroll
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = acc[db].thread_elements()[0] / row_sum;
            op[db * 8 + fn + 1] = acc[db].thread_elements()[1] / row_sum;
        }
    }
`

// fusedRelativeAttention runs the fused prefill attention. q is
// [B, Hq, L, D]; k and v are [B, Hkv, S, D]; rel is [B, L, Hq, R], the bias
// at distances below R; sinks is [B, Hq, L, 1]. The queries are the last L
// positions of the key buffer, so query i sits at key index S-L+i and the
// distance to key j is S-L+i-j. leading is the number of invalid slots at
// the front of the key buffer (0 when every key is valid); window is the
// sliding window or 0 for full attention. Inputs are cast to relAttnDtype
// and the matrix products run in half. The result is [B, L, Hq, D] fp32,
// the eager path's merged layout and dtype.
func (m *Model) fusedRelativeAttention(q, k, v, rel, sinks tensor.Array, leading, window int) (tensor.Array, error) {
	b, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	qs := q.Shape()
	batch, hq, l, d := qs[0], qs[1], qs[2], qs[3]
	hkv := k.Shape()[1]
	seq := k.Shape()[2]
	r := rel.Shape()[3]
	if rs := rel.Shape(); rs[1] != l || rs[2] != hq {
		return nil, fmt.Errorf("inkling2: relative attention: bias bank %v is not [B, L, Hq, R]", rs)
	}

	relAttnKernelMu.Lock()
	if relAttnKernel == nil {
		kern, kerr := mlx.NewMetalKernel(relAttnKernelName,
			[]string{"q", "k", "v", "rel", "sinks", "key_start", "sizes", "scale"},
			[]string{"out"}, relAttnSource, true, false)
		if kerr != nil {
			relAttnKernelMu.Unlock()
			return nil, kerr
		}
		relAttnKernel = kern
	}
	kern := relAttnKernel
	relAttnKernelMu.Unlock()

	relC := b.RetainArray(rel)
	if rel.Dtype() != relAttnDtype {
		if relC, err = b.AsType(rel, relAttnDtype, s); err != nil {
			return nil, fmt.Errorf("inkling2: relative attention: rel cast: %w", err)
		}
	}
	defer relC.Free()
	// The kernel indexes sinks as [B, L, Hq, 1] too.
	sinksT, err := b.TransposeAxes(sinks, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: relative attention: sinks transpose: %w", err)
	}
	defer sinksT.Free()
	sinksC, err := b.AsType(sinksT, tensor.Float32, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: relative attention: sinks cast: %w", err)
	}
	defer sinksC.Free()
	qC, err := b.AsType(q, relAttnDtype, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: relative attention: q cast: %w", err)
	}
	defer qC.Free()
	kC, err := b.AsType(k, relAttnDtype, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: relative attention: k cast: %w", err)
	}
	defer kC.Free()
	vC, err := b.AsType(v, relAttnDtype, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: relative attention: v cast: %w", err)
	}
	defer vC.Free()

	keyStartArr, err := b.NewArrayFromInt32([]int32{int32(leading)}, []int{batch})
	if err != nil {
		return nil, fmt.Errorf("inkling2: relative attention: key start: %w", err)
	}
	defer keyStartArr.Free()
	sizes, err := b.NewArrayFromInt32([]int32{int32(l), int32(seq)}, []int{2})
	if err != nil {
		return nil, fmt.Errorf("inkling2: relative attention: sizes: %w", err)
	}
	defer sizes.Free()
	scale := m.o.scalar(float32(1.0 / math.Sqrt(float64(d))))

	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg([]int{batch, l, hq, d}, mlx.Float32); err != nil {
		return nil, err
	}
	groups := (l + relAttnQueriesPerGroup - 1) / relAttnQueriesPerGroup * relAttnThreads
	if err := cfg.SetGrid(groups, hq, batch); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(relAttnThreads, 1, 1); err != nil {
		return nil, err
	}
	for _, ta := range []struct {
		name  string
		value int
	}{{"D", d}, {"HQ", hq}, {"HKV", hkv}, {"R", r}, {"WINDOW", window}, {"BQ", relAttnQueriesPerGroup}, {"TG", relAttnThreads}, {"BK", relAttnKeyTile}} {
		if err := cfg.AddTemplateArgInt(ta.name, ta.value); err != nil {
			return nil, err
		}
	}
	if err := cfg.AddTemplateArgDtype("T", mlx.Dtype(relAttnDtype)); err != nil {
		return nil, err
	}
	outs, err := kern.Apply([]*mlx.Array{
		qC.(*mlx.Array), kC.(*mlx.Array), vC.(*mlx.Array), relC.(*mlx.Array),
		sinksC.(*mlx.Array), keyStartArr.(*mlx.Array), sizes.(*mlx.Array), scale.(*mlx.Array),
	}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: relative attention: %w", err)
	}
	if len(outs) != 1 {
		for _, o := range outs {
			o.Free()
		}
		return nil, fmt.Errorf("inkling2: relative attention: got %d outputs, want 1", len(outs))
	}
	return outs[0], nil
}
