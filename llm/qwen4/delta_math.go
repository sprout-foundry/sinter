//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"

	"github.com/sprout-foundry/sinter/tensor"
)

// gatedDeltaUpdate runs the Gated DeltaNet recurrence over a sequence:
//
//	state = state * g_t
//	kv_mem = sum_dk(state * k_t)
//	delta = (v_t - kv_mem) * beta_t
//	state = state + k_t * delta
//	y_t = sum_dk(state * q_t)
//
// q, k are [B, S, Hk, Dk]; v is [B, S, Hv, Dv]; g and beta are [B, S, Hv];
// state is [B, Hv, Dv, Dk] or nil. It returns y [B, S, Hv, Dv] and the final
// state. With Metal it is one fused kernel launch; otherwise the per-step ops.
func gatedDeltaUpdate(q, k, v, g, beta, state tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, tensor.Array, error) {
	if b.Available() {
		y, ns, err := fusedGatedDeltaUpdate(q, k, v, g, beta, state, b, s)
		if err == nil {
			return y, ns, nil
		}
	}
	return gatedDeltaUpdateOps(q, k, v, g, beta, state, b, s)
}

func freeAll(xs []tensor.Array) {
	for _, x := range xs {
		x.Free()
	}
}

func freeArr(a tensor.Array) {
	if a != nil {
		a.Free()
	}
}

func gatedDeltaUpdateOps(q, k, v, g, beta, state tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, tensor.Array, error) {
	qs := q.Shape()
	B, S, Hk, Dk := qs[0], qs[1], qs[2], qs[3]
	vs := v.Shape()
	Hv, Dv := vs[2], vs[3]

	repeat := Hv / Hk
	var qR, kR tensor.Array
	var err error
	if repeat > 1 {
		if qR, err = b.RepeatAxis(q, repeat, 2, s); err != nil {
			return nil, nil, fmt.Errorf("repeat q: %w", err)
		}
		defer qR.Free()
		if kR, err = b.RepeatAxis(k, repeat, 2, s); err != nil {
			return nil, nil, fmt.Errorf("repeat k: %w", err)
		}
		defer kR.Free()
	} else {
		qR, kR = q, k
	}

	var cur tensor.Array
	owned := false
	if state != nil {
		cur = state
	} else {
		// The recurrence accumulates in fp32; a bf16 state loses the delta rule's precision.
		if cur, err = b.Zeros([]int{B, Hv, Dv, Dk}, tensor.Float32, s); err != nil {
			return nil, nil, err
		}
		owned = true
	}

	ys := make([]tensor.Array, 0, S)
	for t := 0; t < S; t++ {
		yt, next, err := gatedDeltaStep(b, s, cur, qR, kR, v, g, beta, t, B, Hv, Dv, Dk)
		if owned {
			cur.Free()
		}
		if err != nil {
			freeAll(ys)
			return nil, nil, err
		}
		cur = next
		owned = true
		ys = append(ys, yt)
	}
	y, err := b.ConcatenateAxis(ys, 1, s)
	freeAll(ys)
	if err != nil {
		cur.Free()
		return nil, nil, fmt.Errorf("concat y: %w", err)
	}
	return y, cur, nil
}

// gatedDeltaStep is one recurrence step at position t. The inputs other
// than state are sliced here; q and k are already head-broadcast.
func gatedDeltaStep(b tensor.Backend, s tensor.Stream, state, q, k, v, g, beta tensor.Array, t, B, Hv, Dv, Dk int) (tensor.Array, tensor.Array, error) {
	fail := func(err error) (tensor.Array, tensor.Array, error) { return nil, nil, err }

	qt, err := b.Slice(q, []int{0, t, 0, 0}, []int{B, t + 1, Hv, Dk}, []int{1, 1, 1, 1}, s)
	if err != nil {
		return fail(err)
	}
	defer qt.Free()
	kt, err := b.Slice(k, []int{0, t, 0, 0}, []int{B, t + 1, Hv, Dk}, []int{1, 1, 1, 1}, s)
	if err != nil {
		return fail(err)
	}
	defer kt.Free()
	vt, err := b.Slice(v, []int{0, t, 0, 0}, []int{B, t + 1, Hv, Dv}, []int{1, 1, 1, 1}, s)
	if err != nil {
		return fail(err)
	}
	defer vt.Free()
	gt, err := b.Slice(g, []int{0, t, 0}, []int{B, t + 1, Hv}, []int{1, 1, 1}, s)
	if err != nil {
		return fail(err)
	}
	defer gt.Free()
	bt, err := b.Slice(beta, []int{0, t, 0}, []int{B, t + 1, Hv}, []int{1, 1, 1}, s)
	if err != nil {
		return fail(err)
	}
	defer bt.Free()

	// State and gates go to 5D so the per-head scalars broadcast over [Dv, Dk].
	s5, err := b.Reshape(state, []int{B, 1, Hv, Dv, Dk}, s)
	if err != nil {
		return fail(err)
	}
	defer s5.Free()
	g5, err := b.Reshape(gt, []int{B, 1, Hv, 1, 1}, s)
	if err != nil {
		return fail(err)
	}
	defer g5.Free()
	decayed, err := b.Multiply(s5, g5, s)
	if err != nil {
		return fail(err)
	}
	defer decayed.Free()

	k5, err := b.Reshape(kt, []int{B, 1, Hv, 1, Dk}, s)
	if err != nil {
		return fail(err)
	}
	defer k5.Free()
	prod, err := b.Multiply(decayed, k5, s)
	if err != nil {
		return fail(err)
	}
	defer prod.Free()
	kvMem, err := b.Sum(prod, []int{4}, false, s)
	if err != nil {
		return fail(err)
	}
	defer kvMem.Free()

	diff, err := b.Subtract(vt, kvMem, s)
	if err != nil {
		return fail(err)
	}
	defer diff.Free()
	b4, err := b.Reshape(bt, []int{B, 1, Hv, 1}, s)
	if err != nil {
		return fail(err)
	}
	defer b4.Free()
	delta, err := b.Multiply(diff, b4, s)
	if err != nil {
		return fail(err)
	}
	defer delta.Free()

	d5, err := b.Reshape(delta, []int{B, 1, Hv, Dv, 1}, s)
	if err != nil {
		return fail(err)
	}
	defer d5.Free()
	outer, err := b.Multiply(k5, d5, s)
	if err != nil {
		return fail(err)
	}
	defer outer.Free()
	next5, err := b.Add(decayed, outer, s)
	if err != nil {
		return fail(err)
	}
	defer next5.Free()

	q5, err := b.Reshape(qt, []int{B, 1, Hv, 1, Dk}, s)
	if err != nil {
		return fail(err)
	}
	defer q5.Free()
	yProd, err := b.Multiply(next5, q5, s)
	if err != nil {
		return fail(err)
	}
	defer yProd.Free()
	y, err := b.Sum(yProd, []int{4}, false, s)
	if err != nil {
		return fail(err)
	}
	yCast, err := b.AsType(y, q.Dtype(), s)
	y.Free()
	if err != nil {
		return fail(err)
	}
	next, err := b.Reshape(next5, []int{B, Hv, Dv, Dk}, s)
	if err != nil {
		yCast.Free()
		return fail(err)
	}
	return yCast, next, nil
}
