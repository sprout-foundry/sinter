//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// Compiled verify is the compiled decode step generalized to k query rows:
// the graph a speculative round needs to score k draft tokens in one pass.
// It shares the decode's fixed-capacity K/V buffers and conv windows, so a
// round is: draft k ids, run the verify closure at pos, compare its k
// logits rows against the drafts, keep the matching prefix, and roll the
// state back to its length.
//
// inputs  = ids [1,k], pos [k] (pos .. pos+k-1), ring pos [k],
//	          then per slot (k, v, 4 conv windows) — as in decode
// outputs = per slot (k, v, 4 conv windows after all k rows),
//	          then per slot 4 conv-input rows [1,k,H] (the x each conv saw),
//	          then logits [1,k,V]
//
// The conv-input rows are what a rollback needs: the window after j rows is
// the last kernel-1 rows of (old window ++ inputs[0:j]), which Go can cut
// from them without re-running anything. K/V rows at or past pos+j are
// never read (the mask excludes them) and are overwritten by the next step.

// compiledVerify holds the k-row closure. It borrows the decode's buffers.
type compiledVerify struct {
	closure *mlx.Closure
	plain   *mlx.Closure
	rows    int
}

// PrepareCompiledVerify traces and compiles the k-row step on top of the
// prepared decode. The decode stays usable between rounds.
func (m *Model) PrepareCompiledVerify(rows int) error {
	if rows < 2 {
		return fmt.Errorf("inkling2: compiled verify needs at least 2 rows, got %d", rows)
	}
	if m.cd == nil || m.cd.closure == nil {
		return fmt.Errorf("inkling2: compiled verify needs a prepared decode")
	}
	m.ReleaseCompiledVerify()
	cd := m.cd

	lead, inputs, err := m.compiledVerifyPlaceholders(cd, rows)
	if err != nil {
		return err
	}
	plain, err := mlx.NewClosure(func(in []*mlx.Array) ([]*mlx.Array, error) {
		return m.compiledVerifyBody(in, rows)
	})
	if err != nil {
		freeArrays(lead)
		return fmt.Errorf("inkling2: compiled verify: new closure: %w", err)
	}
	// Same mode the decode used, so the two graphs see the same ops.
	compiled, err := plain.Compile(false)
	if err != nil {
		plain.Free()
		freeArrays(lead)
		return fmt.Errorf("inkling2: compiled verify: compile: %w", err)
	}
	cv := &compiledVerify{closure: compiled, plain: plain, rows: rows}
	m.cv = cv

	// Trace on zero clones; the real state must survive untouched.
	dummies := make([]*mlx.Array, 0, len(inputs))
	for _, a := range inputs {
		z, zerr := m.b.Zeros(a.Shape(), tensor.Dtype(a.Dtype()), m.s)
		if zerr != nil {
			freeArrays(lead)
			freeArrays(dummies)
			m.ReleaseCompiledVerify()
			return fmt.Errorf("inkling2: compiled verify: trace dummy: %w", zerr)
		}
		dummies = append(dummies, z.(*mlx.Array))
	}
	outs, err := compiled.Apply(dummies)
	freeArrays(dummies)
	freeArrays(lead)
	if err != nil {
		if ce := mlx.LastClosureError(); ce != nil {
			err = ce
		}
		m.ReleaseCompiledVerify()
		return fmt.Errorf("inkling2: compiled verify: trace apply: %w", err)
	}
	freeArrays(outs)
	return nil
}

// ReleaseCompiledVerify frees the verify closure.
func (m *Model) ReleaseCompiledVerify() {
	if m.cv == nil {
		return
	}
	if m.cv.closure != nil {
		m.cv.closure.Free()
	}
	if m.cv.plain != nil {
		m.cv.plain.Free()
	}
	m.cv = nil
}

// compiledVerifyPlaceholders builds the trace inputs: the lead ids/pos/
// ring arrays are new (owned by the caller), the per-slot state is the
// decode's own and must not be freed. It returns both parts.
func (m *Model) compiledVerifyPlaceholders(cd *compiledDecode, rows int) (lead []*mlx.Array, inputs []*mlx.Array, err error) {
	inputs = make([]*mlx.Array, 0, compiledLeadIO+slotIO*len(cd.kBufs))
	ids, err := m.b.NewArrayFromInt64(make([]int64, rows), []int{1, rows})
	if err != nil {
		return nil, nil, err
	}
	lead = append(lead, ids.(*mlx.Array))
	inputs = append(inputs, ids.(*mlx.Array))
	pos, err := m.b.NewArrayFromInt32(make([]int32, rows), []int{rows})
	if err != nil {
		freeArrays(lead)
		return nil, nil, err
	}
	lead = append(lead, pos.(*mlx.Array))
	inputs = append(inputs, pos.(*mlx.Array))
	ringPos, err := m.b.NewArrayFromInt32(make([]int32, rows), []int{rows})
	if err != nil {
		freeArrays(lead)
		return nil, nil, err
	}
	lead = append(lead, ringPos.(*mlx.Array))
	inputs = append(inputs, ringPos.(*mlx.Array))
	for slot := range cd.kBufs {
		inputs = append(inputs, cd.kBufs[slot].(*mlx.Array), cd.vBufs[slot].(*mlx.Array))
		for _, w := range cd.convs[slot] {
			inputs = append(inputs, w.(*mlx.Array))
		}
	}
	return lead, inputs, nil
}

// verifyResult is one verify pass: the k logits rows, the per-slot state
// after all k rows, and the per-slot conv-input rows. The caller owns all
// of it through free.
type verifyResult struct {
	rows   int
	logits tensor.Array // [1,k,V]

	kBufs, vBufs []tensor.Array // per slot, after k rows
	convs        []convWindows  // per slot, after k rows
	convIn       []convWindows  // per slot, the k conv-input rows [1,k,H] each

	stream *mlx.Stream
}

func (r *verifyResult) free() {
	for i := range r.kBufs {
		freeArr(r.kBufs[i])
		freeArr(r.vBufs[i])
		for w := range r.convs[i] {
			freeArr(r.convs[i][w])
			freeArr(r.convIn[i][w])
		}
	}
	freeArr(r.logits)
}

// ForwardVerifyCompiled runs the k-row step on ids [1,k] at pos without
// committing anything to the decode state. The result's logits are
// evaluated; the state arrays are lazy until read.
func (m *Model) ForwardVerifyCompiled(ids tensor.Array, pos int) (*verifyResult, error) {
	cv := m.cv
	cd := m.cd
	if cv == nil || cv.closure == nil {
		return nil, fmt.Errorf("inkling2: compiled verify not prepared")
	}
	if s := ids.Shape(); len(s) != 2 || s[0] != 1 || s[1] != cv.rows {
		return nil, fmt.Errorf("inkling2: compiled verify: ids %v, want [1,%d]", s, cv.rows)
	}
	if pos+cv.rows > cd.capacity {
		return nil, fmt.Errorf("inkling2: compiled verify: pos %d + %d rows exceeds capacity %d", pos, cv.rows, cd.capacity)
	}
	posV := make([]int32, cv.rows)
	ringV := make([]int32, cv.rows)
	for i := range posV {
		posV[i] = int32(pos + i)
		ringV[i] = int32((pos + i) % cd.ringLen)
	}
	posArr, err := m.b.NewArrayFromInt32(posV, []int{cv.rows})
	if err != nil {
		return nil, err
	}
	defer posArr.Free()
	ringArr, err := m.b.NewArrayFromInt32(ringV, []int{cv.rows})
	if err != nil {
		return nil, err
	}
	defer ringArr.Free()

	inputs := make([]*mlx.Array, 0, compiledLeadIO+slotIO*len(cd.kBufs))
	inputs = append(inputs, ids.(*mlx.Array), posArr.(*mlx.Array), ringArr.(*mlx.Array))
	for slot := range cd.kBufs {
		inputs = append(inputs, cd.kBufs[slot].(*mlx.Array), cd.vBufs[slot].(*mlx.Array))
		for _, w := range cd.convs[slot] {
			inputs = append(inputs, w.(*mlx.Array))
		}
	}
	outs, err := cv.closure.Apply(inputs)
	if err != nil {
		return nil, fmt.Errorf("inkling2: compiled verify apply: %w", err)
	}
	slots := len(cd.kBufs)
	want := slotIO*slots + 4*slots + 1
	if len(outs) != want {
		freeArrays(outs)
		return nil, fmt.Errorf("inkling2: compiled verify: got %d outputs, want %d", len(outs), want)
	}
	res := &verifyResult{rows: cv.rows, stream: cd.streamM,
		kBufs: make([]tensor.Array, slots), vBufs: make([]tensor.Array, slots),
		convs: make([]convWindows, slots), convIn: make([]convWindows, slots)}
	// Output order (compiledBody): per-slot state, logits, per-slot conv
	// inputs.
	idx := 0
	for slot := 0; slot < slots; slot++ {
		res.kBufs[slot] = outs[idx]
		res.vBufs[slot] = outs[idx+1]
		var w convWindows
		for i := range w {
			w[i] = outs[idx+2+i]
		}
		res.convs[slot] = w
		idx += slotIO
	}
	res.logits = outs[idx]
	idx++
	for slot := 0; slot < slots; slot++ {
		var w convWindows
		for i := range w {
			w[i] = outs[idx+i]
		}
		res.convIn[slot] = w
		idx += 4
	}
	if err := res.logits.Eval(); err != nil {
		res.free()
		return nil, fmt.Errorf("inkling2: compiled verify eval: %w", err)
	}
	return res, nil
}

// CommitVerify keeps the first n rows of a verify result as the decode
// state: K/V and conv windows become the decode's, with each conv window
// rolled back to the last kernel-1 rows of (old window ++ inputs[0:n]).
// The result must not be freed afterwards; the decode owns its arrays.
func (m *Model) CommitVerify(res *verifyResult, n int, old *verifySnapshot) error {
	cd := m.cd
	if n < 1 || n > res.rows {
		return fmt.Errorf("inkling2: commit verify: %d rows of %d", n, res.rows)
	}
	slots := len(cd.kBufs)
	for slot := 0; slot < slots; slot++ {
		cd.kBufs[slot].Free()
		cd.vBufs[slot].Free()
		cd.kBufs[slot] = res.kBufs[slot]
		cd.vBufs[slot] = res.vBufs[slot]
		for w := range cd.convs[slot] {
			keep := len(cd.convs[slot][w].Shape()) // 3
			_ = keep
			taps := cd.convs[slot][w].Shape()[1]
			window, err := m.rollbackWindow(old.convs[slot][w], res.convIn[slot][w], n, taps)
			if err != nil {
				return err
			}
			cd.convs[slot][w].Free()
			cd.convs[slot][w] = window
			res.convs[slot][w].Free()
			res.convIn[slot][w].Free()
		}
	}
	res.kBufs, res.vBufs, res.convs, res.convIn = nil, nil, nil, nil
	res.logits.Free()
	res.logits = nil
	return nil
}

// verifySnapshot is the decode state before a verify pass, kept so a
// partial accept can rebuild each conv window.
type verifySnapshot struct {
	convs []convWindows
}

func (m *Model) snapshotConvs() *verifySnapshot {
	cd := m.cd
	sn := &verifySnapshot{convs: make([]convWindows, len(cd.convs))}
	for slot := range cd.convs {
		for w := range cd.convs[slot] {
			sn.convs[slot][w] = m.b.RetainArray(cd.convs[slot][w])
		}
	}
	return sn
}

func (sn *verifySnapshot) free() {
	for slot := range sn.convs {
		for w := range sn.convs[slot] {
			freeArr(sn.convs[slot][w])
		}
	}
}

// rollbackWindow returns the conv window after the first n of k rows:
// the last taps rows of old [1,taps,H] followed by inputs [1,k,H][:n].
func (m *Model) rollbackWindow(old, inputs tensor.Array, n, taps int) (tensor.Array, error) {
	k := inputs.Shape()[1]
	var head tensor.Array
	if n >= taps {
		s, err := m.b.Slice(inputs, []int{0, n - taps, 0}, []int{1, n, inputs.Shape()[2]}, []int{1, 1, 1}, m.s)
		if err != nil {
			return nil, err
		}
		return s, nil
	}
	need := taps - n
	head, err := m.b.Slice(old, []int{0, taps - need, 0}, []int{1, taps, old.Shape()[2]}, []int{1, 1, 1}, m.s)
	if err != nil {
		return nil, err
	}
	defer head.Free()
	tail, err := m.b.Slice(inputs, []int{0, 0, 0}, []int{1, n, inputs.Shape()[2]}, []int{1, 1, 1}, m.s)
	if err != nil {
		return nil, err
	}
	defer tail.Free()
	_ = k
	return m.b.ConcatenateAxis([]tensor.Array{head, tail}, 1, m.s)
}

// compiledVerifyBody is compiledDecodeBody with rows = k, also emitting the
// conv-input rows per slot for rollback.
func (m *Model) compiledVerifyBody(in []*mlx.Array, rows int) ([]*mlx.Array, error) {
	outs, err := m.compiledBody(in, rows, true)
	if err != nil {
		return nil, err
	}
	return outs, nil
}
