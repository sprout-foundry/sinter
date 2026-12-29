//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"log"
	"os"
	"time"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// compiledHeadroom is how far past the current position the full-attention
// buffers reach. Each decode step attends over the whole buffer, so sizing
// it for the full generation budget (often 16K tokens) taxed every token of
// a typical short reply; a grow recompiles, which costs about as much as
// the first step.
var compiledHeadroom = 1024

// initialCapacity is the starting full-attention capacity: the prompt plus
// headroom, at most limit. It never starts below the local window, so the
// local rings keep one length when the buffers grow.
func initialCapacity(promptLen, limit, window int) int {
	c := roundUpTo(max(promptLen+compiledHeadroom, window), compiledGrowStep)
	return min(c, limit)
}

// compileDecodeClosure traces and compiles the decode step for cd's current
// shapes, replacing any previous closure. The trace runs on zero clones of
// the state, which stays untouched.
func (m *Model) compileDecodeClosure(cd *compiledDecode) error {
	inputs, err := m.compiledDecodePlaceholders(cd)
	if err != nil {
		return err
	}
	// The lead inputs are fresh arrays; the rest are cd's own state.
	defer freeArrays(inputs[:compiledLeadIO])

	if cd.closure != nil {
		cd.closure.Free()
		cd.closure = nil
	}
	if cd.plain != nil {
		cd.plain.Free()
		cd.plain = nil
	}
	plain, err := mlx.NewClosure(func(in []*mlx.Array) ([]*mlx.Array, error) {
		return m.compiledDecodeBody(in)
	})
	if err != nil {
		return fmt.Errorf("inkling2: compiled decode: new closure: %w", err)
	}
	cd.plain = plain

	// NO_SIMPLIFY keeps the eager op sequence, so the compiled path stays
	// bit-identical to eager and parity tests keep their meaning.
	mode := mlx.CompileModeNoSimplify
	if os.Getenv("INKL_FUSE") == "1" {
		mode = mlx.CompileModeEnabled
	} else if os.Getenv("INKL_FUSE") == "2" {
		mode = mlx.CompileModeNoFuse
	}
	if err := mlx.SetCompileMode(mode); err != nil {
		return fmt.Errorf("inkling2: compiled decode: set compile mode: %w", err)
	}
	compiled, err := plain.Compile(false)
	if err != nil {
		return fmt.Errorf("inkling2: compiled decode: compile: %w", err)
	}
	cd.closure = compiled

	// The first apply runs the trace, so the first real token is a replay.
	dummies := make([]*mlx.Array, 0, len(inputs))
	defer func() { freeArrays(dummies) }()
	for _, a := range inputs {
		z, err := m.b.Zeros(a.Shape(), tensor.Dtype(a.Dtype()), m.s)
		if err != nil {
			return fmt.Errorf("inkling2: compiled decode: trace dummy: %w", err)
		}
		dummies = append(dummies, z.(*mlx.Array))
	}
	outs, err := compiled.Apply(dummies)
	if err != nil {
		if ce := mlx.LastClosureError(); ce != nil {
			err = ce
		}
		return fmt.Errorf("inkling2: compiled decode: trace apply: %w", err)
	}
	freeArrays(outs)
	return nil
}

// growCompiledDecode extends the full-attention buffers so position pos
// fits, then recompiles the step for the new shape.
func (m *Model) growCompiledDecode(pos int) error {
	cd := m.cd
	if pos >= cd.limit {
		return fmt.Errorf("inkling2: compiled decode: position %d is past the generation budget (%d)", pos, cd.limit)
	}
	start := time.Now()
	m.ReleaseCompiledVerify()
	newCap := min(cd.limit, roundUpTo(pos+compiledHeadroom, compiledGrowStep))
	for slot := range cd.kBufs {
		if cd.local[slot] {
			continue
		}
		for _, buf := range []*tensor.Array{&cd.kBufs[slot], &cd.vBufs[slot]} {
			var grown tensor.Array
			var err error
			if kvQ8For(false, newCap) && !isKVQ8(*buf) {
				grown, err = m.packKVQ8(*buf, newCap, 0)
				if err == nil {
					err = grown.Eval()
				}
			} else {
				grown, err = m.padPositions(*buf, kvBufLen(*buf, newCap))
			}
			if err != nil {
				return fmt.Errorf("inkling2: compiled decode: grow slot %d: %w", slot, err)
			}
			(*buf).Free()
			*buf = grown
		}
	}
	cd.capacity = newCap
	if err := m.compileDecodeClosure(cd); err != nil {
		return fmt.Errorf("inkling2: compiled decode: recompile at %d: %w", newCap, err)
	}
	if os.Getenv("SINTER_LOCAL_DEBUG") == "1" {
		log.Printf("inkling2: compiled decode grew to %d at pos %d in %.3fs", newCap, pos, time.Since(start).Seconds())
	}
	return nil
}

// padPositions copies a [1, heads, n, dim] buffer into a zeroed one of
// length size along the position axis.
func (m *Model) padPositions(buf tensor.Array, size int) (tensor.Array, error) {
	shape := buf.Shape()
	z, err := m.b.Zeros([]int{shape[0], shape[1], size, shape[3]}, buf.Dtype(), m.s)
	if err != nil {
		return nil, err
	}
	out, err := m.b.SliceUpdate(z, buf, []int{0, 0, 0, 0}, shape, m.s)
	z.Free()
	if err != nil {
		return nil, err
	}
	if err := out.Eval(); err != nil {
		out.Free()
		return nil, err
	}
	return out, nil
}
