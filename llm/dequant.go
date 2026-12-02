//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"

	"github.com/sprout-foundry/sinter/tensor"
)

// dequantizeAffineGo dequantizes MLX affine-quantized weights entirely in Go.
// Used when the backend doesn't support native quantization (e.g. GGML).
//
// MLX affine format:
//   - weights: packed uint32 forming one continuous LSB-first bitstream per
//     row (packed_dim * 32 / bits values; e.g. 320 words at 5 bits = 2048)
//   - scales: float32 or bfloat16 [row, hidden/groupSize]
//   - biases: float32 or bfloat16 [row, hidden/groupSize], optional
//   - dequant[i] = unpack(weight_bits[i]) * scale[group(i)] + bias[group(i)]
//
// Note the order: MLX quantizes as q = round((w - bias) / scale) with a signed
// scale, so the bias is added AFTER scaling, not before.
//
// Widths that divide 32 (4, 8) fall on word boundaries; 2, 3, 5 and 6 do
// not, so values straddle words and the bits left over in one word belong
// to the first value of the next.
//
// wShape is [row, packedDim], scalesShape is [row, numGroups].
// scaleDtype/biasDtype is the tensor.Dtype of the scales/biases tensors
// (BF16 = 12, Float32 = 10). Use 0 to auto-detect from byte count.
// Returns float32 data of shape [row, hidden] where hidden = numGroups * groupSize.
func dequantizeAffineGo(wBytes []byte, wShape []int, scalesBytes []byte, biasesBytes []byte, bits, groupSize int, scaleDtype, biasDtype tensor.Dtype) ([]float32, []int, error) {
	if len(wShape) < 2 {
		return nil, nil, fmt.Errorf("dequantizeAffineGo: weight shape must be >= 2D, got %v", wShape)
	}
	if bits < 2 || bits > 8 {
		return nil, nil, fmt.Errorf("dequantizeAffineGo: unsupported bit width %d", bits)
	}
	if groupSize <= 0 {
		return nil, nil, fmt.Errorf("dequantizeAffineGo: group size must be positive, got %d", groupSize)
	}

	// Weights may arrive with leading batch dims (e.g. [1, 1, rows, cols]).
	// The row count is the second-to-last dim; the packed dim is the last.
	vocab := wShape[len(wShape)-2]
	packedDim := wShape[len(wShape)-1]

	// Determine element size for scales/biases based on dtype.
	// MLX stores these as BF16 (2 bytes) or F32 (4 bytes).
	scaleBytesPerElem := 4
	if scaleDtype == tensor.BFloat16 {
		scaleBytesPerElem = 2
	}
	biasBytesPerElem := 4
	if biasDtype == tensor.BFloat16 {
		biasBytesPerElem = 2
	}

	// Derive numGroups from the scales byte count.
	numGroups := len(scalesBytes) / (vocab * scaleBytesPerElem)
	if numGroups == 0 {
		return nil, nil, fmt.Errorf("dequantizeAffineGo: could not determine numGroups from scales size")
	}
	hidden := numGroups * groupSize

	if len(scalesBytes) == 0 {
		return nil, nil, fmt.Errorf("dequantizeAffineGo: scales data is empty")
	}
	// Validate scales size matches expectations
	expectedScalesSize := vocab * numGroups * scaleBytesPerElem
	if len(scalesBytes) < expectedScalesSize {
		return nil, nil, fmt.Errorf("dequantizeAffineGo: scales size mismatch: have %d bytes, need %d", len(scalesBytes), expectedScalesSize)
	}
	// Validate weight size
	expectedWSize := vocab * packedDim * 4
	if len(wBytes) < expectedWSize {
		return nil, nil, fmt.Errorf("dequantizeAffineGo: weight size mismatch: have %d bytes, need %d", len(wBytes), expectedWSize)
	}
	// Validate biases size if present
	hasBias := len(biasesBytes) > 0
	if hasBias {
		expectedBiasesSize := vocab * numGroups * biasBytesPerElem
		if len(biasesBytes) < expectedBiasesSize {
			return nil, nil, fmt.Errorf("dequantizeAffineGo: biases size mismatch: have %d bytes, need %d", len(biasesBytes), expectedBiasesSize)
		}
	}

	// readScaled reads a float32 from either BF16 (2 bytes) or F32 (4 bytes) data.
	readScaled := func(data []byte, offset int, dtype tensor.Dtype) float32 {
		if dtype == tensor.BFloat16 {
			// BF16 is the top 16 bits of a float32 — just read 2 bytes and shift left 16.
			bits := uint32(binary.LittleEndian.Uint16(data[offset : offset+2]))
			return math.Float32frombits(bits << 16)
		}
		return math.Float32frombits(binary.LittleEndian.Uint32(data[offset : offset+4]))
	}

	out := make([]float32, vocab*hidden)

	// Bit mask for extracting each value
	mask := uint32(1)<<uint(bits) - 1

	for row := 0; row < vocab; row++ {
		// Read scales for this row
		scales := make([]float32, numGroups)
		scaleOff := row * numGroups * scaleBytesPerElem
		for g := 0; g < numGroups; g++ {
			scales[g] = readScaled(scalesBytes, scaleOff+g*scaleBytesPerElem, scaleDtype)
		}

		// Read biases for this row if present
		var biases []float32
		if hasBias {
			biases = make([]float32, numGroups)
			biasOff := row * numGroups * biasBytesPerElem
			for g := 0; g < numGroups; g++ {
				biases[g] = readScaled(biasesBytes, biasOff+g*biasBytesPerElem, biasDtype)
			}
		}

		// Unpack weights for this row: a continuous bitstream, so the bits
		// left over in one word belong to the first value of the next.
		wOff := row * packedDim * 4
		valIdx := 0
		var acc uint64
		nacc := 0
		for p := 0; p < packedDim && valIdx < hidden; p++ {
			acc |= uint64(binary.LittleEndian.Uint32(wBytes[wOff+p*4:wOff+p*4+4])) << uint(nacc)
			nacc += 32
			for nacc >= bits && valIdx < hidden {
				raw := int32(acc & uint64(mask))
				acc >>= uint(bits)
				nacc -= bits

				group := valIdx / groupSize
				val := float32(raw) * scales[group]
				if hasBias {
					val += biases[group]
				}
				out[row*hidden+valIdx] = val
				valIdx++
			}
		}
	}

	return out, []int{vocab, hidden}, nil
}

// dequantizeToFull loads raw bytes from the quantized tensors, dequantizes
// in Go, and returns a tensor. On GGML backends, re-quantizes to Q4_0 for
// ARM-optimized matmul kernels. On other backends, returns F32.
func dequantizeToFull(b tensor.Backend, s tensor.Stream, w, scales, biases tensor.Array, bits, groupSize int) (tensor.Array, error) {
	return dequantizeToQ4_0(b, s, w, scales, biases, bits, groupSize)
}

// GGMLQuantizer is an optional backend capability for converting F32 weights
// to GGML native quantized formats at load time (Q8_0 by default, Q4_0
// opt-in for memory-constrained machines). Quantized matmul kernels
// dequantize on the fly (NEON/i8mm/Metal).
type GGMLQuantizer interface {
	NewArrayQ4_0(data []float32, shape []int) (tensor.Array, error)
	NewArrayQ8_0(data []float32, shape []int) (tensor.Array, error)
}

// dequantizeToQ4_0 dequantizes MLX affine weights and re-quantizes to Q4_0
// in one step. Uses 4x less memory than F32 dequantization, enabling larger
// models on RAM-constrained machines. Falls back to F32 if the backend
// doesn't support Q4_0.
func dequantizeToQ4_0(b tensor.Backend, s tensor.Stream, w, scales, biases tensor.Array, bits, groupSize int) (tensor.Array, error) {
	// Dequantize MLX affine → F32 in Go.
	f32Data, shape, err := readQuantizedWeights(w, scales, biases, bits, groupSize)
	if err != nil {
		return nil, err
	}
	// Free quantized tensors.
	w.Free()
	scales.Free()
	if biases != nil {
		biases.Free()
	}

	// GGML native requantization so ggml_mul_mat uses the optimized quantized
	// kernels with fused dequant. Q8_0 is the default: requantizing 4/5-bit
	// affine models to Q4_0 loses enough precision (compounded over dozens
	// of layers) to break generation — Q8_0 error is negligible.
	// SINTER_QUANT=q4_0 opts down for memory-constrained machines.
	if qz, ok := b.(GGMLQuantizer); ok {
		if os.Getenv("SINTER_DEBUG") == "1" {
			fmt.Fprintf(os.Stderr, "[dequant] requant %v shape=%v bits=%d\n", os.Getenv("SINTER_QUANT"), shape, bits)
		}
		if os.Getenv("SINTER_QUANT") == "q4_0" {
			arr, err := qz.NewArrayQ4_0(f32Data, shape)
			runtime.GC()
			return arr, err
		}
		if os.Getenv("SINTER_DEBUG") == "1" {
			fmt.Fprintf(os.Stderr, "[dequant] calling NewArrayQ8_0 with %d floats\n", len(f32Data))
		}
		arr, err := qz.NewArrayQ8_0(f32Data, shape)
		runtime.GC()
		return arr, err
	}

	// Fallback: store as F32 in [in, out] layout (transposed), per the
	// F32 MatMul contract (x @ wT with wT pre-transposed).
	wT, err := b.NewArrayFromFloat32(f32Data, shape)
	if err != nil {
		runtime.GC()
		return nil, err
	}
	out := len(f32Data) / shape[len(shape)-1] // shape is [out, in]
	in := shape[len(shape)-1]
	wTT, err := b.Transpose(wT, s)
	wT.Free()
	if err != nil {
		runtime.GC()
		return nil, err
	}
	_ = out
	_ = in
	runtime.GC()
	return wTT, nil
}

// readQuantizedWeights reads raw bytes from quantized tensors and dequantizes
// to F32 in Go. Shared by dequantizeToFull and dequantizeToQ4_0.
func readQuantizedWeights(w, scales, biases tensor.Array, bits, groupSize int) ([]float32, []int, error) {
	if err := w.Eval(); err != nil {
		return nil, nil, fmt.Errorf("eval weights: %w", err)
	}
	if err := scales.Eval(); err != nil {
		return nil, nil, fmt.Errorf("eval scales: %w", err)
	}
	wBytes, err := w.RawBytes()
	if err != nil {
		return nil, nil, fmt.Errorf("read weight bytes: %w", err)
	}
	scalesBytes, err := scales.RawBytes()
	if err != nil {
		return nil, nil, fmt.Errorf("read scale bytes: %w", err)
	}
	var biasesBytes []byte
	biasDtype := tensor.Float32
	if biases != nil {
		if err := biases.Eval(); err != nil {
			return nil, nil, fmt.Errorf("eval biases: %w", err)
		}
		biasesBytes, err = biases.RawBytes()
		if err != nil {
			return nil, nil, fmt.Errorf("read bias bytes: %w", err)
		}
		biasDtype = biases.Dtype()
	}
	return dequantizeAffineGo(wBytes, w.Shape(), scalesBytes, biasesBytes, bits, groupSize, scales.Dtype(), biasDtype)
}

// DequantizeForTest exposes affine dequantization for diagnostics/tests.
func DequantizeForTest(w, scales, biases tensor.Array, bits, groupSize int) ([]float32, []int, error) {
	if err := w.Eval(); err != nil {
		return nil, nil, err
	}
	if err := scales.Eval(); err != nil {
		return nil, nil, err
	}
	wBytes, err := w.RawBytes()
	if err != nil {
		return nil, nil, err
	}
	sBytes, err := scales.RawBytes()
	if err != nil {
		return nil, nil, err
	}
	var bBytes []byte
	bdt := tensor.Float32
	if biases != nil {
		if err := biases.Eval(); err != nil {
			return nil, nil, err
		}
		bBytes, err = biases.RawBytes()
		if err != nil {
			return nil, nil, err
		}
		bdt = biases.Dtype()
	}
	return dequantizeAffineGo(wBytes, w.Shape(), sBytes, bBytes, bits, groupSize, scales.Dtype(), bdt)
}

// LoadDequantized loads a non-linear weight (an embedding table, a conv
// kernel) as a plain F32 array whatever the checkpoint stores: a full-
// precision tensor is returned as is; a pre-quantized affine triplet
// (<name>.weight/.scales/.biases) is dequantized here. Linears go through
// LoadLinear instead, which keeps them packed for the backend's quantized
// matmul; these small tensors are read element-wise at run time, where a
// packed layout would need a dequant per access — so pay once, at load.
// quant is nil for a full-precision model.
func LoadDequantized(sf *SafetensorsFile, name string, b tensor.Backend, s tensor.Stream, quant *QuantConfig) (tensor.Array, error) {
	values, shape, err := DequantizedValues(sf, name, b, s, quant)
	if err != nil {
		return nil, err
	}
	if values == nil {
		return sf.Get(name, b, s)
	}
	return b.NewArrayFromFloat32(values, shape)
}

// DequantizedValues is LoadDequantized without the array: it returns the
// F32 values and their shape when the tensor is a quantized triplet, or
// (nil, nil, nil) when it is not, leaving the caller to load it normally.
// Callers that permute the values on the host skip the round trip.
func DequantizedValues(sf *SafetensorsFile, name string, b tensor.Backend, s tensor.Stream, quant *QuantConfig) ([]float32, []int, error) {
	if quant == nil || !sf.Has(strings.TrimSuffix(name, ".weight")+".scales") {
		return nil, nil, nil
	}
	base := strings.TrimSuffix(name, ".weight")
	w, err := sf.Get(name, b, s)
	if err != nil {
		return nil, nil, err
	}
	scales, err := sf.Get(base+".scales", b, s)
	if err != nil {
		w.Free()
		return nil, nil, err
	}
	var biases tensor.Array
	if sf.Has(base + ".biases") {
		if biases, err = sf.Get(base+".biases", b, s); err != nil {
			w.Free()
			scales.Free()
			return nil, nil, err
		}
	}
	bits := inferQuantBits(w.Shape(), scales.Shape(), quant.GroupSize, quant.Bits)
	values, shape, err := readQuantizedWeights(w, scales, biases, bits, quant.GroupSize)
	w.Free()
	scales.Free()
	if biases != nil {
		biases.Free()
	}
	if err != nil {
		return nil, nil, fmt.Errorf("dequantize %s: %w", name, err)
	}
	return values, shape, nil
}
