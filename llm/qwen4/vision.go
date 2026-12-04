//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"
	"strings"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

const visionPrefix = "model.vision_tower"

// visionBlock is one pre-norm transformer block of the vision tower.
type visionBlock struct {
	norm1W, norm1B tensor.Array
	norm2W, norm2B tensor.Array
	qkv, proj      *llm.Linear
	qkvB, projB    tensor.Array
	fc1, fc2       *llm.Linear
	fc1B, fc2B     tensor.Array
}

// visionTower is the ViT: patch embed, a resampled position table, axial
// RoPE blocks, then a merger that folds each 2x2 patch group into one token.
type visionTower struct {
	cfg                      *VisionConfig
	patchW                   *llm.Linear // [hidden, inCh*temporal*patch*patch]
	patchB                   tensor.Array
	posTable                 tensor.Array // [numPositionEmbeddings, hidden]
	blocks                   []visionBlock
	mergerNormW, mergerNormB tensor.Array
	mergerFC1, mergerFC2     *llm.Linear
	mergerFC1B, mergerFC2B   tensor.Array
}

func (blk *visionBlock) free() {
	freeArr(blk.norm1W)
	freeArr(blk.norm1B)
	freeArr(blk.norm2W)
	freeArr(blk.norm2B)
	freeArr(blk.qkvB)
	freeArr(blk.projB)
	freeArr(blk.fc1B)
	freeArr(blk.fc2B)
	for _, l := range []*llm.Linear{blk.qkv, blk.proj, blk.fc1, blk.fc2} {
		if l != nil {
			l.Free()
		}
	}
}

func (t *visionTower) free() {
	if t == nil {
		return
	}
	for i := range t.blocks {
		t.blocks[i].free()
	}
	t.blocks = nil
	freeArr(t.patchB)
	freeArr(t.posTable)
	freeArr(t.mergerNormW)
	freeArr(t.mergerNormB)
	freeArr(t.mergerFC1B)
	freeArr(t.mergerFC2B)
	for _, l := range []*llm.Linear{t.patchW, t.mergerFC1, t.mergerFC2} {
		if l != nil {
			l.Free()
		}
	}
	t.patchW, t.mergerFC1, t.mergerFC2 = nil, nil, nil
}

// loadVisionTower reads model.vision_tower.*. The vision weights ship
// unquantized even when the language model does not.
func loadVisionTower(ld *loader, cfg *VisionConfig) (*visionTower, error) {
	t := &visionTower{cfg: cfg}
	p := ld.prefix + "vision_tower"

	// Every vision tensor is an unquantized bf16 matrix or vector, named by
	// its full checkpoint key.
	plain := func(dst *tensor.Array, key string) error {
		var err error
		if *dst, err = ld.tensor(key); err != nil {
			t.free()
			return fmt.Errorf("vision %s: %w", strings.TrimPrefix(key, p+"."), err)
		}
		return nil
	}
	linear := func(dst **llm.Linear, key string) error {
		var err error
		if *dst, err = llm.LoadLinear(ld.sf, key+".weight", ld.b, ld.s, nil); err != nil {
			t.free()
			return fmt.Errorf("vision %s: %w", strings.TrimPrefix(key, p+"."), err)
		}
		return nil
	}
	pair := func(w **llm.Linear, bias *tensor.Array, key string) error {
		if err := linear(w, key); err != nil {
			return err
		}
		return plain(bias, key+".bias")
	}

	if err := pair(&t.patchW, &t.patchB, p+".patch_embed.proj"); err != nil {
		return nil, err
	}
	if err := plain(&t.posTable, p+".pos_embed.weight"); err != nil {
		return nil, err
	}
	if shape := t.posTable.Shape(); shape[0] != cfg.NumPositionEmbeddings || shape[1] != cfg.HiddenSize {
		t.free()
		return nil, fmt.Errorf("vision pos_embed shape %v, want [%d %d]", shape, cfg.NumPositionEmbeddings, cfg.HiddenSize)
	}

	t.blocks = make([]visionBlock, cfg.Depth)
	for i := range t.blocks {
		blk := &t.blocks[i]
		q := fmt.Sprintf("%s.blocks.%d", p, i)
		for _, m := range []struct {
			key  string
			w    **llm.Linear
			bias *tensor.Array
		}{{".attn.qkv", &blk.qkv, &blk.qkvB}, {".attn.proj", &blk.proj, &blk.projB},
			{".mlp.linear_fc1", &blk.fc1, &blk.fc1B}, {".mlp.linear_fc2", &blk.fc2, &blk.fc2B}} {
			if err := pair(m.w, m.bias, q+m.key); err != nil {
				return nil, fmt.Errorf("block %d: %w", i, err)
			}
		}
		for _, n := range []struct {
			key     string
			w, bias *tensor.Array
		}{{".norm1", &blk.norm1W, &blk.norm1B}, {".norm2", &blk.norm2W, &blk.norm2B}} {
			if err := plain(n.w, q+n.key+".weight"); err != nil {
				return nil, fmt.Errorf("block %d: %w", i, err)
			}
			if err := plain(n.bias, q+n.key+".bias"); err != nil {
				return nil, fmt.Errorf("block %d: %w", i, err)
			}
		}
	}

	if err := plain(&t.mergerNormW, p+".merger.norm.weight"); err != nil {
		return nil, err
	}
	if err := plain(&t.mergerNormB, p+".merger.norm.bias"); err != nil {
		return nil, err
	}
	if err := pair(&t.mergerFC1, &t.mergerFC1B, p+".merger.linear_fc1"); err != nil {
		return nil, err
	}
	if err := pair(&t.mergerFC2, &t.mergerFC2B, p+".merger.linear_fc2"); err != nil {
		return nil, err
	}
	return t, nil
}
