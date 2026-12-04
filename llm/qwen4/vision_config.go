//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// VisionConfig is the vision_config section of a multimodal qwen4_moe
// checkpoint: a SigLIP-style ViT whose 2x2 merge groups become one token.
type VisionConfig struct {
	Depth                 int     `json:"depth"`
	HiddenSize            int     `json:"hidden_size"`
	IntermediateSize      int     `json:"intermediate_size"`
	NumHeads              int     `json:"num_heads"`
	InChannels            int     `json:"in_channels"`
	PatchSize             int     `json:"patch_size"`
	TemporalPatchSize     int     `json:"temporal_patch_size"`
	SpatialMergeSize      int     `json:"spatial_merge_size"`
	NumPositionEmbeddings int     `json:"num_position_embeddings"`
	OutHiddenSize         int     `json:"out_hidden_size"`
	HiddenAct             string  `json:"hidden_act"`
	RopeTheta             float64 `json:"rope_theta"`
	DeepstackVisualIdx    []int   `json:"deepstack_visual_indexes"`
}

// multimodalConfig carries the vision-related keys of the wrapper config.
type multimodalConfig struct {
	LanguageModelOnly  bool          `json:"language_model_only"`
	VisionConfig       *VisionConfig `json:"vision_config"`
	ImageTokenID       int           `json:"image_token_id"`
	VideoTokenID       int           `json:"video_token_id"`
	VisionStartTokenID int           `json:"vision_start_token_id"`
	VisionEndTokenID   int           `json:"vision_end_token_id"`
}

func (c *VisionConfig) headDim() int { return c.HiddenSize / c.NumHeads }

// gridSide is the edge length of the square learned position table.
func (c *VisionConfig) gridSide() int { return int(math.Sqrt(float64(c.NumPositionEmbeddings))) }

// loadVisionConfig reads vision_config from config.json. It returns nil when
// the checkpoint is text-only, so those still load.
func loadVisionConfig(configPath string) (*VisionConfig, error) {
	data, err := os.ReadFile(configPath)
	if err != nil {
		return nil, fmt.Errorf("read config: %w", err)
	}
	var wrapper multimodalConfig
	if err := json.Unmarshal(data, &wrapper); err != nil {
		return nil, fmt.Errorf("parse vision_config: %w", err)
	}
	vc := wrapper.VisionConfig
	if vc == nil || vc.Depth == 0 || wrapper.LanguageModelOnly {
		return nil, nil
	}
	if vc.HiddenAct == "" {
		vc.HiddenAct = "gelu_pytorch_tanh"
	}
	if vc.RopeTheta == 0 {
		vc.RopeTheta = 10000
	}
	if vc.NumPositionEmbeddings == 0 || vc.OutHiddenSize == 0 {
		return nil, fmt.Errorf("vision_config: num_position_embeddings and out_hidden_size are required")
	}
	if g := vc.gridSide(); g*g != vc.NumPositionEmbeddings {
		return nil, fmt.Errorf("vision_config: num_position_embeddings %d is not a square", vc.NumPositionEmbeddings)
	}
	if len(vc.DeepstackVisualIdx) > 0 {
		return nil, fmt.Errorf("vision_config: deepstack_visual_indexes %v is not supported", vc.DeepstackVisualIdx)
	}
	return vc, nil
}
