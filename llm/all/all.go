// Package all registers every model architecture shipped with sinter
// (qwen2, llama, qwen3, qwen3.5 dense + MoE, qwen4 MoE, gemma4, lfm2, lfm3, inkling2) plus the MLX
// (Metal) and GGML tensor backends.
//
// Import it blank when you just want everything to work:
//
//	import _ "github.com/sprout-foundry/sinter/llm/all"
//
// To keep binaries lean, blank-import only what you need instead:
//
//	import _ "github.com/sprout-foundry/sinter/llm/qwen2"
//	import _ "github.com/sprout-foundry/sinter/mlx" // registers the Metal backend
package all

import (
	_ "github.com/sprout-foundry/sinter/llm/gemma4"
	_ "github.com/sprout-foundry/sinter/llm/inkling2"
	_ "github.com/sprout-foundry/sinter/llm/lfm2"
	_ "github.com/sprout-foundry/sinter/llm/lfm3"
	_ "github.com/sprout-foundry/sinter/llm/qwen2" // qwen2 + llama (MiniCPM5, Llama-family)
	_ "github.com/sprout-foundry/sinter/llm/qwen3"
	_ "github.com/sprout-foundry/sinter/llm/qwen35"
	_ "github.com/sprout-foundry/sinter/llm/qwen4"
	_ "github.com/sprout-foundry/sinter/mlx"
)
