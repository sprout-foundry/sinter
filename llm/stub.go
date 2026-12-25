//go:build !(cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64))))

// Package llm is the non-MLX stub. Every function returns an error so callers
// can fall back to cloud providers on unsupported platforms.
package llm

import (
	"encoding/json"
	"errors"

	"github.com/sprout-foundry/sinter/llm/vision"
	"github.com/sprout-foundry/sinter/tensor"
)

var errUnavailable = errors.New("llm: not available on this platform (requires Apple Silicon + mlx build tag)")

type Model struct{}
type Tokenizer struct{}
type GenerateConfig struct {
	MaxTokens         int
	Temperature       float32
	TopP              float32
	TopK              int
	RepetitionPenalty float32
	PresencePenalty   float32
	ThinkingTokens    bool
	EnableThinking    bool
	ReasoningFn       func(chunk string)
	StablePrefix      string
}
type ChatMessage struct {
	Role             string
	Content          string
	ReasoningContent string
	Name             string
	ToolCalls        []ToolCall
	ToolCallID       string
}

// ImagePart is one image of a multimodal prompt, as the real build defines it.
type ImagePart struct {
	Pixels    *vision.Pixels
	AfterText string
}

// ToolCall is one assistant tool invocation, as the real build defines it.
type ToolCall struct {
	ID   string
	Name string
	Args string
}

// ToolSpec is one tool definition in the OpenAI wire format, as the real
// build defines it.
type ToolSpec struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

// FormatChatTools is unavailable on stub builds.
func (m *Model) FormatChatTools(messages []ChatMessage, tools []ToolSpec) (string, bool) {
	return "", false
}

func (m *Model) ThinkingBudgetExhausted() bool { return false }

// ThinkingLoop is a no-op on stub builds.
func (m *Model) ThinkingLoop() (string, int, bool) { return "", 0, false }

type GenerationStats struct {
	PromptTokens    int
	CachedTokens    int
	PromptMs        int64
	GeneratedTokens int
	DecodeMs        int64
}

func (m *Model) LastGenerationStats() (GenerationStats, bool) { return GenerationStats{}, false }

func NewModel(modelDir string) (*Model, error) { return nil, errUnavailable }
func NewModelWithBackend(modelDir string, backend tensor.Backend) (*Model, error) {
	return nil, errUnavailable
}
func NewModelFromFiles(modelPath, configPath, tokPath string) (*Model, error) {
	return nil, errUnavailable
}
func (m *Model) Generate(ctx interface{}, prompt string, cfg GenerateConfig, onToken func(id int)) error {
	return errUnavailable
}
func (m *Model) GenerateText(ctx interface{}, prompt string, cfg GenerateConfig) (string, error) {
	return "", errUnavailable
}
func (m *Model) Close() error { return nil }
func DefaultGenerateConfig() GenerateConfig {
	return GenerateConfig{MaxTokens: 512, Temperature: 0.6, TopP: 0.95, TopK: 20, RepetitionPenalty: 1.1}
}
func LoadTokenizer(path string) (*Tokenizer, error) { return nil, errUnavailable }

// ModelMemoryGate is a no-op on stub builds (no MLX runtime to gate).
func ModelMemoryGate(modelDir string) error { return nil }

// RemoteInferenceActive is false on stub builds (no remote path).
func RemoteInferenceActive() bool { return false }

// RemoteServerURL is "" on stub builds (no remote path).
func RemoteServerURL() string { return "" }

// RemoteServedModel is "" on stub builds (no remote path).
func RemoteServedModel() string { return "" }

// SwapServerModel is unavailable on stub builds (no remote path).
func SwapServerModel(model string) error { return errUnavailable }

// ApplyMemoryLimits is a no-op on stub builds.
func ApplyMemoryLimits() error { return nil }

// TrimCachedMemory is a no-op on stub builds.
func TrimCachedMemory() error { return nil }
