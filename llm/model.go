//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sprout-foundry/sinter/llm/vision"
	"github.com/sprout-foundry/sinter/tensor"
)

// Model is a local LLM running on the GPU via a tensor.Backend. It drives
// the generation loop (prefill → decode) and delegates the forward pass to
// the Architecture implementation.
type Model struct {
	// inferJobs feeds the single OS thread all inference runs on; see
	// onInferenceThread for why it must be exactly one thread.
	inferJobs chan func()
	inferOnce sync.Once

	cfg       ModelConfig
	backend   tensor.Backend
	stream    tensor.Stream
	arch      Architecture
	tokenizer *Tokenizer
	mu        sync.Mutex
	closed    bool

	// lastPromptMs is the wall time of the last Generate call's prefill
	// phase (time from prefill start to prefill completion, before the
	// decode loop begins), in milliseconds. Written on the inference thread
	// while m.mu is held (Generate locks m.mu for the whole call); read via
	// LastPromptMs, which takes m.mu. Gives callers a prefill-vs-decode split
	// without changing Generate's signature.
	lastPromptMs int64

	// compiledDecodeWarned records that PrepareCompiledDecode has already
	// failed once for this model, so the fallback warning is logged once
	// instead of on every generation (compiled decode is default-ON and
	// always unavailable on non-MLX backends).
	compiledDecodeWarned bool

	// Thinking-block state. Qwen3.5 emits <think>...</think> before the real
	// answer when thinking is enabled (the default per its chat template).
	// shouldFilterToken hides the block from callbacks unless ThinkingTokens
	// is set. State lives here (guarded by mu, which Generate holds for the
	// whole run) so multi-token generation tracks the open/close boundary.
	thinkID      int
	endThinkID   int
	inThinkBlock bool
	// thinkTokens counts tokens emitted inside the current thinking block;
	// thinkBudgetHit is set once MaxThinkingTokens is exceeded, which ends
	// generation at the next loop check (see isStopToken).
	thinkTokens    int
	thinkBudgetHit bool
	// genIDs is every token the current Generate produced; thinkStart is
	// where its thinking block began and thinkLoopCut where a looping block
	// was cut (-1 when it was not). lastThinkLoop is one copy of the span.
	genIDs        []int
	thinkStart    int
	thinkLoopCut  int
	lastThinkLoop string
	// lastThinkLoopReport is lastThinkLoop as of the end of the most recent
	// generation, copied under mu like lastThinkBudgetHit.
	lastThinkLoopReport string
	genTokens           int // tokens produced by the current Generate, for the decode debug log
	// lastThinkBudgetHit is thinkBudgetHit as of the end of the most recent
	// generation, copied under mu so ThinkingBudgetExhausted stays valid
	// after the lock is released (a concurrent Generate resets the live flag).
	lastThinkBudgetHit bool

	// posDelta is the shift between 3-D position and token count for the
	// current call. Non-zero only for prompts containing images, where the
	// image spans advance positions by a different amount than their token
	// count. Reset at the start of every Generate.
	posDelta int

	// multimodalIDs are vocab entries for modalities this text-only engine
	// can never legitimately emit — image/audio/video placeholders inherited
	// from multimodal checkpoints (<audio|>, <image_pad|>, ...). Aggressive
	// quants occasionally surface one mid-sentence (observed on the 12B q5:
	// "using a<audio|> called a hash function"); they stay in the KV stream
	// (the model chose them; rewriting history would desync the cache) but
	// are masked on CPU sampling paths and fenced from callbacks.
	multimodalIDs map[int]bool

	// Prefix-cache state: retained snapshots of prior generations' prompt-only
	// K/V, one per active conversation. sprout runs subagents concurrently
	// (pkg/agent/subagent_runners.go RunParallel) and they all share this one
	// Model, so a single slot would be evicted by whichever conversation's
	// turn ran last — every interleaved turn would fully re-prefill even
	// though nothing is wrong. Generate picks the slot whose full token
	// sequence is a prefix of the new prompt and prefills only the delta.
	prefixSlots []*prefixSlot
	prefixSeq   uint64 // monotonic counter for LRU eviction

	// prefixSlotsCapOverride, when set, fixes maxPrefixSlots' return value.
	// Test-only.
	prefixSlotsCapOverride int

	// spillDir holds spilled (disk-backed) prefix-slot files for this
	// Model's lifetime — see spillIdleSlots and prefixSlot. Created lazily
	// on first spill; removed entirely in Close.
	spillDir     string
	spillDirOnce sync.Once
	spillSeq     uint64

	// prefixStore persists the warm system-prefix slot across process
	// restarts — see prefix_store.go. nil when persistence is off (no model
	// directory, or SINTER_PREFIX_DISK=0), in which case every cache hit
	// comes from the in-memory slots exactly as before.
	prefixStore *prefixStore

	// GPU work (warmup, Generate, WarmSystemPrefix, Close's cleanup) always
	// runs on this one dedicated, permanently OS-thread-pinned goroutine —
	// see runOnGPUThread. MLX's Metal command encoders are thread_local: a
	// stream (and any array whose lazy graph references it) only evaluates
	// on the OS thread that created it. runtime.LockOSThread per call isn't
	// enough, because it only pins for that one call's duration — the next
	// call can and does land on a different OS thread under real
	// concurrency, so a KV cache slot created on one call's thread fails
	// ("no Stream(gpu, N) in current thread") when a later call restores it
	// from a different thread. Routing everything through one thread that
	// never unlocks removes the hazard entirely.
	gpuWorkerOnce sync.Once
	gpuTasks      chan func()

	// remote, when non-nil, means this Model is a thin client over a running
	// llama.cpp server rather than an in-process safetensors load. Generation
	// is streamed from the server's HTTP API; the in-process backend, arch,
	// stream and tokenizer fields above stay nil. Set in NewModel when a
	// reachable server is detected (Snapdragon X / SINTER_LLM_URL).
	remote *remoteClient
}

// runOnGPUThread submits fn to the model's dedicated GPU thread (starting
// it on first use) and blocks until fn returns.
func (m *Model) runOnGPUThread(fn func()) {
	m.gpuWorkerOnce.Do(func() {
		m.gpuTasks = make(chan func())
		go func() {
			runtime.LockOSThread()
			for task := range m.gpuTasks {
				task()
			}
		}()
	})
	done := make(chan struct{})
	m.gpuTasks <- func() {
		fn()
		close(done)
	}
	<-done
}

// prefixSlot is one retained conversation's prompt-only KV snapshot. Either
// cache is resident in GPU memory (hot — the conversation this slot belongs
// to used it most recently) or diskPath points to a spilled copy (cold) and
// cache is nil. Never both, never neither once populated.
type prefixSlot struct {
	tokens   []int
	cache    *KVCache
	diskPath string
	lastUsed uint64

	// protected marks a slot created by WarmSystemPrefix: a base shared by
	// many otherwise-unrelated conversations (main agent + subagents), not
	// any one conversation's own growing history. Generate must never
	// overwrite a protected slot in place when it matches one as a prefix —
	// doing so would replace the short, reusable system prefix with that
	// one caller's full prompt, so every other/future conversation (and
	// this same one's next turn) loses the warm cache and pays a full
	// re-prefill again. See warmSystemPrefix in local_provider.go.
	protected bool

	// imageKey identifies the images embedded in this slot's prompt. Token
	// ids alone cannot: two different images expand to the same
	// <|image_pad|> run, so a token-only match would reuse K/V computed from
	// the wrong picture. Empty means a text-only prompt. A slot only
	// matches a request whose imageKey is identical.
	imageKey string

	// posDelta is how far this prompt's 3-D positions ran past its token
	// count. Zero for text-only prompts. A cached image prompt needs it to
	// place the one token it re-prefills after a cache hit, because that
	// position depends on the images, not just the token count.
	posDelta int

	// partner links a prompt slot and the generated slot stored after its
	// decode (see storeGeneratedSlot). The next request matches at most one
	// of them, and the other is dropped then.
	partner *prefixSlot
}

// minPrefixReuse is the smallest shared token prefix worth reusing.
// The prefix cache is safe for DeltaNet architectures ONLY when the entire
// cached prefix is a true prefix of the new request (multi-turn continuation
// of the same conversation). Partial overlaps (e.g., a subagent sharing
// just the system prompt) would restore stale DeltaNet state. bestPrefixSlot
// enforces this by requiring shared == len(slot.tokens).
const minPrefixReuse = 8

// maxPrefixLen caps the retained prefix so conversations can't outgrow
// what the model can actually serve. Matched to ContextLength() (default
// 128K, or the model's native window if smaller) so the cache policy
// never introduces a cliff below the model's own limit: as long as the
// model can process the prompt, the cache can retain it. A conversation
// that outgrows its slot simply falls back to full prefill per turn —
// the same cost it would pay with no cache at all. SINTER_PREFIX_CACHE_MAX
// overrides for explicit manual control.
func (m *Model) maxPrefixLenTokens() int {
	if v := os.Getenv("SINTER_PREFIX_CACHE_MAX"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}
	return m.ContextLength()
}

// maxPrefixSlotsCap bounds how many conversations' prefixes stay
// remembered at all (hot or spilled to disk). Not RAM-scaled: only the
// slot for the conversation that's actively generating needs to be
// GPU-resident, and every other slot gets spilled to disk right after its
// turn finishes (see spillIdleSlots) before any of this ever pins memory.
// A generous, disk-cheap cap serves every machine the same way, small or
// large — see storePrefixSlot for the spill-then-cap flow.
const maxPrefixSlotsCap = 8

func (m *Model) maxPrefixSlots() int {
	if m.prefixSlotsCapOverride > 0 {
		return m.prefixSlotsCapOverride // test-only escape hatch; see field doc
	}
	return maxPrefixSlotsCap
}

// NewModel creates a Model from a HuggingFace model directory containing
// config.json, model.safetensors, and tokenizer.json. The architecture is
// auto-detected from config.json and the backend is auto-detected.
func NewModel(modelDir string) (*Model, error) {
	// On hardware where a llama.cpp server is the fast path (Snapdragon X),
	// or when SINTER_LLM_URL points at one, delegate inference to that server
	// instead of loading safetensors in-process. The returned Model is a thin
	// client: FormatChat/Generate/DecodeToken talk to the server's HTTP API.
	if rc := detectRemoteClient(); rc != nil {
		log.Printf("llm: delegating inference to llama.cpp server at %s", rc.baseURL)
		return rc.newModel(modelDir), nil
	}

	backend := tensor.DetectBackend()
	if backend == nil || !backend.Available() {
		return nil, fmt.Errorf("llm: no GPU backend available")
	}
	return NewModelWithBackend(modelDir, backend)
}

// NewModelWithBackend is NewModel with an explicit backend choice, for
// callers that need a specific backend regardless of detection order —
// notably cross-backend parity tests, which load the same model on each
// registered backend and compare outputs. The backend must be registered
// and available.
func NewModelWithBackend(modelDir string, backend tensor.Backend) (*Model, error) {
	if backend == nil || !backend.Available() {
		return nil, fmt.Errorf("llm: no GPU backend available")
	}

	// SP-134 RAM gate: refuse to load a model whose weights already threaten
	// the machine's unified memory before we spend minutes loading it.
	if err := ModelMemoryGate(modelDir); err != nil {
		return nil, err
	}

	cfgPath := modelDir + "/config.json"
	weightsPath := modelDir + "/model.safetensors"
	tokPath := modelDir + "/tokenizer.json"

	cfg, err := LoadConfig(cfgPath)
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}

	cfg.ModelDir = modelDir
	arch, err := createArchitecture(cfg, backend)
	if err != nil {
		return nil, err
	}

	// The tokenizer parses on its own goroutine while the weights load.
	type tokResult struct {
		tok *Tokenizer
		err error
	}
	tokCh := make(chan tokResult, 1)
	go func() {
		tok, err := LoadTokenizer(tokPath)
		tokCh <- tokResult{tok, err}
	}()

	// Weights are loaded using the default stream; actual inference creates
	// a fresh GPU stream on the calling thread (MLX streams are thread-local).
	// Pin to this OS thread for the whole load so lazy transpose evals (and
	// the thread-local default stream) stay consistent.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	loadStream, err := backend.DefaultStream()
	if err != nil {
		return nil, fmt.Errorf("create load stream: %w", err)
	}

	if err := arch.InitWeights(weightsPath, loadStream); err != nil {
		loadStream.Free()
		<-tokCh
		return nil, fmt.Errorf("load weights: %w", err)
	}
	tr := <-tokCh
	if tr.err != nil {
		arch.FreeWeights()
		loadStream.Free()
		return nil, fmt.Errorf("load tokenizer: %w", tr.err)
	}
	tok := tr.tok

	// Chat-style Qwen models terminate with <|im_end|>, which the tokenizer
	// detects even when config.json's eos_token_id is the raw <|endoftext|>
	// (the multimodal wrapper keeps the chat terminator out of the top-level
	// config). Use the tokenizer's EOS so the decode loop breaks on the token
	// the model actually emits.
	if cfg.EOSTokenID <= 0 || tok.EOSID() > 0 {
		cfg.EOSTokenID = tok.EOSID()
	}
	// MiniCPM5 emits </s> (id 1) as a hard stop alongside <|im_end|>;
	// without it in StopTokenIDs, greedy runs surface literal "</s>"
	// fragments in the output.
	if tok.miniCPM5Stop {
		cfg.StopTokenIDs = append(cfg.StopTokenIDs, 1)
	}
	// Inkling 2 ends every segment of a turn with <|end_message|> — the
	// thought, each tool call, the final text — and only
	// <|content_model_end_sampling|> ends the turn. Stopping at the first
	// <|end_message|> cut every tool-calling turn off at the end of the
	// thought, before the call was ever generated.
	log.Printf("llm: resolved EOSTokenID=%d (tokenizer EOSID=%d, config.json eos_token_id raw pre-fallback logged above if mismatched)", cfg.EOSTokenID, tok.EOSID())

	// See NewModelFromFiles: one explicit GC reclaims the released safetensors
	// file blob so it doesn't inflate the first generation's GC threshold.
	runtime.GC()

	m := &Model{
		cfg:         cfg,
		backend:     backend,
		stream:      nil, // created per Generate call on the inference thread
		arch:        arch,
		tokenizer:   tok,
		prefixStore: newPrefixStore(modelDir),
	}
	m.initThinking()
	m.warmupAndPreCache()

	log.Printf("llm: %s loaded on GPU", cfg)
	return m, nil
}

// NewModelFromFiles creates a Model from explicit file paths. This gives
// callers flexibility for non-standard layouts. modelPath is the safetensors
// file, configPath is config.json, tokenizerPath is tokenizer.json.
func NewModelFromFiles(modelPath, configPath, tokenizerPath string) (*Model, error) {
	backend := tensor.DetectBackend()
	if backend == nil || !backend.Available() {
		return nil, fmt.Errorf("llm: no GPU backend available")
	}

	cfg, err := LoadConfig(configPath)
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}

	arch, err := createArchitecture(cfg, backend)
	if err != nil {
		return nil, err
	}

	tok, err := LoadTokenizer(tokenizerPath)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}

	// See NewModel: chat-style Qwen models end with <|im_end|> which the
	// tokenizer detects even when config.json's eos_token_id is endoftext.
	if cfg.EOSTokenID <= 0 || tok.EOSID() > 0 {
		cfg.EOSTokenID = tok.EOSID()
	}
	if tok.miniCPM5Stop {
		cfg.StopTokenIDs = append(cfg.StopTokenIDs, 1)
	}
	// Inkling 2 ends every segment of a turn with <|end_message|> — the
	// thought, each tool call, the final text — and only
	// <|content_model_end_sampling|> ends the turn. Stopping at the first
	// <|end_message|> cut every tool-calling turn off at the end of the
	// thought, before the call was ever generated.

	// Pin to this OS thread for the whole load; see NewModel for why.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	loadStream, err := backend.DefaultStream()
	if err != nil {
		return nil, fmt.Errorf("create load stream: %w", err)
	}

	if err := arch.InitWeights(modelPath, loadStream); err != nil {
		loadStream.Free()
		return nil, fmt.Errorf("load weights: %w", err)
	}

	runtime.GC()

	m := &Model{
		cfg:       cfg,
		backend:   backend,
		arch:      arch,
		tokenizer: tok,
	}
	m.initThinking()
	m.warmupAndPreCache()

	log.Printf("llm: %s loaded on GPU", cfg)
	return m, nil
}

// initThinking resolves the Qwen3.5 thinking-block tokens (<think>, </think>)
// from the tokenizer. Models without them (plain qwen3) leave the IDs as 0,
// which makes shouldFilterToken a no-op for thinking — correct, because those
// models never emit the block.
func (m *Model) initThinking() {
	if m.tokenizer == nil {
		return
	}
	m.thinkID = m.tokenizer.IDOf("<think>")
	m.endThinkID = m.tokenizer.IDOf("</think>")
	// Inkling 2 frames reasoning as <|content_thinking|>...<|end_message|>
	// instead of think...end_think, so the same filter needs those IDs.
	if m.tokenizer.inklingVocab {
		m.thinkID = m.tokenizer.IDOf("<|content_thinking|>")
		m.endThinkID = m.tokenizer.IDOf("<|end_message|>")
	}
	m.inThinkBlock = false
	m.multimodalIDs = m.tokenizer.multimodalTokenIDs()
}

// warmupAndPreCache compiles Metal kernels with a dummy forward pass so the
// first real query doesn't pay ~1-2s of shader compilation latency. MLX
// lazy-compiles Metal kernels on first use; without warmup, the user's first
// query stalls while kernels compile.
//
// Runs on the model's dedicated GPU thread (runOnGPUThread) — every later
// Generate/WarmSystemPrefix call runs on that same thread too, so the
// stream and compiled kernels this sets up stay valid for the model's
// entire lifetime instead of being tied to whichever thread happened to
// load the model.
func (m *Model) warmupAndPreCache() {
	m.runOnGPUThread(func() {
		// Enable MLX graph compilation. MLX traces ops within each eval()
		// boundary and fuses them into fewer Metal kernels, reducing kernel
		// launch overhead and memory round-trips.
		if err := m.backend.EnableCompile(); err != nil {
			log.Printf("llm: enable_compile failed (continuing without): %v", err)
		}

		s, err := m.backend.DefaultGPUStream()
		if err != nil {
			log.Printf("llm: warmup skipped (no GPU stream): %v", err)
			return
		}
		m.stream = s
		m.arch.SetStream(s)

		// Warmup: run a short prefill + decode to compile all Metal kernels.
		// 32 tokens rather than a word: prefill-only paths (the sorted MoE
		// gather) switch on with the token count, and their kernels would
		// otherwise compile inside the first real request.
		dummyTokens := m.tokenizer.Encode(strings.Repeat("Hello world. ", 16))
		if m.cfg.BOSTokenID > 0 {
			dummyTokens = append([]int{m.cfg.BOSTokenID}, dummyTokens...)
		}
		warmupCache := NewKVCache(m.cacheSlots(), s, m.backend)
		if _, err := m.arch.ForwardPrefill(m.makeIDsArray(dummyTokens), len(dummyTokens), warmupCache); err != nil {
			log.Printf("llm: warmup prefill failed: %v", err)
			warmupCache.Free()
			return
		}
		// One decode step to compile decode-path kernels (concat, argmax, etc.)
		if greedy, ok := m.arch.(GreedyArchitecture); ok {
			_, _ = greedy.ForwardDecodeArgmax(dummyTokens[len(dummyTokens)-1], len(dummyTokens), warmupCache)
		}
		warmupCache.Free()

		log.Printf("llm: warmup complete (Metal kernels compiled)")
	})
}

// GenerateConfig controls text generation behavior.
type GenerateConfig struct {
	MaxTokens         int
	Temperature       float32
	TopP              float32
	TopK              int
	RepetitionPenalty float32
	// PresencePenalty is subtracted from the logit of every token already
	// in the recent window (the repetition-penalty window), whatever its
	// count or sign. 0 disables it. Unlike RepetitionPenalty it is a flat
	// shift, so it discourages re-emitting earlier text without scaling
	// down tokens the model is confident in.
	PresencePenalty float32
	// MaxMTPDrafts enables MTP-assisted self-speculative decoding on the
	// greedy path when the architecture has a multi-token prediction head
	// (raw Qwen3.5 HF exports). 0 disables it. The MTP head drafts up to
	// this many tokens per round and the main model verifies them in one
	// batched forward; accepted drafts emit extra tokens at ~1 decode cost.
	MaxMTPDrafts int
	// PromptLookupMaxDrafts enables prompt-lookup speculative decoding.
	// When >0, the generation loop searches for n-gram matches between the
	// recent context and the remaining prompt, proposes matching tokens as
	// candidates, and verifies them in a single batched forward pass.
	// 0 disables it, which is the better default on MLX: measured 106-114
	// tok/s against 140.9 for compiled decode on Qwen3.5-2B-4bit, and
	// 45.7-53.8 against 50.4-59.1 on qwen3.6-35b-a3b-4bit, even on
	// verbatim-echo prompts. The n-gram search finds no candidates on most
	// steps, so the verify batches and prefix snapshots cost more than the
	// accepted drafts save.
	PromptLookupMaxDrafts int
	// IgnoreEOS keeps generating past the model's end-of-sequence token
	// instead of stopping. Benchmark harnesses that need a fixed number of
	// decode steps set it so every variant does identical work — an
	// ablation that destroys the model emits EOS on the first step, and a
	// loop that honours it measures one step instead of the requested
	// count. Never set it for real generation. It also disables the
	// MaxThinkingTokens stop, which shares the stop-token check.
	IgnoreEOS bool
	// ThinkingTokens determines whether to include <think>...</think> blocks
	// in the output. When false (default), thinking tokens are filtered.
	ThinkingTokens bool
	// EnableThinking controls the chat-template generation cue for
	// thinking-capable models when FormatChat is asked for it (see
	// FormatChatThinking). Qwen3.8-family reference templates think by
	// default: the cue is an open <think>\n the model closes itself. When
	// false, the closed empty <think>\n\n</think>\n\n cue tells the model
	// to answer directly (the Qwen3.5 template's only mode). Has no effect
	// on GenerationMode/EmptyThinkBlock families, which always use the
	// closed cue, or on models without thinking tokens.
	EnableThinking bool
	// ReasoningFn, when non-nil, receives the assistant's thinking trace
	// as it is decoded (text between <think> and </think>, markers
	// excluded), enabling callers to surface reasoning_content while the
	// answer streams separately. Tokens are still subject to
	// ThinkingTokens filtering for onToken/GenerateText output — the
	// reasoning trace arrives only through this callback.
	ReasoningFn func(chunk string)
	// MaxThinkingTokens bounds the tokens a single generation may spend
	// inside its thinking block before being stopped (0 = no bound). A
	// thinking model that degenerates into a repetition loop never emits
	// its close marker, so without this it runs to MaxTokens in silence.
	MaxThinkingTokens int
	// RecoverThinking, when the thinking block is stopped (over
	// MaxThinkingTokens, or looping — see thinkingLoopPeriod), closes the
	// block where it was stopped and continues to the answer instead of
	// ending the generation with none.
	RecoverThinking bool
	// StablePrefix, when set to a prefix of the prompt that ends on a token
	// boundary, is where the prefix cache is snapshotted instead of the end
	// of the prompt. Callers pass the prompt up to any one-shot trailing
	// messages the next turn will not repeat; the tail is prefilled after
	// the snapshot, so the next turn still extends the cached prefix.
	StablePrefix string
}

// DefaultGenerateConfig returns sensible defaults for concise generation.
func DefaultGenerateConfig() GenerateConfig {
	return GenerateConfig{
		MaxTokens:         512,
		Temperature:       0.6,
		TopP:              0.95,
		TopK:              20,
		RepetitionPenalty: 1.1,
		MaxMTPDrafts:      0, // disabled by default; caller opts in
	}
}

// Generate runs the autoregressive generation loop. It calls onToken for each
// isStopToken reports whether the token should terminate generation.
// Checks EOS and any architecture-specific StopTokenIDs (e.g. Gemma4's <turn|>).
// The tokenID > 0 guard keeps the zero-value ModelConfig (EOSTokenID unset,
// i.e. 0) from treating real id-0 tokens (<pad> in gemma4) as stop tokens.
func (m *Model) isStopToken(tokenID int) bool {
	if m.thinkBudgetHit {
		return true
	}
	if tokenID > 0 && tokenID == m.cfg.EOSTokenID {
		return true
	}
	for _, t := range m.cfg.StopTokenIDs {
		if tokenID == t {
			return true
		}
	}
	return false
}

// Generate drives the autoregressive generation loop, calling onToken for each
// generated token ID (after filtering thinking tokens if applicable).
// Returns when EOS is produced, maxTokens is reached, or context is cancelled.
// Generate runs one generation. The work is dispatched to a single
// long-lived OS thread (see inferenceThread) rather than running on whichever
// goroutine called in.
//
// This matters more than it looks. ggml's CPU backend parallelises with
// OpenMP, and GOMP builds its worker team per calling thread and never tears
// it down. Locking a fresh OS thread per request therefore leaks a whole
// worker team per request, and those abandoned teams keep spinning: with the
// default active wait policy they starve the live team of cores. Measured on
// a 12-core Snapdragon X Elite, throughput collapsed ~10x on the third
// request (28 -> 2.7 tok/s on Qwen3-0.6B) and never recovered. Pinning all
// inference to one thread keeps exactly one team alive.
func (m *Model) Generate(ctx context.Context, prompt string, genCfg GenerateConfig, onToken func(tokenID int)) error {
	if m.remote != nil {
		return m.remote.remoteGenerate(ctx, prompt, genCfg, onToken)
	}
	return m.onInferenceThread(func() error {
		return m.generate(ctx, prompt, genCfg, onToken)
	})
}

// ImagePart is one image in a multimodal prompt: its decoded pixels (already
// resized and normalized by the vision package) and the text offset where
// its placeholder run sits in the prompt.
type ImagePart struct {
	// Pixels is the preprocessed image, laid out as the vision tower's
	// input: NumPatches rows of patchSize*patchSize*3 values.
	Pixels *vision.Pixels
	// AfterText is the prompt text that precedes this image's placeholder
	// run. The model locates the run by tokenizing the text before it.
	AfterText string
}

// GenerateMultimodal runs generation for a prompt containing images.
//
// The prompt must contain one <|vision_start|><|image_pad|><|vision_end|>
// marker per image, in the same order as parts. Each marker's single
// <|image_pad|> token is expanded here to the number of tokens the vision
// tower produces for that image, which is only known after preprocessing —
// that is why the expansion cannot happen in the chat template.
//
// Prefix caching is skipped for multimodal prompts: the cache keys on token
// ids, and two different images produce identical ids.
func (m *Model) GenerateMultimodal(ctx context.Context, prompt string, parts []ImagePart, genCfg GenerateConfig, onToken func(tokenID int)) error {
	if len(parts) == 0 {
		return m.Generate(ctx, prompt, genCfg, onToken)
	}
	return m.onInferenceThread(func() error {
		return m.generateMultimodal(ctx, prompt, parts, genCfg, onToken)
	})
}

// generateMultimodal is GenerateMultimodal's locked entry point.
func (m *Model) generateMultimodal(ctx context.Context, prompt string, parts []ImagePart, genCfg GenerateConfig, onToken func(tokenID int)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return fmt.Errorf("llm: model is closed")
	}
	var genErr error
	m.runOnGPUThread(func() {
		genErr = m.generateClosingThinking(ctx, prompt, parts, genCfg, onToken)
	})
	m.lastThinkBudgetHit = m.thinkBudgetHit
	m.lastThinkLoopReport = m.lastThinkLoop
	return genErr
}

// onInferenceThread runs fn on the model's dedicated inference thread.
func (m *Model) onInferenceThread(fn func() error) error {
	m.inferOnce.Do(func() {
		m.inferJobs = make(chan func())
		go func() {
			// Held for the lifetime of the process: the OS thread identity is
			// what GOMP keys its worker team on.
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			for job := range m.inferJobs {
				job()
			}
		}()
	})
	done := make(chan error, 1)
	m.inferJobs <- func() { done <- fn() }
	return <-done
}

func (m *Model) generate(ctx context.Context, prompt string, genCfg GenerateConfig, onToken func(tokenID int)) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if m.closed {
		return fmt.Errorf("llm: model is closed")
	}

	var genErr error
	m.runOnGPUThread(func() {
		genErr = m.generateClosingThinking(ctx, prompt, nil, genCfg, onToken)
	})
	m.lastThinkBudgetHit = m.thinkBudgetHit
	m.lastThinkLoopReport = m.lastThinkLoop
	return genErr
}

// generateLocked runs the generation loop's GPU work on the model's
// dedicated GPU thread (see runOnGPUThread). Only called from Generate,
// which holds m.mu for the whole call.
//
// parts is nil for a text-only prompt. When non-nil, the prompt's image
// markers are expanded and the image spans take 3-D rotary positions.
func (m *Model) generateLocked(ctx context.Context, prompt string, genCfg GenerateConfig, onToken func(tokenID int)) error {
	return m.generateLockedParts(ctx, prompt, nil, genCfg, onToken)
}

// scalarTokenReader is implemented by backends that can read a size-1 int64
// array without queuing a reshape op. On a pending array that reshape lands in
// a fresh command buffer, so the read then waits behind every buffer committed
// since — including the next decode step's.
type scalarTokenReader interface {
	Int64Scalar() (int64, error)
}

// readToken reads a single-token array, preferring the reshape-free path.
func readToken(a tensor.Array) ([]int64, error) {
	if r, ok := a.(scalarTokenReader); ok {
		v, err := r.Int64Scalar()
		return []int64{v}, err
	}
	return a.Int64Data()
}

func (m *Model) generateLockedParts(ctx context.Context, prompt string, parts []ImagePart, genCfg GenerateConfig, onToken func(tokenID int)) error {
	m.inThinkBlock = false
	m.thinkTokens = 0
	m.thinkBudgetHit = false
	m.genTokens = 0
	m.genIDs = m.genIDs[:0]
	m.thinkStart = 0
	m.thinkLoopCut = -1

	tokenIDs := m.tokenizer.Encode(prompt)
	if len(tokenIDs) == 0 {
		return fmt.Errorf("llm: empty prompt after tokenization")
	}

	// Image prompts expand each <|image_pad|> to the token count the vision
	// tower produces, which depends on the image's grid — so the expansion
	// happens here, not in the chat template.
	var spans []ImageInput
	var pixels []*vision.Pixels
	if len(parts) > 0 {
		var err error
		tokenIDs, spans, err = m.expandImageMarkers(tokenIDs, parts)
		if err != nil {
			return err
		}
		pixels = make([]*vision.Pixels, len(parts))
		for i, p := range parts {
			pixels[i] = p.Pixels
		}
	}
	m.posDelta = 0

	// Templates that already open with the BOS token (LFM2, LFM3) must not
	// get a second one from the engine: a doubled BOS shifts the logits
	// several times more than the quantization noise floor.
	if m.cfg.BOSTokenID > 0 && tokenIDs[0] != m.cfg.BOSTokenID {
		tokenIDs = append([]int{m.cfg.BOSTokenID}, tokenIDs...)
		for i := range spans {
			spans[i].Start++
		}
	}

	// The Qwen3.5 chat template may open a <think> block in the prompt.
	// Whether the model is mid-thinking is determined by the prompt tokens:
	// a <think> whose closing </think> never appears means the model will
	// continue the block (filter it). An empty <think>\n\n</think>\n\n pair
	// (thinking disabled) leaves the model answering directly — no filter.
	m.inThinkBlock = promptEndsInsideThink(tokenIDs, m.thinkID, m.endThinkID)

	s, err := m.backend.DefaultGPUStream()
	if err != nil {
		return fmt.Errorf("get GPU stream: %w", err)
	}
	m.stream = s
	m.arch.SetStream(s)

	// KV cache: prefill stores K/V, decode appends via per-token concat.
	cache := NewKVCache(m.cacheSlots(), s, m.backend)
	defer cache.Free()

	// Prefix caching: if this prompt shares a prefix with a retained slot,
	// restore that slot's K/V and prefill only the delta. This skips
	// recomputing shared history (multi-turn conversations), and picking
	// among multiple slots is what lets concurrent conversations (main
	// agent + parallel subagents) each keep their own cache hit instead of
	// evicting one another.
	//
	// Skip matching entirely once the prompt itself exceeds maxPrefixLen:
	// a long-running conversation's own slot gets dropped below (too big to
	// keep pinning memory for), and without this guard bestPrefixSlot would
	// then fall back to whatever short, unrelated slot happens to still
	// qualify (e.g. a warmed system-prefix slot) — turning every subsequent
	// turn into an ever-growing "restore a tiny base, delta-prefill
	// thousands of tokens" call instead of a plain full prefill. That code
	// path is unproven at scale and not worth the risk; once a conversation
	// is too big to cache, always fall through to full prefill.
	// imageKey identifies the images in this prompt. Empty for text-only
	// prompts, which keeps their cache behavior exactly as before. A slot
	// built from different images has identical token ids but different
	// K/V, so the key is part of the match.
	imageKey := imageKeyFor(parts)

	// Trailing generation-prompt tokens that the next turn will render
	// differently are held back: the cache is built and snapshotted up to
	// just before them, then they are prefilled on their own. Everything
	// from here to the snapshot works on the stable prefix.
	fullIDs := tokenIDs
	hold := 0
	if len(parts) == 0 {
		hold = m.tokenizer.snapshotHoldback(tokenIDs)
		if n := m.stablePrefixTokens(genCfg.StablePrefix, prompt, tokenIDs); n > 0 {
			hold = max(hold, len(tokenIDs)-n)
		}
	}
	tokenIDs = tokenIDs[:len(tokenIDs)-hold]

	shared, slotIdx := 0, -1
	if len(tokenIDs) <= m.maxPrefixLenTokens() {
		shared, slotIdx = m.bestPrefixSlot(tokenIDs, imageKey)
		if slotIdx < 0 || m.prefixSlots[slotIdx].protected {
			// Nothing in memory beyond the shared warm base matches. A
			// previous process may have left the warm prefix, or this very
			// conversation, on disk; adopting it turns a full or history
			// prefill into a delta prefill.
			if idx := m.adoptPersistedSlot(tokenIDs, imageKey, shared); idx >= 0 {
				slotIdx = idx
				shared = len(m.prefixSlots[idx].tokens)
			}
		}
	}
	slotIdx = m.settlePartner(slotIdx)
	if os.Getenv("SINTER_LOCAL_DEBUG") == "1" {
		log.Printf("llm: prefix cache: shared=%d slots=%d matchedSlot=%d newPromptLen=%d images=%d",
			shared, len(m.prefixSlots), slotIdx, len(tokenIDs), len(parts))
	}
	var logits []float32
	// Only reuse a slot when its ENTIRE token sequence is a true prefix of
	// the new request (enforced by bestPrefixSlot). This ensures multi-turn
	// conversations (same system prompt + growing history) get the cache
	// hit, while unrelated conversations (partial overlap) get a fresh
	// prefill. The DeltaNet recurrent state is sequence-dependent, so a
	// partial overlap would corrupt the linear-attention layers.
	//
	// Image prompts never take the delta path: a delta prefill has no
	// per-token position tables, and the positions a prompt containing
	// images needs cannot be derived from a start offset alone. They take
	// the exact-hit path below instead, which needs no positions at all.
	prefillStart := time.Now()
	skippedPrefill := false
	usedDelta := shared >= minPrefixReuse && slotIdx >= 0 && shared < len(tokenIDs) && len(parts) == 0
	if usedDelta {
		slotCache, err := m.ensureSlotResident(slotIdx)
		if err != nil {
			return fmt.Errorf("load spilled prefix slot: %w", err)
		}
		if err := cache.RestorePrefix(slotCache); err != nil {
			return fmt.Errorf("restore prefix: %w", err)
		}
		delta := tokenIDs[shared:]
		logits, err = m.prefillText(delta, shared, cache)
		if err != nil {
			return fmt.Errorf("delta prefill: %w", err)
		}
	} else if hold > 0 && slotIdx >= 0 && shared == len(tokenIDs) {
		// The stable prefix is exactly the slot: restore it as is. The
		// held-back tokens produce the logits below, so nothing here needs
		// the last position's hidden state, and the slot needs no new
		// snapshot.
		m.prefixSlots[slotIdx].lastUsed = m.prefixSeq
		slotCache, err := m.ensureSlotResident(slotIdx)
		if err != nil {
			return fmt.Errorf("load spilled prefix slot: %w", err)
		}
		if err := cache.RestorePrefix(slotCache); err != nil {
			return fmt.Errorf("restore prefix: %w", err)
		}
		skippedPrefill = true
	} else if slotIdx >= 0 && shared == len(tokenIDs) {
		// Exact prompt hit: the slot's tokens are the whole request. This is
		// the text prompt that matches a slot exactly, and the image prompt
		// whose images were seen before.
		//
		// A DeltaNet layer's recurrent state cannot be rewound to re-derive
		// the last position's logits, so this used to re-run the whole
		// prefill. The slot carries that position's hidden state instead,
		// which is all the logits need: restore the cache, then run the
		// final norm and vocabulary head.
		//
		// A slot without a hidden state (written by an older build, or by an
		// architecture that does not record one) falls through to a full
		// prefill.
		m.prefixSlots[slotIdx].lastUsed = m.prefixSeq
		ch, canSkip := m.arch.(CachedHiddenArchitecture)
		var slotCache *KVCache
		if canSkip {
			slotCache, err = m.ensureSlotResident(slotIdx)
			if err != nil {
				return fmt.Errorf("load spilled prefix slot: %w", err)
			}
		}
		if canSkip && slotCache.LastHidden() != nil {
			if err := cache.RestorePrefix(slotCache); err != nil {
				return fmt.Errorf("restore prefix: %w", err)
			}
			// The position delta has to be restored too: after an image
			// prompt the generated tokens are placed by 3-D position, not
			// token index. Zero for text prompts.
			m.posDelta = m.prefixSlots[slotIdx].posDelta
			if mm, ok := m.arch.(MultimodalArchitecture); ok {
				mm.SetPositionDelta(m.posDelta)
			}
			logits, err = ch.LogitsFromHidden(cache.LastHidden())
			if err != nil {
				return fmt.Errorf("logits from cached hidden: %w", err)
			}
			skippedPrefill = true
		} else if len(parts) > 0 {
			mm, ok := m.arch.(MultimodalArchitecture)
			if !ok {
				return fmt.Errorf("llm: model %q does not support image input", m.cfg.Arch)
			}
			var delta int
			logits, delta, err = mm.ForwardPrefillImages(m.makeIDsArray(tokenIDs), len(tokenIDs), spans, pixels, cache)
			if err != nil {
				return fmt.Errorf("image prefill: %w", err)
			}
			m.posDelta = delta
			mm.SetPositionDelta(delta)
		} else {
			logits, err = m.prefillText(tokenIDs, 0, cache)
			if err != nil {
				return fmt.Errorf("prefill: %w", err)
			}
		}
	} else if len(spans) > 0 {
		// Multimodal: no prefix-cache matching (the cache keys on token ids,
		// which cannot distinguish two different images), and the whole
		// prompt runs as one chunk so the per-token position tables stay
		// aligned.
		mm, ok := m.arch.(MultimodalArchitecture)
		if !ok {
			return fmt.Errorf("llm: model %q does not support image input", m.cfg.Arch)
		}
		var delta int
		logits, delta, err = mm.ForwardPrefillImages(m.makeIDsArray(tokenIDs), len(tokenIDs), spans, pixels, cache)
		if err != nil {
			return fmt.Errorf("image prefill: %w", err)
		}
		m.posDelta = delta
		mm.SetPositionDelta(delta)
	} else {
		logits, err = m.prefillText(tokenIDs, 0, cache)
		if err != nil {
			return fmt.Errorf("prefill: %w", err)
		}
	}
	if os.Getenv("SINTER_LOCAL_DEBUG") == "1" {
		processed := len(tokenIDs)
		path := "full"
		if usedDelta {
			processed = len(tokenIDs) - shared
			path = "delta"
		} else if skippedPrefill {
			processed = 1
			path = "cache-hit"
		}
		log.Printf("llm: prefill: path=%s tokens_processed=%d elapsed=%.2fs", path, processed, time.Since(prefillStart).Seconds())
	}

	// Capture the prefill wall time (prefill start → prefill completion,
	// before the decode loop). Exposed via LastPromptMs so callers get a
	// prefill-vs-decode split; written here while m.mu is held (Generate
	// locks it for the whole call) and read under the same mutex.
	m.lastPromptMs = time.Since(prefillStart).Milliseconds()
	if os.Getenv("SINTER_LOCAL_DEBUG") == "1" {
		decodeStart := time.Now()
		defer func() {
			secs := time.Since(decodeStart).Seconds()
			log.Printf("llm: decode: tokens=%d elapsed=%.2fs tok/s=%.1f ctx=%d", m.genTokens, secs, float64(m.genTokens)/max(secs, 1e-9), len(fullIDs))
		}()
	}

	logGenMem("before-prefix-slot-bookkeeping")
	// Snapshot the prompt-only K/V for the next request BEFORE decoding
	// (decode appends generated tokens to the working cache; the snapshot
	// keeps just the prompt prefix alive). Drop caching for very long
	// prompts so a huge history doesn't pin memory forever.
	//
	// Image prompts store a slot too. The cache key has to carry the image
	// hash for the match to be safe, and the slot now carries the last
	// position's hidden state, so a repeated prompt skips the prefill
	// entirely instead of re-running it for no gain.
	var promptSlot *prefixSlot
	if hold > 0 && skippedPrefill {
		// The restored slot already is this prefix; keep it as is.
		promptSlot = m.prefixSlots[slotIdx]
	} else if len(tokenIDs) <= m.maxPrefixLenTokens() {
		snap, snapErr := cache.SnapshotForSlot()
		if snapErr != nil {
			return fmt.Errorf("snapshot prefix: %w", snapErr)
		}
		logGenMem("after-SnapshotPrefix")
		newIdx := m.storePrefixSlot(m.storeIndexFor(slotIdx), append([]int(nil), tokenIDs...), imageKey, m.posDelta, snap)
		promptSlot = m.prefixSlots[newIdx]
		logGenMem("after-storePrefixSlot")
		// Only the conversation that just generated needs to stay
		// GPU-resident; every other remembered conversation gets spilled to
		// disk right now, before this call returns, so peak memory never
		// includes more than one slot's worth of KV cache at rest.
		m.spillIdleSlots(newIdx)
		logGenMem("after-spillIdleSlots")
	} else if slotIdx >= 0 {
		// This conversation grew past the cacheable size — drop its slot
		// rather than let it keep pinning memory (or disk) for no future
		// benefit.
		m.releaseSlotStorage(m.prefixSlots[slotIdx])
		m.prefixSlots = append(m.prefixSlots[:slotIdx], m.prefixSlots[slotIdx+1:]...)
	}

	if hold > 0 {
		logits, err = m.prefillText(fullIDs[len(tokenIDs):], len(tokenIDs), cache)
		if err != nil {
			return fmt.Errorf("held-back prefill: %w", err)
		}
		tokenIDs = fullIDs
	}

	// posBase is the absolute position of the first generated token. It
	// normally equals the prompt length, but a prompt containing images
	// advances 3-D positions by more (or fewer) than its token count, so
	// decode must continue from where the image positions left off.
	posBase := len(tokenIDs)
	if m.posDelta != 0 {
		posBase += m.posDelta
	}

	// Fast greedy path: no penalties means we can sample on the GPU
	// (argmax) and avoid transferring the full [vocab] logits vector each step.
	greedyArch, greedyOK := m.arch.(GreedyArchitecture)
	useGPUArgmax := greedyOK && genCfg.Temperature <= 0 && genCfg.RepetitionPenalty == 0 && genCfg.PresencePenalty == 0
	// Image prompts step aside from the speculative and compiled paths.
	// Each derives absolute positions from the token count — compiled sizes
	// its buffers from promptLen, prompt-lookup's verify batch reuses one
	// scalar offset, and MTP's draft batch assumes contiguous positions —
	// which a prompt whose 3-D positions diverge from its token count
	// violates. Image prompts are short and one-shot, so the throughput those
	// paths buy is not worth the extra position plumbing.
	imagePrompt := m.posDelta != 0
	mtpArch, mtpOK := m.arch.(MTPArchitecture)
	useMTP := !imagePrompt && useGPUArgmax && mtpOK && mtpArch.MTPAvailable() && genCfg.MaxMTPDrafts > 0 && genCfg.MaxTokens > 1
	// Pipelined single-token decode (see PipelinedGreedyArchitecture) takes
	// priority over prompt-lookup: both are decode-loop-level throughput
	// strategies, and combining them would mean materializing tokens
	// synchronously to search for n-gram candidates, defeating pipelining's
	// whole point of NOT reading back every step.
	pipelinedArch, pipelinedOK := m.arch.(PipelinedGreedyArchitecture)
	// Pipelined decode runs where compiled decode doesn't: above
	// compiledCtxLimit, or when compiled decode is unavailable (see below).
	// At ~10K context on qwen3.6-35b-a3b-4bit it decodes at 72 tok/s against
	// eager's 57; under the limit it matches compiled (85.5 vs 84.5 at 931
	// tokens). SINTER_PIPELINE_DECODE=1 forces it everywhere, =0 turns it
	// off. Off by default on GGML, where it measured a wash.
	// TestPipelinedDecodeParityLiveModel and its GGML twin pin byte parity
	// with eager decode.
	usePipelined := false
	pipelineEnv := os.Getenv("SINTER_PIPELINE_DECODE")
	canPipeline := !imagePrompt && useGPUArgmax && !useMTP && pipelinedOK && genCfg.MaxTokens > 1
	if pipelineEnv == "1" {
		usePipelined = canPipeline
	}
	// Compiled decode (CompiledGreedyArchitecture): the whole step runs as
	// one MLX-compiled graph closure, replaying a cached execution plan
	// instead of re-walking the per-token graph. Default ON; declined above
	// compiledCtxLimit and on backends without MLX.
	// Measured on qwen3.6-35b-a3b-4bit against plain eager decode:
	// 58.8/59.1 vs 54.4/54.6 tok/s at short context and 50.5/48.8 vs
	// 43.3/45.7 at 2541 tokens — roughly +8-10%. The win comes from replay,
	// not from fusion: compile's kernel fusion
	// (SINTER_COMPILED_DECODE_MODE=fuse) measured 54.8/50.3 and 45.2/45.6,
	// no better than eager. The closure boundary is not free either — every
	// step stages all 30 DeltaNet recurrent states (2MB fp32 each) plus the
	// full-attention K/V buffers in and out — so the staging cost scales
	// with context and is what compiledCtxLimit exists to bound.
	compiledArch, compiledOK := m.arch.(CompiledGreedyArchitecture)
	compiledCtxLimit := 4096
	if lim, ok := m.arch.(CompiledDecodeContextLimiter); ok {
		if n := lim.CompiledDecodeMaxPromptTokens(); n > 0 {
			compiledCtxLimit = n
		}
	}
	if v := os.Getenv("SINTER_COMPILED_DECODE_CTX_LIMIT"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			compiledCtxLimit = n
		}
	}
	// Prompt-lookup speculative decoding (genCfg.PromptLookupMaxDrafts > 0)
	// is likewise opt-in per call. It emits up to k+1 tokens per forward
	// pass, but measured slower than compiled decode on a copy-heavy prompt
	// where it should win: 51.6-53.8 vs 57.8-60.7 tok/s on
	// qwen3.6-35b-a3b-4bit (k=4 and k=6, rewrite and verbatim echo) and
	// 106-114 vs 140.9 on Qwen3.5-2B-4bit. Instrumented: 362 of 414 decode
	// steps found no n-gram candidate at all, so the search, prefix
	// snapshots and verify batches cost more than the accepted drafts save.
	usePromptLookup := !imagePrompt && useGPUArgmax && !useMTP && !usePipelined && genCfg.PromptLookupMaxDrafts > 0 && genCfg.MaxTokens > 1
	useCompiled := !imagePrompt && useGPUArgmax && !useMTP && !usePipelined && !usePromptLookup && compiledOK && genCfg.MaxTokens > 1 &&
		len(tokenIDs) <= compiledCtxLimit && os.Getenv("SINTER_COMPILED_DECODE") != "0"
	if useCompiled {
		if err := compiledArch.PrepareCompiledDecode(len(tokenIDs), genCfg.MaxTokens, cache); err != nil {
			if !m.compiledDecodeWarned {
				m.compiledDecodeWarned = true
				log.Printf("llm: compiled decode unavailable (%v), falling back to eager", err)
			}
			useCompiled = false
		}
	}
	if !useCompiled && !usePromptLookup && pipelineEnv != "0" && m.backend.Name() == "metal" {
		usePipelined = canPipeline
	}
	defer func() {
		if compiledOK {
			compiledArch.ReleaseCompiledDecode()
		}
	}()

	nextToken := 0
	if useGPUArgmax {
		nextToken = argmax(logits)
	} else {
		if genCfg.RepetitionPenalty != 0 {
			applyRepetitionPenalty(logits, tokenIDs, genCfg.RepetitionPenalty)
		}
		if genCfg.PresencePenalty != 0 {
			applyPresencePenalty(logits, repetitionPenaltyWindow(tokenIDs, nil), genCfg.PresencePenalty)
		}
		nextToken = sample(logits, genCfg)
	}
	logGenMem("after-argmax-before-decode-branch")
	if !m.shouldFilterToken(nextToken, genCfg) {
		if onToken != nil {
			onToken(nextToken)
		}
	}

	// Decode loop using KV cache — each step processes only 1 new token
	generated := []int{nextToken}
	if useMTP {
		// MTP-assisted self-speculative decoding: draft k tokens with the
		// 1-layer MTP head, verify all in one batched main-model forward.
		mtpDrafts := genCfg.MaxMTPDrafts
		pos := posBase // position of nextToken (first generated token)
	mtpOuter:
		for i := 1; i < genCfg.MaxTokens; {
			if err := ctx.Err(); err != nil {
				return err
			}
			if !genCfg.IgnoreEOS && m.isStopToken(nextToken) {
				break
			}

			if i == 1 {
				logGenMem("before-first-ForwardDecodeMTP")
			}
			out, err := mtpArch.ForwardDecodeMTP(nextToken, pos, cache, mtpDrafts)
			if i == 1 {
				logGenMem("after-first-ForwardDecodeMTP")
			}
			if err != nil {
				return fmt.Errorf("mtp decode: %w", err)
			}
			pos += len(out)
			// A single MTP round drafts+verifies a whole batch (out) at
			// once; the stop token can land mid-batch, not just at the end.
			// nextToken must track the LAST TOKEN ACTUALLY EMITTED — using
			// out[len(out)-1] unconditionally (the old behavior) could pick
			// a token from PAST the stop token, and breaking only the inner
			// loop left the outer loop's own isStopToken check unable to see
			// it, so generation silently continued past EOS into a
			// hallucinated next turn. break mtpOuter on stop (not break)
			// exits decode immediately, matching every other decode path.
			for _, t := range out {
				if i >= genCfg.MaxTokens {
					break mtpOuter
				}
				generated = append(generated, t)
				if !m.shouldFilterToken(t, genCfg) {
					if onToken != nil {
						onToken(t)
					}
				}
				i++
				nextToken = t
				if m.isStopToken(t) {
					break mtpOuter
				}
			}
		}
		return nil
	}

	if useCompiled {
		// Same lazy-array pipelining discipline as the usePipelined branch
		// (dispatch next step before blocking on the current readback), but
		// each step is one compiled-closure replay instead of a from-scratch
		// graph build. nextToken (T0) was already emitted by the shared
		// pre-branch code; the loop starts by dispatching T1.
		seedArr, err := m.backend.NewArrayFromInt64([]int64{int64(nextToken)}, []int{1, 1})
		if err != nil {
			return fmt.Errorf("compiled decode: seed token array: %w", err)
		}
		if err := seedArr.AsyncEval(); err != nil {
			seedArr.Free()
			return fmt.Errorf("compiled decode: seed async eval: %w", err)
		}
		pos := posBase
		stepStart := time.Now()
		pending, err := compiledArch.ForwardDecodeCompiled(seedArr, pos)
		seedArr.Free()
		if err != nil {
			return fmt.Errorf("compiled decode: dispatch first step: %w", err)
		}
		pos++
		if os.Getenv("SINTER_LOCAL_DEBUG") == "1" {
			log.Printf("llm: compiled decode: prepare+first step: %.3fs", time.Since(stepStart).Seconds())
		}

		for i := 1; i < genCfg.MaxTokens; i++ {
			if err := ctx.Err(); err != nil {
				pending.Free()
				return err
			}
			if !genCfg.IgnoreEOS && m.isStopToken(nextToken) {
				pending.Free()
				break
			}

			var next tensor.Array
			if i+1 < genCfg.MaxTokens {
				next, err = compiledArch.ForwardDecodeCompiled(pending, pos)
				if err != nil {
					pending.Free()
					return fmt.Errorf("compiled decode step %d: %w", i, err)
				}
				pos++
			}

			data, err := readToken(pending)
			pending.Free()
			if err != nil {
				if next != nil {
					next.Free()
				}
				return fmt.Errorf("compiled decode step %d: read token: %w", i, err)
			}
			if len(data) == 0 {
				if next != nil {
					next.Free()
				}
				return fmt.Errorf("compiled decode step %d: empty token readback", i)
			}
			nextToken = int(data[0])
			generated = append(generated, nextToken)
			if !m.shouldFilterToken(nextToken, genCfg) {
				if onToken != nil {
					onToken(nextToken)
				}
			}
			pending = next
		}
		return nil
	}

	if usePipelined {
		// nextToken (T0) was already read back and emitted by the shared
		// pre-branch code above — this loop must never re-emit it. `pending`
		// therefore always holds the NEXT not-yet-emitted token (T1 going
		// in), dispatched one step ahead of whatever this loop last emitted,
		// mirroring mlx-lm's generate_step: it calls _step(y) and
		// async_evals the result BEFORE yielding y, so the newly dispatched
		// step's GPU work overlaps with the read-back of the previous one.
		// The original version seeded `pending` with T0 itself, so its first
		// iteration dispatched T1 but then read back and re-emitted T0 —
		// producing a duplicated first token every call (caught by
		// TestPipelinedDecodeParityLiveModel).
		seedArr, err := m.backend.NewArrayFromInt64([]int64{int64(nextToken)}, []int{1, 1})
		if err != nil {
			return fmt.Errorf("pipelined decode: seed token array: %w", err)
		}
		if err := seedArr.AsyncEval(); err != nil {
			seedArr.Free()
			return fmt.Errorf("pipelined decode: seed async eval: %w", err)
		}
		pos := posBase
		pending, err := pipelinedArch.ForwardDecodeArgmaxArray(seedArr, pos, cache)
		seedArr.Free()
		if err != nil {
			return fmt.Errorf("pipelined decode: dispatch first step: %w", err)
		}
		pos++

		iterStart := time.Now()
		for i := 1; i < genCfg.MaxTokens; i++ {
			if err := ctx.Err(); err != nil {
				pending.Free()
				return err
			}
			if !genCfg.IgnoreEOS && m.isStopToken(nextToken) {
				pending.Free()
				break
			}
			if os.Getenv("SINTER_LOCAL_DEBUG") == "1" && i > 1 {
				log.Printf("llm: pipelined iter %d: pre-loop-body gap=%.3fs", i, time.Since(iterStart).Seconds())
			}

			// Dispatch the FOLLOWING step, chained onto `pending` (this
			// iteration's not-yet-read token), before blocking on its
			// read-back below — that overlap is the entire point (see
			// PipelinedGreedyArchitecture). Skipped on the final iteration:
			// there is no token after this one to dispatch for.
			stepStart := time.Now()
			var next tensor.Array
			if i+1 < genCfg.MaxTokens {
				next, err = pipelinedArch.ForwardDecodeArgmaxArray(pending, pos, cache)
				if err != nil {
					pending.Free()
					return fmt.Errorf("pipelined decode step %d: %w", i, err)
				}
				pos++
			}
			buildElapsed := time.Since(stepStart)

			readStart := time.Now()
			data, err := readToken(pending)
			readElapsed := time.Since(readStart)
			pending.Free()
			if os.Getenv("SINTER_LOCAL_DEBUG") == "1" {
				log.Printf("llm: pipelined decode step %d: pos=%d build=%.3fs read=%.3fs total=%.3fs",
					i, pos, buildElapsed.Seconds(), readElapsed.Seconds(), time.Since(stepStart).Seconds())
			}
			if err != nil {
				if next != nil {
					next.Free()
				}
				return fmt.Errorf("pipelined decode step %d: read token: %w", i, err)
			}
			if len(data) == 0 {
				if next != nil {
					next.Free()
				}
				return fmt.Errorf("pipelined decode step %d: empty token readback", i)
			}
			nextToken = int(data[0])
			generated = append(generated, nextToken)
			onTokStart := time.Now()
			if !m.shouldFilterToken(nextToken, genCfg) {
				if onToken != nil {
					onToken(nextToken)
				}
			}
			if os.Getenv("SINTER_LOCAL_DEBUG") == "1" {
				log.Printf("llm: pipelined iter %d: onToken+bookkeeping=%.3fs", i, time.Since(onTokStart).Seconds())
			}
			pending = next
			iterStart = time.Now()
		}
		m.storeGeneratedSlot(promptSlot, cache, tokenIDs, generated)
		return nil
	}

	if usePromptLookup {
		verifyArch, canVerify := m.arch.(interface {
			ForwardPrefillArgmaxAll(ids []int, startPos int, cache *KVCache) ([]int, error)
		})
		maxDraft := genCfg.PromptLookupMaxDrafts
		ngGramSize := 3
		pos := posBase
		allTokens := append(append([]int{}, tokenIDs...), nextToken)

	promptLookupOuter:
		for i := 1; i < genCfg.MaxTokens; {
			if err := ctx.Err(); err != nil {
				return err
			}
			if !genCfg.IgnoreEOS && m.isStopToken(nextToken) {
				break
			}

			candidates := findPromptLookupCandidates(allTokens, ngGramSize, maxDraft)
			if len(candidates) == 0 || !canVerify {
				stepStart := time.Now()
				t, err := greedyArch.ForwardDecodeArgmax(nextToken, pos, cache)
				if os.Getenv("SINTER_LOCAL_DEBUG") == "1" {
					log.Printf("llm: decode step %d: cheap path pos=%d elapsed=%.3fs", i, pos, time.Since(stepStart).Seconds())
				}
				if err != nil {
					return fmt.Errorf("decode step %d: %w", i, err)
				}
				pos++
				nextToken = t
				allTokens = append(allTokens, nextToken)
				generated = append(generated, nextToken)
				if !m.shouldFilterToken(nextToken, genCfg) {
					if onToken != nil {
						onToken(nextToken)
					}
				}
				i++
				continue
			}

			// Batched verify: feed [nextToken, candidates...] through the model.
			// predictions[j] = what the model thinks follows verifyIDs[j].
			// Take a snapshot before verify so we can rollback on rejection.
			stepStart := time.Now()
			snap := cache.SnapshotPrefix()
			verifyIDs := append([]int{nextToken}, candidates...)
			predictions, err := verifyArch.ForwardPrefillArgmaxAll(verifyIDs, pos, cache)
			if err != nil {
				snap.Free()
				return fmt.Errorf("prompt-lookup verify: %w", err)
			}

			// Accept tokens where model prediction matches the candidate.
			accepted := 0
			newNext := predictions[0]
			for j := 0; j < len(candidates) && j+1 < len(predictions); j++ {
				if predictions[j] != candidates[j] {
					break
				}
				accepted++
				newNext = predictions[j+1]
			}
			if os.Getenv("SINTER_LOCAL_DEBUG") == "1" {
				log.Printf("llm: decode step %d: verify pos=%d candidates=%d accepted=%d elapsed=%.3fs", i, pos, len(candidates), accepted, time.Since(stepStart).Seconds())
			}

			if accepted < len(candidates) {
				// Rollback: restore snapshot and re-run the accepted prefix.
				if err := cache.RestorePrefix(snap); err != nil {
					snap.Free()
					return fmt.Errorf("prompt-lookup rollback: %w", err)
				}
				snap.Free()
				// The re-run is unconditional and always includes nextToken,
				// even when accepted == 0: the restore just rolled the cache
				// back to pos, and nextToken (already emitted upstream) must
				// be re-fed to re-cache its K/V. Skipping it — as this path
				// once did for accepted == 0 — leaves a permanent hole in
				// the cache: the token is in the output stream but absent
				// from every later attention round.
				//
				// pos also advances by accepted+1, not accepted: after
				// re-feeding [nextToken, candidates[:accepted]...] the cache
				// holds pos+accepted+1 tokens, and every subsequent forward
				// must start there. Advancing by `accepted` alone desyncs
				// RoPE offsets from the cache by one position per partial
				// round — accumulating drift that turns output to garbage on
				// any workload where drafts are rejected mid-batch (novel
				// prose). Full accepts (the echo-heavy case the k-tuning was
				// benchmarked on) never hit this branch, which is why the
				// corruption looked model-specific. Matches ForwardDecodeMTP's
				// rollback accounting exactly.
				rerunIDs := append([]int{nextToken}, candidates[:accepted]...)
				if _, err := verifyArch.ForwardPrefillArgmaxAll(rerunIDs, pos, cache); err != nil {
					return fmt.Errorf("prompt-lookup re-run: %w", err)
				}
				pos += accepted + 1
			} else {
				snap.Free()
				pos += len(verifyIDs)
			}

			// Emit accepted tokens + the model's next prediction. A stop
			// token can land mid-batch: prompt-lookup drafts n-gram matches
			// from the existing conversation history, which in an agentic
			// tool-calling session is full of legitimate
			// <|im_end|><|im_start|>user turn-boundary patterns from
			// earlier turns — exactly what a 3-gram match right after a
			// tool result is likely to draft. shouldFilterToken already
			// hides the stop token itself from onToken, but nothing
			// previously stopped the loop from continuing to emit whatever
			// candidates or newNext followed it, decoding past EOS into a
			// hallucinated next turn (same bug class as the mtpOuter fix
			// for MTP's batch loop — see ForwardDecodeMTP's caller).
			for j := 0; j < accepted && i < genCfg.MaxTokens; j++ {
				generated = append(generated, candidates[j])
				allTokens = append(allTokens, candidates[j])
				if !m.shouldFilterToken(candidates[j], genCfg) {
					if onToken != nil {
						onToken(candidates[j])
					}
				}
				i++
				if m.isStopToken(candidates[j]) {
					break promptLookupOuter
				}
			}
			nextToken = newNext
			allTokens = append(allTokens, nextToken)
			if i < genCfg.MaxTokens {
				generated = append(generated, nextToken)
				if !m.shouldFilterToken(nextToken, genCfg) {
					if onToken != nil {
						onToken(nextToken)
					}
				}
				i++
			}
		}
		return nil
	}

	for i := 1; i < genCfg.MaxTokens; i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if !genCfg.IgnoreEOS && m.isStopToken(nextToken) {
			break
		}

		// Build recent tokens for the repetition penalty: the tail of
		// prompt-plus-generated (see repetitionPenaltyWindow), so the window
		// always includes the most recent generated tokens. The old code put
		// generated FIRST (append(generated, tokenIDs...)), so any prompt of
		// 64+ tokens — every real chat prompt — crowded all generated tokens
		// out of the window and the penalty never saw the loop it was
		// supposed to break.
		recent := repetitionPenaltyWindow(tokenIDs, generated)

		if useGPUArgmax {
			if i == 1 {
				logGenMem("before-first-plain-ForwardDecodeArgmax")
			}
			nextToken, err = greedyArch.ForwardDecodeArgmax(nextToken, posBase+i-1, cache)
			if i == 1 {
				logGenMem("after-first-plain-ForwardDecodeArgmax")
			}
			if err != nil {
				return fmt.Errorf("decode step %d: %w", i, err)
			}
		} else {
			logits, err = m.arch.ForwardDecode(nextToken, posBase+i-1, cache)
			if err != nil {
				return fmt.Errorf("decode step %d: %w", i, err)
			}

			if genCfg.RepetitionPenalty != 0 {
				applyRepetitionPenalty(logits, recent, genCfg.RepetitionPenalty)
			}
			if genCfg.PresencePenalty != 0 {
				applyPresencePenalty(logits, recent, genCfg.PresencePenalty)
			}

			nextToken = sample(logits, genCfg)
		}
		generated = append(generated, nextToken)

		if !m.shouldFilterToken(nextToken, genCfg) {
			if onToken != nil {
				onToken(nextToken)
			}
		}
	}

	if !imagePrompt {
		m.storeGeneratedSlot(promptSlot, cache, tokenIDs, generated)
	}
	return nil
}

// GenerateText is a convenience wrapper that collects all tokens into a string.
func (m *Model) GenerateText(ctx context.Context, prompt string, genCfg GenerateConfig) (string, error) {
	var tokenIDs []int
	err := m.Generate(ctx, prompt, genCfg, func(id int) {
		tokenIDs = append(tokenIDs, id)
	})
	if err != nil {
		return "", err
	}
	if m.remote != nil {
		return m.remote.remoteDecode(tokenIDs), nil
	}
	return m.tokenizer.Decode(tokenIDs), nil
}

// Close releases all GPU resources.
func (m *Model) Close() error {
	if m.remote != nil {
		// The remote Model holds no in-process GPU state; there is nothing to
		// free and no GPU thread to shut down.
		m.closed = true
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.closed {
		return nil
	}
	m.closed = true
	// Free on the same dedicated GPU thread everything was created on (see
	// runOnGPUThread), then shut the worker down.
	m.runOnGPUThread(func() {
		m.persistConversation()
		for _, slot := range m.prefixSlots {
			m.releaseSlotStorage(slot)
		}
		m.prefixSlots = nil
		if m.stream != nil {
			m.stream.Free()
			m.stream = nil
		}
		m.arch.FreeWeights()
	})
	close(m.gpuTasks)
	if m.spillDir != "" {
		_ = os.RemoveAll(m.spillDir)
	}
	return nil
}

// TokenizerEncode exposes the tokenizer for diagnostic purposes.
func (m *Model) TokenizerEncode(text string) []int {
	if m.remote != nil {
		return m.remote.remoteEncode(text)
	}
	return m.tokenizer.Encode(text)
}

// EncodeIDs exposes raw text→token-ID encoding without a loaded model
// (prompt-cache warmup, deterministic tests, tools that only need the
// tokenizer).
func EncodeIDs(tokenizerPath, text string) ([]int, error) {
	tok, err := LoadTokenizer(tokenizerPath)
	if err != nil {
		return nil, err
	}
	return tok.Encode(text), nil
}

// DecodeTokenIDs converts a token-ID slice back to text (diagnostics).
func (m *Model) DecodeTokenIDs(ids []int) string {
	if m.remote != nil {
		return m.remote.remoteDecode(ids)
	}
	return m.tokenizer.Decode(ids)
}

// FormatChat applies the chat template to a list of messages, producing the
// raw prompt string fed to the model.
func (m *Model) FormatChat(messages []ChatMessage) string {
	if m.remote != nil {
		return m.remote.renderChat(messages, true, false)
	}
	return m.tokenizer.FormatChat(messages)
}

// Tokenizer exposes the loaded tokenizer (family detection, encoding
// helpers). Nil-safe only after a successful NewModel* call.
func (m *Model) Tokenizer() *Tokenizer { return m.tokenizer }

// FormatChatForModel renders messages with the template variant that matches
// the loaded model's own chat template. Qwen-family generation cues append an
// empty <think>\n\n</think>\n\n block ("answer directly"); MiniCPM5's
// reference template instead appends a bare newline after
// <|im_start|>assistant — its vocab reaches for that newline first (verified:
// argmax from the bare cue is token 220 "Ċ"), and a pre-filled empty think
// block makes it answer with nothing (first token = <|im_end|>). Callers that
// don't have a model instance yet can use Tokenizer.FormatChat.
func (m *Model) FormatChatForModel(messages []ChatMessage) string {
	if m.remote != nil {
		return m.remote.renderChat(messages, true, false)
	}
	if m.tokenizer != nil && m.tokenizer.isMiniCPM5() {
		return m.tokenizer.formatMiniCPM5Chat(messages)
	}
	return m.tokenizer.FormatChat(messages)
}

// FormatChatThinking renders messages like FormatChatForModel but lets the
// caller choose the thinking mode for models whose reference template
// supports it (Qwen3.8 family: open <think>\n cue = thinking on, closed
// empty block = off; LFM3: open <think> cue likewise; the trace arrives
// via GenerateConfig.ReasoningFn). Families whose template has no thinking
// toggle (Qwen3.5, MiniCPM5, LFM2 — always the closed empty block; Gemma —
// none) ignore enableThinking and behave exactly like FormatChatForModel.
// This keeps "thinking off" as the universal default: a caller that never
// asks about thinking gets today's behavior on every model.
func (m *Model) FormatChatThinking(messages []ChatMessage, enableThinking bool) string {
	if m.remote != nil {
		return m.remote.renderChat(messages, true, enableThinking)
	}
	if m.tokenizer == nil {
		return ""
	}
	if m.tokenizer.isLFM3() {
		return m.tokenizer.formatLFM3Chat(messages, enableThinking)
	}
	if m.tokenizer.isQwen4() {
		return m.tokenizer.formatQwen4Chat(messages, nil, enableThinking)
	}
	if m.tokenizer.marksPreserveThinking {
		return m.tokenizer.formatPreserveThinkingChat(messages, enableThinking)
	}
	return m.FormatChatForModel(messages)
}

// FormatChatPrefix applies the chat template without the trailing
// "generate now" cue — see Tokenizer.FormatChatPrefix. Callers use this to
// identify a static prompt prefix (e.g. system message + tool definitions)
// worth warming with WarmSystemPrefix.
func (m *Model) FormatChatPrefix(messages []ChatMessage) string {
	if m.remote != nil {
		return m.remote.renderChat(messages, false, false)
	}
	return m.tokenizer.FormatChatPrefix(messages)
}

// FormatChatPrefixTools is FormatChatPrefix with the tools the prompt will
// declare. On a template that puts them inside its first system turn
// (Qwen4), a prefix rendered without them never matches the real prompt,
// so warming it would be wasted work.
func (m *Model) FormatChatPrefixTools(messages []ChatMessage, tools []ToolSpec) string {
	if m.remote != nil {
		return m.remote.renderChat(messages, false, false)
	}
	if m.tokenizer != nil && m.tokenizer.isQwen4() {
		return m.tokenizer.formatQwen4Prefix(messages, tools, true)
	}
	return m.tokenizer.FormatChatPrefix(messages)
}

// WarmSystemPrefix ensures a KV cache slot exists for the given static
// prompt prefix, prefilling it if not already cached. Many otherwise-
// unrelated conversations share this exact prefix — sprout runs subagents
// concurrently (pkg/agent/subagent_runners.go RunParallel) sharing this one
// Model, and each currently pays a full prefill for identical system
// prompt + tool definition boilerplate on its first turn. Warming it once
// lets every conversation's first turn delta-prefill instead of waiting
// until its second turn to get a cache hit.
//
// Cheap to call on every request: no-ops immediately once a matching slot
// already exists. No-ops (rather than erroring) if prompt is too short to
// bother caching or too long for maxPrefixLen, since either way the normal
// per-conversation caching in Generate still works correctly on its own.
func (m *Model) WarmSystemPrefix(prompt string) error {
	if m.remote != nil {
		// The server's cache_prompt handles KV caching; there is no local KV
		// slot to warm. No-op (mirrors the native path's short-prefix no-op).
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.closed {
		return fmt.Errorf("llm: model is closed")
	}

	tokenIDs := m.tokenizer.Encode(prompt)
	if m.cfg.BOSTokenID > 0 && (len(tokenIDs) == 0 || tokenIDs[0] != m.cfg.BOSTokenID) {
		tokenIDs = append([]int{m.cfg.BOSTokenID}, tokenIDs...)
	}
	// The generation cue at the end of the rendered prefix does not survive
	// into the next turn's rendering, so the slot is built and keyed on the
	// stable prefix only (same holdback Generate applies). Without this the
	// slot is never a prefix of a real conversation and is never reused.
	warmIDs := tokenIDs
	if hold := m.tokenizer.snapshotHoldback(tokenIDs); hold > 0 {
		warmIDs = tokenIDs[:len(tokenIDs)-hold]
	}
	if len(warmIDs) < minPrefixReuse || len(warmIDs) > m.maxPrefixLenTokens() {
		return nil
	}

	for _, slot := range m.prefixSlots {
		if len(slot.tokens) == len(warmIDs) && longestCommonPrefix(warmIDs, slot.tokens) == len(warmIDs) {
			m.prefixSeq++
			slot.lastUsed = m.prefixSeq // keep the warm base fresh for LRU purposes
			return nil                  // already warmed
		}
	}

	var warmErr error
	warmStart := time.Now()
	source := "prefill"
	defer func() {
		if warmErr == nil && os.Getenv("SINTER_LOCAL_DEBUG") == "1" {
			log.Printf("llm: warm system prefix: source=%s tokens=%d elapsed=%.2fs", source, len(warmIDs), time.Since(warmStart).Seconds())
		}
	}()
	m.runOnGPUThread(func() {
		s, err := m.backend.DefaultGPUStream()
		if err != nil {
			warmErr = fmt.Errorf("get GPU stream: %w", err)
			return
		}
		m.stream = s
		m.arch.SetStream(s)

		// A previous process may have persisted this exact prefix. Restoring
		// it is the whole point of the store: the system prompt costs a full
		// prefill on every cold start otherwise. A load failure is not fatal
		// — fall through and prefill, which is what would have happened
		// without the store.
		if m.prefixStore != nil {
			if entry, path, ok := m.prefixStore.Find(warmIDs, ""); ok && len(entry.tokens) == len(warmIDs) {
				if restored, loadErr := m.prefixStore.Load(path, m.cacheSlots(), s, m.backend); loadErr == nil {
					newIdx := m.storePrefixSlot(-1, entry.tokens, entry.imageKey, entry.posDelta, restored)
					m.prefixSlots[newIdx].protected = true
					m.spillIdleSlots(newIdx)
					source = "disk"
					return
				}
			}
		}

		cache := NewKVCache(m.cacheSlots(), s, m.backend)
		defer cache.Free()

		// Chunked like Generate's prefill: a looped architecture's
		// whole-prompt forward holds a transient proportional to its length
		// (Inkling: 38 GB unchunked at 3K tokens, 21 GB chunked).
		if _, err := m.prefillText(warmIDs, 0, cache); err != nil {
			warmErr = fmt.Errorf("warm system prefix: %w", err)
			return
		}

		snap, snapErr := cache.SnapshotForSlot()
		if snapErr != nil {
			warmErr = fmt.Errorf("snapshot system prefix: %w", snapErr)
			return
		}
		newIdx := m.storePrefixSlot(-1, warmIDs, "", 0, snap)
		m.prefixSlots[newIdx].protected = true
		m.spillIdleSlots(newIdx)

		// Persist for the next process. Non-fatal: a store that cannot be
		// written (read-only cache dir, full disk) only costs the next cold
		// start its prefill.
		if m.prefixStore != nil {
			_ = m.prefixStore.Save(prefixStoreEntry{tokens: warmIDs}, m.prefixSlots[newIdx].cache)
		}
	})
	return warmErr
}

// ThinkingBudgetExhausted reports whether the last Generate ended because
// it exceeded GenerateConfig.MaxThinkingTokens. The run produced no answer
// text; callers should surface it as a budget stop rather than a clean end.
func (m *Model) ThinkingBudgetExhausted() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.lastThinkBudgetHit
}

// DecodeToken converts a single token ID back to text (for streaming deltas).
// ImageMarker is the text the model's chat template emits for one image:
// the engine expands it to the image's real token count. The empty string
// means the model takes no images.
func (m *Model) ImageMarker() string {
	if m.arch != nil {
		if mt, ok := m.arch.(imageMarkerTexter); ok {
			if s := mt.ImageMarkerText(); s != "" {
				return s
			}
		}
	}
	if m.cfg.Arch == "inkling2_loop_text" && m.arch != nil {
		if ima, ok := m.arch.(ImageMarkerArchitecture); ok {
			return fmt.Sprintf("<|unused_%d|>", ima.ImageMarkerToken())
		}
	}
	return "<|vision_start|><|image_pad|><|vision_end|>"
}

// imageMarkerTexter is implemented by architectures whose template wraps
// the image placeholder in markers of its own.
type imageMarkerTexter interface {
	ImageMarkerText() string
}

// PreprocessImage runs the model's image preprocessing pipeline on one
// decoded image. maxTokens caps how many image tokens the image may expand
// to (0 = no cap).
func (m *Model) PreprocessImage(img *vision.Image, maxTokens int) (*vision.Pixels, error) {
	if m.cfg.Arch == "inkling2_loop_text" {
		cap := maxTokens
		if cap <= 0 {
			cap = int(^uint(0) >> 1)
		}
		return vision.PreprocessInkling(img, cap)
	}
	cfg := vision.DefaultConfig()
	if maxTokens > 0 {
		cfg = cfg.WithMaxTokens(maxTokens)
	}
	return vision.Preprocess(img, cfg)
}

// ToolSpec is one tool definition in the OpenAI wire format.
type ToolSpec struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

// FormatChatTools renders the conversation with the architecture's native
// tool template. ok is false for architectures without one; the caller then
// falls back to its text-injection path.
func (m *Model) FormatChatTools(messages []ChatMessage, tools []ToolSpec) (string, bool) {
	return m.formatChatTools(messages, tools, true)
}

// FormatChatToolsThinking is FormatChatTools with the thinking mode the
// template's generation cue should carry, for models whose template
// has one (Qwen4: an open or closed <think>).
func (m *Model) FormatChatToolsThinking(messages []ChatMessage, tools []ToolSpec, enableThinking bool) (string, bool) {
	return m.formatChatTools(messages, tools, enableThinking)
}

func (m *Model) formatChatTools(messages []ChatMessage, tools []ToolSpec, enableThinking bool) (string, bool) {
	if m.tokenizer != nil && m.tokenizer.isQwen4() {
		return m.tokenizer.formatQwen4Chat(messages, tools, enableThinking), true
	}
	if m.cfg.Arch != "inkling2_loop_text" {
		return "", false
	}
	return m.tokenizer.FormatChatWithTools(messages, inklingToolDeclare(tools)), true
}

// inklingToolDeclare renders the template's tool_declare system message:
// the specs as one compact JSON array with sorted keys.
func inklingToolDeclare(tools []ToolSpec) string {
	if len(tools) == 0 {
		return ""
	}
	// Marshal each spec through a map so the JSON keys come out sorted,
	// matching the template's dictsort.
	list := make([]map[string]any, 0, len(tools))
	for _, t := range tools {
		typ := t.Type
		if typ == "" {
			typ = "function"
		}
		params := any(map[string]any{})
		if len(t.Parameters) > 0 {
			var parsed any
			if json.Unmarshal(t.Parameters, &parsed) == nil {
				params = parsed
			}
		}
		list = append(list, map[string]any{
			"description": t.Description,
			"name":        t.Name,
			"parameters":  params,
			"type":        typ,
		})
	}
	return "<|message_system|>tool_declare<|content_xml|>" + jsonNoEscape(list) + "<|end_message|>"
}

func (m *Model) DecodeToken(id int) string {
	if m.remote != nil {
		return m.remote.remoteDecodeToken(id)
	}
	return m.tokenizer.Decode([]int{id})
}

// Config returns the model's configuration.
func (m *Model) Config() ModelConfig { return m.cfg }

// cacheSlots is the number of KV-cache slots the architecture needs. Looped
// decoders run some layers more than once per token and keep state per visit,
// so they report more slots than they have layers.
func (m *Model) cacheSlots() int {
	if s, ok := m.arch.(CacheSlotted); ok {
		return s.CacheSlots()
	}
	return m.cfg.NumLayers
}

// MTPAvailable reports whether the loaded model has a multi-token
// prediction head (raw Qwen3.5 HF exports with mtp.* weights). When true,
// the greedy path uses MTP-assisted speculative decoding automatically
// (GenerateConfig.MaxMTPDrafts > 0).
func (m *Model) MTPAvailable() bool {
	mtpArch, ok := m.arch.(MTPArchitecture)
	return ok && mtpArch.MTPAvailable()
}

// LastPromptMs returns the wall time, in milliseconds, of the most recent
// Generate call's prefill phase (prefill start to prefill completion, before
// the decode loop). It is 0 before the first Generate. This gives callers a
// prefill-vs-decode split without changing Generate's signature (Generate has
// no metrics return): the value is written on the inference thread while
// Generate holds m.mu for the whole call, and read here under the same
// mutex, so it is race-free. A caller invoking LastPromptMs after Generate
// returns sees a consistent value because Generate releases m.mu before
// returning.
func (m *Model) LastPromptMs() int64 {
	if m.remote != nil {
		return m.remote.LastPromptMsRemote()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.lastPromptMs
}

// GenerationStats describes the most recent Generate call's prompt work.
type GenerationStats struct {
	PromptTokens    int // prompt tokens processed (not served from cache)
	CachedTokens    int // prompt tokens reused from the KV cache
	PromptMs        int64
	GeneratedTokens int
	DecodeMs        int64
}

// LastGenerationStats returns the most recent Generate call's stats as the
// llama.cpp server reported them. ok is false on the in-process path,
// which reports prefill time only, through LastPromptMs.
func (m *Model) LastGenerationStats() (stats GenerationStats, ok bool) {
	if m.remote == nil {
		return GenerationStats{}, false
	}
	return m.remote.generationStats(), true
}

// ContextLength returns the effective context window the model can handle.
// Local models advertise a huge native window (Qwen3.5 max_position_embeddings
// is 262K), but a small quantized model goes stale/cogency-degrades long
// before that. Sprout's context-profile auto-detection keys off this value:
// reporting a bounded window keeps small models in Low-Context Mode, where
// the lite prompt + 8-tool allowlist + tighter compaction keep them cogent.
//
// The cap has moved: 32K proved too tight for agentic work; 64K was the
// next design point; it's currently 128K. That 128K figure predates this
// session's memory-pressure findings (see ApplyMemoryLimits in memory.go)
// — it was not re-validated against the 16GB-class machine's real,
// measured headroom, and the hybrid architecture's 1-in-5 full-attention
// layers still hold a KV cache that grows linearly with context even
// though DeltaNet layers don't. Worth revisiting the cap itself, not just
// this comment, given what's been learned.
func (m *Model) ContextLength() int {
	if m.remote != nil {
		return m.remote.ContextLengthRemote(m.cfg.MaxPosition)
	}
	const localModelContextCap = 128_000
	if m.cfg.MaxPosition <= 0 {
		return localModelContextCap
	}
	if m.cfg.MaxPosition < localModelContextCap {
		return m.cfg.MaxPosition
	}
	return localModelContextCap
}

// BOSID returns the beginning-of-sequence token ID.
func (m *Model) BOSID() int { return m.cfg.BOSTokenID }

// makeIDsArray converts token IDs to a tensor int64 array [1, seqLen].
func (m *Model) makeIDsArray(ids []int) tensor.Array {
	data := make([]int64, len(ids))
	for i, id := range ids {
		data[i] = int64(id)
	}
	arr, _ := m.backend.NewArrayFromInt64(data, []int{1, len(ids)})
	return arr
}

// prefillChunkTokens bounds how many prompt tokens one prefill forward
// processes. Peak memory scales with chunk length: MLX evaluates a whole
// forward as one lazy graph, and the fused SDPA kernel's scratch scales with
// the query length. An architecture whose forward bounds its own transient
// memory can ask for longer chunks (PrefillChunkSizer).
// SINTER_PREFILL_CHUNK overrides both; 0 disables chunking.
const prefillChunkTokens = 512

// PrefillChunkSizer is implemented by architectures that prefer a prefill
// chunk length other than prefillChunkTokens.
type PrefillChunkSizer interface {
	PrefillChunkTokens() int
}

// PrefillChunkOverride returns SINTER_PREFILL_CHUNK when it is set to a
// valid length, so architectures that chunk internally follow it too.
func PrefillChunkOverride() (int, bool) {
	if v := os.Getenv("SINTER_PREFILL_CHUNK"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n, true
		}
	}
	return 0, false
}

func (m *Model) prefillChunk() int {
	if n, ok := PrefillChunkOverride(); ok {
		return n
	}
	if cs, ok := m.arch.(PrefillChunkSizer); ok {
		if n := cs.PrefillChunkTokens(); n > 0 {
			return n
		}
	}
	return prefillChunkTokens
}

// prefillText runs a text prompt's prefill in chunks through the KV cache,
// returning the last position's logits. Every architecture already supports
// extending a populated cache from an absolute position (that is the
// prefix-cache delta path), so this needs no per-architecture work. The
// buffer pool is returned to the OS after every chunk: MLX pools freed
// buffers by default, and across a long prompt nothing else ever gives
// them back, which is what made peak memory track prompt length.
//
// startPos is the absolute position of tokenIDs[0]: 0 for a fresh prompt,
// or the shared prefix length when the cache already holds that prefix
// (the delta path). A restored-prefix delta is the common shape in an
// agent loop — every turn after the first is "cached system prompt + new
// tool output" — and its tool output is exactly what grows without bound.
func (m *Model) prefillText(tokenIDs []int, startPos int, cache *KVCache) ([]float32, error) {
	chunk := m.prefillChunk()
	if chunk <= 0 || len(tokenIDs) <= chunk {
		ids := m.makeIDsArray(tokenIDs)
		defer ids.Free()
		if startPos == 0 {
			return m.arch.ForwardPrefill(ids, len(tokenIDs), cache)
		}
		return m.arch.ForwardPrefillFrom(ids, len(tokenIDs), startPos, cache)
	}
	var logits []float32
	for start := 0; start < len(tokenIDs); start += chunk {
		end := min(start+chunk, len(tokenIDs))
		ids := m.makeIDsArray(tokenIDs[start:end])
		var (
			out []float32
			err error
		)
		if startPos == 0 && start == 0 {
			out, err = m.arch.ForwardPrefill(ids, end, cache)
		} else {
			out, err = m.arch.ForwardPrefillFrom(ids, end-start, startPos+start, cache)
		}
		ids.Free()
		if err != nil {
			return nil, err
		}
		logits = out
		if end < len(tokenIDs) {
			if err := m.backend.ClearCache(); err != nil {
				return nil, fmt.Errorf("prefill chunk at %d: clear cache: %w", end, err)
			}
		}
		logGenMem(fmt.Sprintf("prefill-chunk-%d", end))
	}
	return logits, nil
}

// promptEndsInsideThink reports whether the token stream ends inside an open
// <think> block: the last <think> comes after the last </think> (or there is
// no close at all). Used to seed inThinkBlock for the generation run.
// stablePrefixTokens returns how many of ids encode stable, or 0 when stable
// is empty, not a strict prefix of prompt, or does not end on a token
// boundary of ids.
func (m *Model) stablePrefixTokens(stable, prompt string, ids []int) int {
	if stable == "" || len(stable) >= len(prompt) || !strings.HasPrefix(prompt, stable) {
		return 0
	}
	sids := m.tokenizer.Encode(stable)
	if m.cfg.BOSTokenID > 0 && (len(sids) == 0 || sids[0] != m.cfg.BOSTokenID) {
		sids = append([]int{m.cfg.BOSTokenID}, sids...)
	}
	if len(sids) == 0 || len(sids) >= len(ids) || longestCommonPrefix(sids, ids) != len(sids) {
		return 0
	}
	return len(sids)
}

func promptEndsInsideThink(tokenIDs []int, thinkID, endThinkID int) bool {
	lastThink := -1
	lastEnd := -1
	for i, id := range tokenIDs {
		if id == thinkID {
			lastThink = i
		} else if id == endThinkID {
			lastEnd = i
		}
	}
	if thinkID == 0 {
		return false // model has no thinking tokens
	}
	return lastThink > lastEnd
}

// bestPrefixSlot finds the retained slot whose entire token sequence is a
// true prefix of tokenIDs, preferring the longest match. Returns shared=0,
// idx=-1 if no slot qualifies. A full-slot match is required — not just the
// longest common substring — because DeltaNet's recurrent state is
// sequence-dependent; restoring from any position other than the exact end
// of a previously-computed sequence would corrupt the linear-attention
// layers (see minPrefixReuse).
func (m *Model) bestPrefixSlot(tokenIDs []int, imageKey string) (shared int, idx int) {
	idx = -1
	for i, slot := range m.prefixSlots {
		// A slot built from different images has the same token ids but
		// different K/V, so it must not match even when the ids line up.
		if slot.imageKey != imageKey {
			continue
		}
		s := longestCommonPrefix(tokenIDs, slot.tokens)
		if s == len(slot.tokens) && s > shared {
			shared = s
			idx = i
		}
	}
	return shared, idx
}

// storeIndexFor decides which index to pass to storePrefixSlot for a
// just-completed generation, given the slot bestPrefixSlot matched (or -1).
// A protected slot (see prefixSlot.protected) is a warm base shared by many
// otherwise-unrelated conversations, not this one's own prior-turn slot —
// overwriting it in place would destroy the reusable short prefix and force
// every future caller to pay a full re-prefill. So a match against a
// protected slot is treated like no match at all (storePrefixSlot appends a
// new slot instead), after bumping the base's lastUsed so LRU eviction
// doesn't mistake it for idle just because it was read from, not written to.
func (m *Model) storeIndexFor(slotIdx int) int {
	if slotIdx < 0 || !m.prefixSlots[slotIdx].protected {
		return slotIdx
	}
	m.prefixSeq++
	m.prefixSlots[slotIdx].lastUsed = m.prefixSeq
	return -1
}

// storePrefixSlot records a freshly prefilled prompt's KV snapshot and
// returns the index it landed at. matchedIdx is the slot bestPrefixSlot
// returned for this same call, or -1; when set, that slot is updated in
// place (it's this same conversation's next turn) rather than treated as a
// new entry. Otherwise a new slot is added, evicting the least-recently-used
// one once at capacity. Callers should follow up with spillIdleSlots(idx) so
// only the slot just stored stays GPU-resident.
func (m *Model) storePrefixSlot(matchedIdx int, tokens []int, imageKey string, posDelta int, cache *KVCache) int {
	m.prefixSeq++
	if matchedIdx >= 0 {
		slot := m.prefixSlots[matchedIdx]
		m.releaseSlotStorage(slot)
		slot.cache = cache
		slot.diskPath = ""
		slot.tokens = tokens
		slot.imageKey = imageKey
		slot.posDelta = posDelta
		slot.lastUsed = m.prefixSeq
		return matchedIdx
	}
	if len(m.prefixSlots) < m.maxPrefixSlots() {
		m.prefixSlots = append(m.prefixSlots, &prefixSlot{tokens: tokens, imageKey: imageKey, posDelta: posDelta, cache: cache, lastUsed: m.prefixSeq})
		return len(m.prefixSlots) - 1
	}
	lruIdx := 0
	for i, slot := range m.prefixSlots {
		if slot.lastUsed < m.prefixSlots[lruIdx].lastUsed {
			lruIdx = i
		}
	}
	m.releaseSlotStorage(m.prefixSlots[lruIdx])
	m.prefixSlots[lruIdx] = &prefixSlot{tokens: tokens, imageKey: imageKey, posDelta: posDelta, cache: cache, lastUsed: m.prefixSeq}
	return lruIdx
}

// releaseSlotStorage frees whatever backing storage a slot about to be
// overwritten or evicted holds — its GPU cache if resident, or its spilled
// file on disk if cold.
func (m *Model) releaseSlotStorage(slot *prefixSlot) {
	if slot.cache != nil {
		slot.cache.Free()
	}
	if slot.diskPath != "" {
		_ = os.Remove(slot.diskPath)
	}
}

// spillIdleSlots writes every GPU-resident slot except keepIdx to disk and
// frees its GPU memory, so at most one conversation's prefix cache is ever
// resident at rest — remembering every other conversation costs disk space,
// not RAM. keepIdx is -1 to spill everything (e.g. before Close). Spill
// failures are non-fatal: a slot that can't be written to disk is dropped
// entirely (releaseSlotStorage via the next store/evict) rather than risk
// leaving it stranded in an inconsistent state.
func (m *Model) spillIdleSlots(keepIdx int) {
	var keepPartner *prefixSlot
	if keepIdx >= 0 {
		keepPartner = m.prefixSlots[keepIdx].partner
	}
	for i, slot := range m.prefixSlots {
		if i == keepIdx || slot == keepPartner || slot.cache == nil {
			continue
		}
		path, err := m.newSpillPath()
		if err != nil {
			continue // no spill dir available — leave it resident
		}
		if err := slot.cache.SaveToDisk(path); err != nil {
			_ = os.Remove(path)
			continue // spill failed — leave it resident rather than lose it
		}
		slot.cache.Free()
		slot.cache = nil
		slot.diskPath = path
	}
}

// adoptPersistedSlot loads the disk-persisted prefix slot whose entire token
// sequence is a true prefix of tokenIDs and registers it as an in-memory
// slot, returning its index (or -1 when nothing matches). This is what makes
// a fresh process's first turn cheap: the warm system prefix was persisted by
// a previous run, so the turn delta-prefills instead of paying the full
// prefill. Must run on the model's dedicated GPU thread, since it allocates
// GPU arrays.
//
// The persisted file is left in place — it is shared with every other
// process using this model, unlike the temp spill files ensureSlotResident
// consumes.
func (m *Model) adoptPersistedSlot(tokenIDs []int, imageKey string, longerThan int) int {
	if m.prefixStore == nil {
		return -1
	}
	entry, path, ok := m.prefixStore.Find(tokenIDs, imageKey)
	if !ok || len(entry.tokens) <= longerThan {
		return -1
	}
	cache, err := m.prefixStore.Load(path, m.cacheSlots(), m.stream, m.backend)
	if err != nil {
		return -1
	}
	return m.storePrefixSlot(-1, entry.tokens, entry.imageKey, entry.posDelta, cache)
}

// ensureSlotResident loads the slot at idx back from disk if it was
// spilled, so its cache is safe to pass to KVCache.RestorePrefix. Must run
// on the model's dedicated GPU thread (runOnGPUThread) — LoadKVCacheFromDisk
// allocates new GPU arrays.
func (m *Model) ensureSlotResident(idx int) (*KVCache, error) {
	slot := m.prefixSlots[idx]
	if slot.cache != nil {
		return slot.cache, nil
	}
	loaded, err := LoadKVCacheFromDisk(slot.diskPath, m.stream, m.backend)
	if err != nil {
		return nil, err
	}
	_ = os.Remove(slot.diskPath)
	slot.cache = loaded
	slot.diskPath = ""
	return loaded, nil
}

// newSpillPath returns a fresh file path for a spilled prefix slot, creating
// this Model's spill directory on first use.
func (m *Model) newSpillPath() (string, error) {
	var mkdirErr error
	m.spillDirOnce.Do(func() {
		m.spillDir, mkdirErr = os.MkdirTemp("", "sprout-kvcache-*")
	})
	if mkdirErr != nil {
		return "", fmt.Errorf("create spill dir: %w", mkdirErr)
	}
	if m.spillDir == "" {
		return "", fmt.Errorf("spill dir unavailable")
	}
	m.spillSeq++
	return filepath.Join(m.spillDir, fmt.Sprintf("slot-%d.bin", m.spillSeq)), nil
}

// longestCommonPrefix returns the length of the shared prefix of a and b.
// imageKeyFor derives the cache key for a prompt's images. It hashes the
// preprocessed pixels rather than the source bytes: the pixels are exactly
// the tower's input, so two encodings of the same picture that preprocess
// identically share a key (and their K/V), while any difference that would
// change the tower's output — size, crop, normalization — changes it.
//
// Returns "" for a text-only prompt, which is the value a slot must carry to
// match a text-only request.
func imageKeyFor(parts []ImagePart) string {
	if len(parts) == 0 {
		return ""
	}
	h := sha256.New()
	for i, p := range parts {
		if p.Pixels == nil {
			// No pixels means no tower output; fold the index in so two
			// such parts do not collide with a text-only prompt.
			fmt.Fprintf(h, "nil:%d;", i)
			continue
		}
		// Grid first: the same pixel buffer reshaped to a different grid is
		// a different image as far as positions and token count go.
		fmt.Fprintf(h, "grid:%d,%d,%d;", p.Pixels.GridTHW[0], p.Pixels.GridTHW[1], p.Pixels.GridTHW[2])
		fmt.Fprintf(h, "text:%q;", p.AfterText)
		var buf [4]byte
		for _, f := range p.Pixels.Data {
			binary.LittleEndian.PutUint32(buf[:], math.Float32bits(f))
			h.Write(buf[:])
		}
		h.Write([]byte("|"))
	}
	return hex.EncodeToString(h.Sum(nil))
}

func longestCommonPrefix(a, b []int) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

// findPromptLookupCandidates searches the token sequence for an n-gram match
// with the last nGramSize tokens. If found, returns up to maxDraft tokens
// that follow the match. This predicts what the model will likely echo from
// context (code patterns, file contents, repetitive structures).
func findPromptLookupCandidates(tokens []int, nGramSize, maxDraft int) []int {
	if len(tokens) < nGramSize+1 {
		return nil
	}
	tail := tokens[len(tokens)-nGramSize:]
	for i := len(tokens) - nGramSize - 1; i >= nGramSize-1; i-- {
		match := true
		for j := 0; j < nGramSize; j++ {
			if tokens[i-nGramSize+1+j] != tail[j] {
				match = false
				break
			}
		}
		if match {
			candidates := []int{}
			for j := i + 1; j < len(tokens)-nGramSize && len(candidates) < maxDraft; j++ {
				candidates = append(candidates, tokens[j])
			}
			if len(candidates) > 0 {
				return candidates
			}
		}
	}
	return nil
}

// shouldFilterToken returns true if the token should be hidden from the caller.
// Qwen3.5 emits a <think>...</think> block before the answer when thinking is
// enabled (the chat template default). When ThinkingTokens is false, every
// token inside the block is filtered and the open/close markers themselves are
// dropped. State (inThinkBlock) lives on the Model, which Generate owns for the
// whole run under mu.
func (m *Model) shouldFilterToken(tokenID int, genCfg GenerateConfig) bool {
	m.genTokens++
	m.genIDs = append(m.genIDs, tokenID)
	// Never surface the EOS token to callbacks: it terminates generation and
	// decoding it would inject <|im_end|> (or similar) into the output text.
	if m.isStopToken(tokenID) {
		return true
	}

	// The > 0 guards matter: IDOf returns 0 for "token not in vocab", and
	// real tokenizers put real tokens at id 0 (gemma4 ships <pad> as added
	// token 0). Without the guard, one emitted id-0 token on a model with no
	// think markers would open a phantom think block and silently filter
	// every following token until another id-0 closed it.
	if m.thinkID > 0 && tokenID == m.thinkID {
		m.inThinkBlock = true
		m.thinkStart = len(m.genIDs)
		return true // drop the <think> marker itself
	}
	if m.endThinkID > 0 && tokenID == m.endThinkID {
		m.inThinkBlock = false
		if genCfg.ReasoningFn != nil {
			genCfg.ReasoningFn("\n") // close off the trace with the template's newline
		}
		return true // drop the </think> marker itself
	}

	if m.inThinkBlock {
		m.noteThinkingToken(genCfg)
		if genCfg.ReasoningFn != nil {
			genCfg.ReasoningFn(m.DecodeToken(tokenID))
		}
		if !genCfg.ThinkingTokens {
			return true // inside the thinking block — hide unless asked for it
		}
		return false
	}
	if m.multimodalIDs[tokenID] {
		return true // modality placeholder this text-only engine can't emit
	}
	return false
}
