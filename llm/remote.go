//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

// remoteClient is sinter's hardware-aware escape hatch: on machines where a
// llama.cpp server is the fast inference path (Snapdragon X / Adreno, where the
// in-process GGML backend is CPU-only and slow), NewModel returns a Model whose
// Generate streams from the server's HTTP API instead of loading safetensors in
// process. The Model keeps its full method surface, so callers (sprout-local)
// are unchanged — they just get the server's speed and model.
//
// Wire protocol (llama.cpp server):
//   - POST /completion        raw completion, SSE with per-token "tokens":[id]
//                             and "content" deltas — used by Generate so the
//                             onToken(tokenID) contract is honored exactly.
//   - POST /tokenize          text -> token ids (TokenizerEncode / metrics).
//   - POST /detokenize        token ids -> text (DecodeToken).
//   - POST /apply-template    messages -> prompt, with the model's own chat
//                             template (FormatChat and friends).
//   - GET  /props             n_ctx for ContextLength.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const defaultRemoteURL = "http://127.0.0.1:8399"

// remoteClient holds the connection details for a running llama.cpp server.
type remoteClient struct {
	baseURL string
	http    *http.Client

	// stopIDs are token IDs the server treats as generation terminators
	// (its eos/bos stop strings). The SSE stream emits the EOS token as a
	// regular token with stop:false, so remoteGenerate filters them out to
	// mirror the native path's contract: stop on EOS, never emit it.
	// Resolved once from /props + /tokenize and cached.
	stopIDs     []int
	stopIDsOnce sync.Once

	// tokenText memoizes /detokenize per token ID (int -> string), so a
	// streaming caller decoding every token pays one round trip per
	// distinct token instead of one per generated token.
	tokenText sync.Map

	// noServerTemplate is set once the server reports it has no
	// /apply-template, so later renders skip straight to the built-in
	// format.
	noServerTemplate atomic.Bool

	statsMu   sync.Mutex
	lastStats GenerationStats
}

// detectRemoteClient reports whether inference should be delegated to a
// llama.cpp server. It returns nil when no server should be used.
//
// Resolution order:
//  0. SINTER_NO_REMOTE set -> never delegate (force in-process). An escape
//     hatch for tests and for forcing the local backend on a server box.
//  1. SINTER_LLM_URL set -> always use it (explicit override).
//  2. A server already answering at SINTER_LLM_URL or the default :8399 ->
//     use it (the operator started snap-x-llm).
//  3. Snapdragon X hardware with a reachable snap-x-llm launcher -> start the
//     server and use it.
func detectRemoteClient() *remoteClient {
	if os.Getenv("SINTER_NO_REMOTE") != "" {
		return nil
	}
	if u := os.Getenv("SINTER_LLM_URL"); u != "" {
		return &remoteClient{baseURL: strings.TrimRight(u, "/"), http: remoteHTTPClient()}
	}
	// A server is already up (snap-x-llm serve / serve-all).
	if remoteServerUp(defaultRemoteURL) {
		return &remoteClient{baseURL: defaultRemoteURL, http: remoteHTTPClient()}
	}
	// Snapdragon X: start the server if the launcher is present.
	if isSnapdragonXHardware() {
		if err := startSnapxServer(); err == nil && remoteServerUp(defaultRemoteURL) {
			return &remoteClient{baseURL: defaultRemoteURL, http: remoteHTTPClient()}
		}
	}
	return nil
}

func remoteHTTPClient() *http.Client {
	return &http.Client{
		// No overall timeout: generation streams for as long as it takes.
		// Per-request deadlines are handled by the caller's context.
		Transport: &http.Transport{
			Proxy: nil,
			DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
				d := net.Dialer{Timeout: 10 * time.Second}
				return d.DialContext(ctx, network, addr)
			},
		},
	}
}

// remoteServerUp reports whether a llama.cpp server answers at baseURL.
func remoteServerUp(baseURL string) bool {
	client := &http.Client{Timeout: 2 * time.Second}
	resp, err := client.Get(baseURL + "/health")
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// RemoteServedModel reports the model the reachable llama.cpp server is
// actually serving, or "" when no server answers or it won't say. This is the
// source of truth for "what will inference run on" when a server is in the
// loop: the server may be serving a different model than the largest one
// installed locally, so catalog selection must ask the server rather than
// guess from the installed dirs. Reads /props (model_path, falling back to
// model_alias), best-effort with a short timeout.
func RemoteServedModel() string {
	u := remoteBaseURL()
	if !remoteServerUp(u) {
		return ""
	}
	client := &http.Client{Timeout: 2 * time.Second}
	resp, err := client.Get(strings.TrimRight(u, "/") + "/props")
	if err != nil {
		return ""
	}
	defer resp.Body.Close()
	var p struct {
		ModelPath  string `json:"model_path"`
		ModelAlias string `json:"model_alias"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&p); err != nil {
		return ""
	}
	if p.ModelPath != "" {
		return p.ModelPath
	}
	return p.ModelAlias
}

// remoteBaseURL is the server URL RemoteServedModel and RemoteServerURL
// probe: SINTER_LLM_URL when set, else the default port.
func remoteBaseURL() string {
	if u := os.Getenv("SINTER_LLM_URL"); u != "" {
		return strings.TrimRight(u, "/")
	}
	return defaultRemoteURL
}

// RemoteServerURL reports the URL of the llama.cpp server remote inference
// would use ("" when no server is reachable and none would be started).
// Callers use it to tell "a server owns inference" from "no server".
func RemoteServerURL() string {
	if u := os.Getenv("SINTER_LLM_URL"); u != "" {
		return strings.TrimRight(u, "/")
	}
	if remoteServerUp(defaultRemoteURL) {
		return defaultRemoteURL
	}
	return ""
}

// swapMu serializes SwapServerModel: two concurrent swaps would race on
// pkill + relaunch and could leave the port unbound.
var swapMu sync.Mutex

// SwapServerModel stops the llama.cpp server at the remote URL and starts a
// new one serving model (a path or llm.sh short name) via the snap-x-llm
// launcher, waiting until it is healthy. It is the model-swap path for
// machines where a server owns inference: the server loads one model at a
// time, so switching models means restarting it.
//
// The launcher always serves the default port; a SINTER_LLM_URL pointing
// elsewhere is reported as un-swappable (that server's lifecycle belongs to
// whoever started it). model is passed to `llm.sh serve`, which resolves
// short names (lfm3, qwen36, …), plain basenames, and absolute paths alike.
func SwapServerModel(model string) error {
	if u := os.Getenv("SINTER_LLM_URL"); u != "" {
		return fmt.Errorf("SINTER_LLM_URL=%s is set: inference is pinned to that server; restart it with the model you want", u)
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return err
	}
	llmSh := filepath.Join(home, "dev/snap-x-llm/llm.sh")
	if _, err := os.Stat(llmSh); err != nil {
		return fmt.Errorf("snap-x-llm launcher not found at %s", llmSh)
	}

	swapMu.Lock()
	defer swapMu.Unlock()

	if remoteServerUp(defaultRemoteURL) {
		// Stop the running server. pkill -f matches the full command line;
		// the pattern names the launcher's exec'd llama-server plus its
		// port, specific enough to never catch unrelated processes. No
		// match (already dead) is not an error.
		stop := exec.Command("pkill", "-f", "llama-server .*--port 8399")
		_ = stop.Run()
		// Wait for the port to actually free before relaunching, so the
		// new server does not fail to bind.
		for i := 0; i < 30; i++ {
			if !remoteServerUp(defaultRemoteURL) {
				break
			}
			time.Sleep(500 * time.Millisecond)
		}
	}
	return startLlmShServe(llmSh, model)
}

// startLlmShServe launches `llm.sh serve <model>` detached and waits for the
// server to become healthy (same budget as startSnapxServer: 180s).
func startLlmShServe(llmSh, model string) error {
	log.Printf("llm: starting snap-x-llm server with %s (may take ~30s)...", model)
	cmd := exec.Command("bash", llmSh, "serve", model)
	cmd.Stdout = nil
	cmd.Stderr = nil
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("could not start snap-x-llm serve: %w", err)
	}
	go func() { _ = cmd.Wait() }()

	for i := 0; i < 90; i++ {
		if remoteServerUp(defaultRemoteURL) {
			log.Printf("llm: server is up serving %s", model)
			return nil
		}
		time.Sleep(2 * time.Second)
	}
	return fmt.Errorf("server did not become healthy within 180s after starting with %s", model)
}

// RemoteInferenceActive reports whether inference would be delegated to a
// llama.cpp server rather than run in-process. Catalog selection uses this:
// when a server does the work, the MLX unified-memory gate and the
// conservative RAM tiers (tuned for in-process Metal loading) do not apply,
// so the largest installed model becomes a fine default. It mirrors
// NewModel's delegation decision but does not start a server as a side
// effect — it only reports whether one is reachable or this hardware would
// use one.
func RemoteInferenceActive() bool {
	if os.Getenv("SINTER_NO_REMOTE") != "" {
		return false
	}
	if os.Getenv("SINTER_LLM_URL") != "" {
		return true
	}
	if remoteServerUp(defaultRemoteURL) {
		return true
	}
	return isSnapdragonXHardware()
}

// isSnapdragonXHardware reports whether we're on the Snapdragon X box
// (linux/arm64 with an Adreno/Turnip Vulkan device visible to llama.cpp).
func isSnapdragonXHardware() bool {
	if runtime.GOOS != "linux" || runtime.GOARCH != "arm64" {
		return false
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return false
	}
	vulkanServer := filepath.Join(home, "dev/llama.cpp/build-vulkan/bin/llama-server")
	if _, err := os.Stat(vulkanServer); err != nil {
		return false
	}
	out, err := exec.Command(vulkanServer, "--list-devices").Output()
	if err != nil {
		return false
	}
	s := string(out)
	return strings.Contains(s, "Adreno") || strings.Contains(s, "Vulkan0")
}

// startSnapxServer launches snap-x-llm's server in the background and waits
// for it to become healthy. Best-effort: returns an error if it can't be
// started within the deadline, in which case the caller falls back to the
// in-process backend.
func startSnapxServer() error {
	home, err := os.UserHomeDir()
	if err != nil {
		return err
	}
	llmSh := filepath.Join(home, "dev/snap-x-llm/llm.sh")
	if _, err := os.Stat(llmSh); err != nil {
		return fmt.Errorf("snap-x-llm launcher not found at %s", llmSh)
	}
	log.Printf("llm: starting snap-x-llm server (this loads the model, may take ~30s)...")
	cmd := exec.Command("bash", llmSh, "serve")
	cmd.Stdout = nil
	cmd.Stderr = nil
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("could not start snap-x-llm: %w", err)
	}
	go func() { _ = cmd.Wait() }()

	for i := 0; i < 90; i++ {
		if remoteServerUp(defaultRemoteURL) {
			log.Printf("llm: snap-x-llm server is up")
			return nil
		}
		time.Sleep(2 * time.Second)
	}
	return fmt.Errorf("snap-x-llm server did not become healthy within 180s")
}

// newModel returns a *Model wired to this remote client. The Model's
// in-process fields (backend, arch, stream, tokenizer) stay nil; the remote
// methods below short-circuit before touching them.
func (rc *remoteClient) newModel(modelDir string) *Model {
	m := &Model{remote: rc}
	m.cfg.ModelDir = modelDir
	m.cfg.Arch = "remote-llama.cpp"
	// Fill in the context length from the server so ContextLength/compaction
	// behave like a local model. Best-effort: leave the default cap if it
	// can't be read.
	if nctx := rc.propsNCTX(); nctx > 0 {
		m.cfg.MaxPosition = nctx
	}
	return m
}

type propsResponse struct {
	DefaultGenerationSettings struct {
		NCTX int `json:"n_ctx"`
	} `json:"default_generation_settings"`
	EOSToken string `json:"eos_token"`
	BOSToken string `json:"bos_token"`
}

func (rc *remoteClient) propsNCTX() int {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rc.baseURL+"/props", nil)
	if err != nil {
		return 0
	}
	resp, err := rc.http.Do(req)
	if err != nil {
		return 0
	}
	defer resp.Body.Close()
	var p propsResponse
	if err := json.NewDecoder(resp.Body).Decode(&p); err != nil {
		return 0
	}
	return p.DefaultGenerationSettings.NCTX
}

// stopTokenIDs resolves the server's generation-terminator token ID. The
// server reports its EOS token on /props; it is mapped to a token ID via
// /tokenize. The result is cached for the client's lifetime. An empty result
// means "filter nothing" — the native stop:true flag still ends the stream,
// so a resolution failure degrades to today's behavior rather than breaking
// generation.
//
// Only the EOS token is filtered. The native path's isStopToken stops on EOS
// and architecture-specific stop IDs, never on BOS — BOS marks the start of a
// sequence, not the end. Filtering BOS here would delete legitimate content
// (this server's bos_token is ",", which normal commas also tokenize to).
func (rc *remoteClient) stopTokenIDs() []int {
	rc.stopIDsOnce.Do(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, rc.baseURL+"/props", nil)
		if err != nil {
			return
		}
		resp, err := rc.http.Do(req)
		if err != nil {
			return
		}
		defer resp.Body.Close()
		var p propsResponse
		if err := json.NewDecoder(resp.Body).Decode(&p); err != nil {
			return
		}
		if p.EOSToken == "" {
			return
		}
		if id, ok := rc.encodeOne(p.EOSToken); ok {
			rc.stopIDs = append(rc.stopIDs, id)
		}
	})
	return rc.stopIDs
}

// encodeOne tokenizes a single string and returns its sole token ID, or
// ok=false when the server is unreachable or the string is not a single token
// (stop strings always are; anything else is not a safe terminator to filter).
func (rc *remoteClient) encodeOne(s string) (int, bool) {
	body, _ := json.Marshal(tokenizeRequest{Content: s})
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, rc.baseURL+"/tokenize", bytes.NewReader(body))
	if err != nil {
		return 0, false
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := rc.http.Do(req)
	if err != nil {
		return 0, false
	}
	defer resp.Body.Close()
	var tr tokenizeResponse
	if err := json.NewDecoder(resp.Body).Decode(&tr); err != nil {
		return 0, false
	}
	if len(tr.Tokens) != 1 {
		return 0, false
	}
	return tr.Tokens[0], true
}

// ---------------------------------------------------------------------------
// Generate: stream a raw completion from the server, honoring onToken(tokenID).
// ---------------------------------------------------------------------------

type completionRequest struct {
	Prompt          string   `json:"prompt"`
	NPredict        int      `json:"n_predict"`
	Temperature     float32  `json:"temperature"`
	TopP            float32  `json:"top_p"`
	TopK            int      `json:"top_k"`
	RepeatPenalty   float32  `json:"repeat_penalty"`
	RepeatLastN     int      `json:"repeat_last_n"`
	PresencePenalty float32  `json:"presence_penalty"`
	Stream          bool     `json:"stream"`
	CachePrompt     bool     `json:"cache_prompt"`
	IgnoreEOS       bool     `json:"ignore_eos"`
	Stop            []string `json:"stop,omitempty"`
}

type completionChunk struct {
	Content string             `json:"content"`
	Tokens  []int              `json:"tokens"`
	Stop    bool               `json:"stop"`
	Timings *completionTimings `json:"timings"`
}

type completionTimings struct {
	CacheN      int     `json:"cache_n"`
	PromptN     int     `json:"prompt_n"`
	PromptMs    float64 `json:"prompt_ms"`
	PredictedN  int     `json:"predicted_n"`
	PredictedMs float64 `json:"predicted_ms"`
}

// thinkState tracks the <think>…</think> block boundary across the SSE
// text chunks of one remote generation. The remote prompt opens the block
// with an unclosed "<think>" cue when thinking is on, so generation starts
// inside the trace and the model emits "</think>" when it is done
// reasoning; inBlock starts true then. hold keeps back a marker-sized tail so a marker
// split across chunks is still detected.
type thinkState struct {
	inBlock bool
	hold    string
}

// thinkFeed routes one SSE content chunk to the reasoning callback: text
// inside the thinking block goes to onReasoning, the answer text after
// </think> is dropped here (the token stream still carries every token;
// callers filter the display themselves). hold back a marker-sized tail
// so markers split across chunks are still seen.
func thinkFeed(onReasoning func(string), content string, st *thinkState) {
	st.hold += content
	for {
		if st.inBlock {
			i := strings.Index(st.hold, "</think>")
			if i >= 0 {
				if i > 0 {
					onReasoning(st.hold[:i])
				}
				st.hold = st.hold[i+len("</think>"):]
				st.inBlock = false
				continue
			}
			// No close yet: stream everything except a marker-sized tail.
			if len(st.hold) > len("</think>") {
				safe := len(st.hold) - len("</think>")
				onReasoning(st.hold[:safe])
				st.hold = st.hold[safe:]
			}
			return
		}
		// After the trace: an answer re-opening a block (rare) or plain
		// answer text — nothing to surface, but keep scanning for a
		// re-opened block so a second trace is not mislabeled as answer.
		if i := strings.Index(st.hold, "<think>"); i >= 0 {
			st.hold = st.hold[i+len("<think>"):]
			st.inBlock = true
			continue
		}
		st.hold = ""
		return
	}
}

// remoteGenerate streams a completion for prompt, calling onToken for each
// generated token ID. It mirrors (*Model).Generate's contract: returns when
// the model stops, maxTokens is reached, or ctx is cancelled.
func (rc *remoteClient) remoteGenerate(ctx context.Context, prompt string, genCfg GenerateConfig, onToken func(tokenID int)) error {
	if onToken == nil {
		onToken = func(int) {}
	}
	nPredict := genCfg.MaxTokens
	if nPredict <= 0 {
		nPredict = 512
	}
	// llama.cpp rejects repeat_penalty <= 0 ("must be finite and greater
	// than 0"); clamp a zero/invalid value to 1.0 (no penalty).
	repeatPenalty := genCfg.RepetitionPenalty
	if !(repeatPenalty > 0) {
		repeatPenalty = 1.0
	}
	reqBody := completionRequest{
		Prompt:        prompt,
		NPredict:      nPredict,
		Temperature:   genCfg.Temperature,
		TopP:          genCfg.TopP,
		TopK:          genCfg.TopK,
		RepeatPenalty: repeatPenalty,
		// The server's default window is 64 tokens; match the native one.
		RepeatLastN:     repetitionPenaltyWindowTokens,
		PresencePenalty: genCfg.PresencePenalty,
		Stream:          true,
		CachePrompt:     true,
		IgnoreEOS:       genCfg.IgnoreEOS,
	}
	body, err := json.Marshal(reqBody)
	if err != nil {
		return fmt.Errorf("llm: remote completion marshal: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, rc.baseURL+"/completion", bytes.NewReader(body))
	if err != nil {
		return fmt.Errorf("llm: remote completion request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := rc.http.Do(httpReq)
	if err != nil {
		return fmt.Errorf("llm: remote completion: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("llm: remote completion: status %d: %s", resp.StatusCode, strings.TrimSpace(string(b)))
	}

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	prefillStart := time.Now()
	var firstToken = true
	// Thinking-block boundary tracker for ReasoningFn (see thinkFeed).
	thinkSt := thinkState{inBlock: promptOpensThink(prompt)}
	// The SSE stream emits the EOS token as a regular token (stop:false);
	// the native path filters EOS unconditionally (shouldFilterToken returns
	// true for isStopToken before any IgnoreEOS check), so the remote path
	// must never surface it either. We simply drop any stop ID we see: the
	// terminator arrives as an empty stop:true chunk, and a held stop ID at
	// that point was the EOS. No mid-stream stop ID is legitimate content,
	// because stopSet holds only the EOS token (see stopTokenIDs).
	stopIDs := rc.stopTokenIDs()
	stopSet := make(map[int]bool, len(stopIDs))
	for _, id := range stopIDs {
		stopSet[id] = true
	}

	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			break
		}
		var chunk completionChunk
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			continue
		}
		if firstToken {
			rc.statsMu.Lock()
			rc.lastStats = GenerationStats{PromptMs: time.Since(prefillStart).Milliseconds()}
			rc.statsMu.Unlock()
			firstToken = false
		}
		if t := chunk.Timings; t != nil && chunk.Stop {
			rc.statsMu.Lock()
			rc.lastStats = GenerationStats{
				PromptTokens:    t.PromptN,
				CachedTokens:    t.CacheN,
				PromptMs:        int64(t.PromptMs),
				GeneratedTokens: t.PredictedN,
				DecodeMs:        int64(t.PredictedMs),
			}
			rc.statsMu.Unlock()
		}
		for _, id := range chunk.Tokens {
			if stopSet[id] {
				continue // EOS: never surfaced, matching the native contract
			}
			onToken(id)
		}
		// Surface the thinking trace to ReasoningFn. The remote path has no
		// tokenizer, so the block boundary is tracked on the server's text
		// chunks (chunk.Content) rather than token IDs. chunk.Content is the
		// concatenation of this chunk's token contents, so the boundary stays
		// aligned with the token stream onToken receives.
		if genCfg.ReasoningFn != nil && chunk.Content != "" {
			thinkFeed(genCfg.ReasoningFn, chunk.Content, &thinkSt)
		}
		if chunk.Stop {
			break
		}
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	if genCfg.ReasoningFn != nil {
		genCfg.ReasoningFn("") // end-of-generation marker (mirrors native path)
	}
	if err := scanner.Err(); err != nil && ctx.Err() == nil {
		return fmt.Errorf("llm: remote completion stream: %w", err)
	}
	return nil
}

func (rc *remoteClient) generationStats() GenerationStats {
	rc.statsMu.Lock()
	defer rc.statsMu.Unlock()
	return rc.lastStats
}

// ---------------------------------------------------------------------------
// Tokenizer bridge: the server owns the tokenizer; sinter proxies it.
// ---------------------------------------------------------------------------

type tokenizeRequest struct {
	Content string `json:"content"`
}
type tokenizeResponse struct {
	Tokens []int `json:"tokens"`
}

func (rc *remoteClient) remoteEncode(text string) []int {
	if text == "" {
		return nil
	}
	body, _ := json.Marshal(tokenizeRequest{Content: text})
	httpReq, err := http.NewRequestWithContext(context.Background(), http.MethodPost, rc.baseURL+"/tokenize", bytes.NewReader(body))
	if err != nil {
		return nil
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := rc.http.Do(httpReq)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	var tr tokenizeResponse
	if err := json.NewDecoder(resp.Body).Decode(&tr); err != nil {
		return nil
	}
	return tr.Tokens
}

type detokenizeRequest struct {
	Tokens []int `json:"tokens"`
}

func (rc *remoteClient) remoteDecode(ids []int) string {
	text, _ := rc.detokenize(ids)
	return text
}

// remoteDecodeToken decodes one token ID. A failed lookup is not cached,
// so a transient server error costs that token's text once rather than
// for the rest of the session.
func (rc *remoteClient) remoteDecodeToken(id int) string {
	if v, ok := rc.tokenText.Load(id); ok {
		return v.(string)
	}
	text, err := rc.detokenize([]int{id})
	if err != nil {
		return ""
	}
	rc.tokenText.Store(id, text)
	return text
}

func (rc *remoteClient) detokenize(ids []int) (string, error) {
	if len(ids) == 0 {
		return "", nil
	}
	body, err := json.Marshal(detokenizeRequest{Tokens: ids})
	if err != nil {
		return "", err
	}
	httpReq, err := http.NewRequestWithContext(context.Background(), http.MethodPost, rc.baseURL+"/detokenize", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := rc.http.Do(httpReq)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("llm: remote detokenize: status %d", resp.StatusCode)
	}
	var dr struct {
		Content string `json:"content"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&dr); err != nil {
		return "", err
	}
	return dr.Content, nil
}

// ---------------------------------------------------------------------------
// Model method overrides for the remote path. Each is called from the
// matching (*Model) method in model.go when m.remote != nil.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Chat rendering for the remote path.
//
// The remote Model has no local tokenizer. The server renders prompts with
// the loaded model's own chat template via /apply-template; sinter then
// feeds the result to the raw /completion endpoint. A server without that
// endpoint gets sinter's built-in Qwen rendering instead.
// ---------------------------------------------------------------------------

type applyTemplateMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type applyTemplateRequest struct {
	Messages            []applyTemplateMessage `json:"messages"`
	AddGenerationPrompt bool                   `json:"add_generation_prompt"`
	ChatTemplateKwargs  map[string]any         `json:"chat_template_kwargs"`
}

// renderChat renders messages for a raw completion. addGenerationPrompt
// appends the assistant cue; without it the result is the history alone,
// a prefix of the rendering with it.
func (rc *remoteClient) renderChat(messages []ChatMessage, addGenerationPrompt, enableThinking bool) string {
	if !rc.noServerTemplate.Load() {
		prompt, err := rc.applyTemplate(messages, addGenerationPrompt, enableThinking)
		if err == nil {
			return prompt
		}
		if errors.Is(err, errNoServerTemplate) {
			rc.noServerTemplate.Store(true)
			log.Printf("llm: server has no /apply-template; using sinter's built-in Qwen chat format")
		}
	}
	return remoteRenderChatBuiltin(messages, addGenerationPrompt, enableThinking)
}

var errNoServerTemplate = errors.New("llm: server has no /apply-template endpoint")

func (rc *remoteClient) applyTemplate(messages []ChatMessage, addGenerationPrompt, enableThinking bool) (string, error) {
	req := applyTemplateRequest{
		Messages:            make([]applyTemplateMessage, len(messages)),
		AddGenerationPrompt: addGenerationPrompt,
		ChatTemplateKwargs:  map[string]any{"enable_thinking": enableThinking},
	}
	for i, m := range messages {
		req.Messages[i] = applyTemplateMessage{Role: m.Role, Content: m.Content}
	}
	body, err := json.Marshal(req)
	if err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, rc.baseURL+"/apply-template", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := rc.http.Do(httpReq)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	switch {
	case resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusNotImplemented:
		return "", errNoServerTemplate
	case resp.StatusCode != http.StatusOK:
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return "", fmt.Errorf("llm: remote apply-template: status %d: %s", resp.StatusCode, strings.TrimSpace(string(b)))
	}
	var out struct {
		Prompt *string `json:"prompt"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return "", err
	}
	if out.Prompt == nil {
		return "", errNoServerTemplate
	}
	return *out.Prompt, nil
}

const remoteThinkOpenCue = "<|im_start|>assistant\n<think>\n"

// remoteRenderChatBuiltin is the Qwen chat format for servers that cannot
// render their own template. With thinking off it is the native Qwen
// rendering, which matches the reference template: history turns and the
// cue share the closed "<think>\n\n</think>\n\n" block, so a reply
// re-renders exactly as it was generated. With thinking on, history turns
// carry the compact "<think></think>" instead: after the newline form, the
// model tended to emit a stray leading "</think>" in later generations of
// a multi-step tool turn.
func remoteRenderChatBuiltin(messages []ChatMessage, addGenerationPrompt, enableThinking bool) string {
	if !enableThinking {
		qwen := &Tokenizer{}
		if addGenerationPrompt {
			return qwen.FormatChat(messages)
		}
		return qwen.FormatChatPrefix(messages)
	}
	var sb strings.Builder
	for _, msg := range messages {
		sb.WriteString("<|im_start|>")
		sb.WriteString(msg.Role)
		sb.WriteString("\n")
		if msg.Role == "assistant" {
			sb.WriteString("<think></think>")
		}
		sb.WriteString(msg.Content)
		sb.WriteString("<|im_end|>\n")
	}
	if addGenerationPrompt {
		sb.WriteString(remoteThinkOpenCue)
	}
	return sb.String()
}

// promptOpensThink reports whether prompt ends inside an open thinking
// block, so generation starts in the trace.
func promptOpensThink(prompt string) bool {
	return strings.HasSuffix(strings.TrimRight(prompt, " \n"), "<think>")
}

// LastPromptMsRemote is the remote implementation of LastPromptMs.
func (rc *remoteClient) LastPromptMsRemote() int64 { return rc.generationStats().PromptMs }

// ContextLengthRemote is the remote implementation of ContextLength.
func (rc *remoteClient) ContextLengthRemote(maxPosition int) int {
	const cap = 128_000
	if maxPosition <= 0 {
		return cap
	}
	if maxPosition < cap {
		return maxPosition
	}
	return cap
}
