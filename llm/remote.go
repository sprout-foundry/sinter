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
//   - GET  /props             n_ctx for ContextLength.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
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
	"time"
)

const defaultRemoteURL = "http://127.0.0.1:8399"

// remoteClient holds the connection details for a running llama.cpp server.
type remoteClient struct {
	baseURL string
	http    *http.Client
}

// detectRemoteClient reports whether inference should be delegated to a
// llama.cpp server. It returns nil when no server should be used.
//
// Resolution order:
//  1. SINTER_LLM_URL set -> always use it (explicit override).
//  2. A server already answering at SINTER_LLM_URL or the default :8399 ->
//     use it (the operator started snap-x-llm).
//  3. Snapdragon X hardware with a reachable snap-x-llm launcher -> start the
//     server and use it.
func detectRemoteClient() *remoteClient {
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

// RemoteInferenceActive reports whether inference would be delegated to a
// llama.cpp server rather than run in-process. Catalog selection uses this:
// when a server does the work, the MLX unified-memory gate and the
// conservative RAM tiers (tuned for in-process Metal loading) do not apply,
// so the largest installed model becomes a fine default. It mirrors
// NewModel's delegation decision but does not start a server as a side
// effect — it only reports whether one is reachable or this hardware would
// use one.
func RemoteInferenceActive() bool {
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

// ---------------------------------------------------------------------------
// Generate: stream a raw completion from the server, honoring onToken(tokenID).
// ---------------------------------------------------------------------------

type completionRequest struct {
	Prompt             string   `json:"prompt"`
	NPredict           int      `json:"n_predict"`
	Temperature        float32  `json:"temperature"`
	TopP               float32  `json:"top_p"`
	TopK               int      `json:"top_k"`
	RepeatPenalty      float32  `json:"repeat_penalty"`
	Stream             bool     `json:"stream"`
	CachePrompt        bool     `json:"cache_prompt"`
	IgnoreEOS          bool     `json:"ignore_eos"`
	Stop               []string `json:"stop,omitempty"`
}

type completionChunk struct {
	Content string `json:"content"`
	Tokens  []int  `json:"tokens"`
	Stop    bool   `json:"stop"`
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
		Stream:        true,
		CachePrompt:   true,
		IgnoreEOS:     genCfg.IgnoreEOS,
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
			rc.setLastPromptMs(time.Since(prefillStart))
			firstToken = false
		}
		for _, id := range chunk.Tokens {
			onToken(id)
		}
		if chunk.Stop {
			break
		}
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	if err := scanner.Err(); err != nil && ctx.Err() == nil {
		return fmt.Errorf("llm: remote completion stream: %w", err)
	}
	return nil
}

func (rc *remoteClient) setLastPromptMs(d time.Duration) {
	// Stored on the Model via a package-level hook to avoid a data race with
	// LastPromptMs; the remote path is single-conversation in practice.
	remoteLastPromptMs = d.Milliseconds()
}

// remoteLastPromptMs mirrors Model.lastPromptMs for the remote path.
var remoteLastPromptMs int64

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
	if len(ids) == 0 {
		return ""
	}
	body, _ := json.Marshal(detokenizeRequest{Tokens: ids})
	httpReq, err := http.NewRequestWithContext(context.Background(), http.MethodPost, rc.baseURL+"/detokenize", bytes.NewReader(body))
	if err != nil {
		return ""
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := rc.http.Do(httpReq)
	if err != nil {
		return ""
	}
	defer resp.Body.Close()
	var dr struct {
		Content string `json:"content"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&dr); err != nil {
		return ""
	}
	return dr.Content
}

// ---------------------------------------------------------------------------
// Model method overrides for the remote path. Each is called from the
// matching (*Model) method in model.go when m.remote != nil.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Chat rendering for the remote path.
//
// The remote Model has no local tokenizer, so FormatChat/FormatChatPrefix
// render messages to a prompt string here. sprout-local feeds this string to
// the server's raw /completion endpoint, which continues it. The rendering
// follows the Qwen chat format (the target model's family) so the server's
// continuation matches what it was trained on.
// ---------------------------------------------------------------------------

// remoteRenderChatBody renders the message history into the Qwen chat body,
// WITHOUT the trailing "generate now" cue. This is the true static prefix of
// the prompt, matching the native path's FormatChatPrefix contract (callers
// rely on FormatChatPrefix being a prefix of FormatChat).
func remoteRenderChatBody(messages []ChatMessage) string {
	var sb strings.Builder
	for _, msg := range messages {
		sb.WriteString("<|im_start|>")
		sb.WriteString(msg.Role)
		sb.WriteString("\n")
		if msg.Role == "assistant" {
			// Close the thinking block so the model answers directly rather
			// than opening a <think> the raw /completion endpoint won't cue.
			sb.WriteString("<think>\n\n</think>\n\n")
		}
		sb.WriteString(msg.Content)
		sb.WriteString("<|im_end|>\n")
	}
	return sb.String()
}

// remoteRenderChat renders the full prompt: the chat body plus the same
// generation cue the native Qwen path appends — a closed, empty <think>
// block, which tells the model to answer directly instead of opening a
// reasoning trace.
func remoteRenderChat(messages []ChatMessage) string {
	return remoteRenderChatBody(messages) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
}

// LastPromptMsRemote is the remote implementation of LastPromptMs.
func (rc *remoteClient) LastPromptMsRemote() int64 { return remoteLastPromptMs }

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
