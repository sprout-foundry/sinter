//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

// Tokenizer is a BPE tokenizer for Qwen3 models. It loads the HuggingFace
// tokenizer.json format (BPE merges + vocab).
type Tokenizer struct {
	vocab    map[string]int
	idToTok  map[int]string
	merges   []string
	encoder  *BPEDecoder
	bosID    int
	eosID    int
	padID    int
	spaceTok string
	// digitGroup enables the \p{N}{1,3} digit pre-split (MiniCPM5 /
	// Llama-3-style) instead of Qwen's single-digit split. Set at load from
	// the vocab shape — see LoadTokenizer. Exposed via DigitGroupEnabled.
	digitGroup bool
	// miniCPM5Stop marks a MiniCPM5 vocab: Model load adds </s> (id 1) as
	// an extra stop token — see LoadTokenizer and NewModel.
	miniCPM5Stop bool
	// inklingVocab marks an Inkling 2 vocab, whose thinking block is framed
	// <|content_thinking|>...<|end_message|> instead of <think>...</think>;
	// Model.initThinking maps the generic think filter onto that pair.
	inklingVocab bool
	// specialTokens maps every added token (atomic, not BPE-decomposed) to its
	// ID. HuggingFace registers all added_tokens as single units regardless of
	// the Special flag — <think>/</think> are added but not Special, and must
	// still encode atomically or the model never sees the thinking boundary.
	specialTokens map[string]int
	// sentencePiece marks a raw-Unicode vocab (Gemma-style: ▁ U+2581 spaces,
	// standalone \n tokens, <0xXX> byte fallback) as opposed to a byte-level
	// vocab (Qwen/GPT-2: every byte remapped into U+0100+ codepoints). The
	// two families need different decode paths: running a raw-Unicode token
	// through the byte-level decoder corrupts it (é U+00E9 → byte 0xE9, č
	// U+010D → byte 0x0D — mojibake in every accented word).
	sentencePiece bool
	// nfcNormalize marks a tokenizer whose HF pre_tokenizer pipeline runs a
	// Unicode NFC normalizer before the split regex (Qwen3.8-style
	// tokenizer.json: "normalizer": {"type": "NFC"}). Encoding normalizes
	// input first so pre-tokens match the vocab the model was trained on.
	nfcNormalize bool
	// marksPreserveThinking is the chat-template family marker: the reference
	// template renders history assistant turns as
	// "<think>\n" + reasoning_content + "\n</think>\n\n" + content
	// (preserved thinking) instead of the closed empty block, and the
	// generation cue is an OPEN <think>\n (thinking on by default). Detected
	// from the sibling tokenizer_config.json's pretokenize_regex — the 3.8
	// regex drops \p{M} from the letter classes (3.5: [\p{L}\p{M}]+, 3.8:
	// \p{L}+). See LoadTokenizer.
	marksPreserveThinking bool
	// qwen4Template marks Qwen4's chat template: a mandatory reasoning-effort
	// system line, and a <think> cue without the newlines of the 3.5 and 3.8
	// cues. Detected from chat_template.jinja's effort-line wording, which
	// also carries preserve_thinking, so it is checked first. See
	// detectQwen4Template.
	qwen4Template bool

	encodeInit     sync.Once
	specialByFirst [256][]string
	words          wordCache
}

// BPEDecoder handles the BPE merge ranking
type BPEDecoder struct {
	ranks map[string]int
}

// LoadTokenizer loads a Qwen3 tokenizer from a HuggingFace tokenizer.json file.
func LoadTokenizer(path string) (*Tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read tokenizer.json: %w", err)
	}

	var raw hfTokenizer
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse tokenizer.json: %w", err)
	}

	tok := &Tokenizer{
		vocab:   make(map[string]int),
		idToTok: make(map[int]string),
	}

	// Build vocab from model.vocab
	for word, id := range raw.Model.Vocab {
		tok.vocab[word] = id
		tok.idToTok[id] = word
	}

	// Register added tokens as atomic units. HF treats every added_tokens
	// entry as a single token during encoding regardless of Special — Qwen3.5
	// ships <think>/</think> with Special=false and they must still encode
	// atomically or the thinking boundary is invisible to the model.
	tok.specialTokens = make(map[string]int, len(raw.AddedTokens))
	for _, at := range raw.AddedTokens {
		tok.vocab[at.Content] = at.ID
		tok.idToTok[at.ID] = at.Content
		tok.specialTokens[at.Content] = at.ID
	}

	// Build merge ranks. Merges are stored as flat "left right" strings
	// (modern HF) or joined pairs (legacy, converted in UnmarshalJSON).
	tok.encoder = &BPEDecoder{ranks: make(map[string]int)}
	for i, merge := range raw.Model.Merges {
		// A rank key is the concatenation of the two merge pieces with no
		// separator. The flat form joins them with a single space; the
		// legacy UnmarshalJSON already joined pairs with no space.
		joined := merge
		if parts := strings.SplitN(merge, " ", 2); len(parts) == 2 {
			joined = parts[0] + parts[1]
		}
		tok.encoder.ranks[joined] = i
	}

	// Find special tokens. Both token families terminate generation with a
	// chat-boundary token; cover each family's names so the fallback below
	// never fires for a known vocabulary.
	for _, at := range raw.AddedTokens {
		switch at.Content {
		case "<|endoftext|>":
			tok.bosID = at.ID
		case "<|im_end|>", "<eos>", "<|end|>", "<|content_model_end_sampling|>":
			tok.eosID = at.ID
		}
	}

	// Gemma/SentencePiece detection: the vocab carries standalone tokens for
	// "▁" and "\n" (SentencePiece markers) while byte-level vocabularies
	// never do — the space/newline bytes are remapped to Ġ/Ċ there. This
	// picks the decode path (see Decode) and byte-fallback encoding.
	if _, hasBar := tok.vocab["▁"]; hasBar {
		if _, hasNewline := tok.vocab["\n"]; hasNewline {
			tok.sentencePiece = true
		}
	}

	// Digit-split mode: some byte-level BPE vocabularies (MiniCPM5, and
	// recent Llama-3-family exports) pre-split digit runs into groups of
	// at most 3 (`\p{N}{1,3}`) before the main regex; Qwen uses single
	// digits (`\p{N}`). Detect from the vocab: a 2-3 digit merged token
	// ("123" as one vocab entry) can only be reachable under the grouped
	// split, since the single-digit regex never feeds multi-digit pre-tokens.
	tok.digitGroup = vocabHasMultiDigitToken(tok.vocab)

	// MiniCPM5: </s> (id 1) is a hard stop in addition to the chat
	// terminator <|im_end|> — the model emits both when it ends a turn
	// (observed: "```</s></s>" on greedy runs).
	if tok.isMiniCPM5() {
		tok.miniCPM5Stop = true
	}

	// Inkling 2: the reference template closes every message with
	// <|end_message|>, and generation stops on <|content_model_end_sampling|>
	// (config.json eos_token_id). The model also emits <|end_message|> when
	// it ends a turn, and the template's own history rendering keeps it, so
	// leaving it out of the stop set would run the turn into the next
	// <|message_user|> header. Detected from the vocab, not the wrapper.
	if tok.isInkling() {
		tok.inklingVocab = true
	}

	// Qwen3.8-style tokenizer detection. Two independent markers, both read
	// from the tokenizer.json itself plus its sibling chat_template.jinja:
	//   - NFC: "normalizer": {"type": "NFC"} in tokenizer.json (3.5 has no
	//     normalizer). Applied before the split regex at encode time.
	//   - preserve-thinking template family: the reference chat template
	//     (shipped as chat_template.jinja in mlx-community conversions and
	//     inline in tokenizer_config.json in official repos) carries the
	//     preserve_thinking kwarg. NOTE: the pretokenize_regex is NOT a
	//     reliable family marker — mlx-community 4-bit conversions of
	//     Qwen3.8 keep the 3.5-shaped regex — but the chat template is the
	//     actual behavior being detected.
	tok.nfcNormalize = raw.NormalizerType == "NFC"
	tplPath := filepath.Join(filepath.Dir(path), "chat_template.jinja")
	tok.qwen4Template = detectQwen4Template(tplPath)
	if !tok.qwen4Template {
		tok.marksPreserveThinking = detectPreserveThinkingTemplate(tplPath)
	}

	// Fallbacks
	if tok.bosID == 0 {
		tok.bosID = -1 // no BOS
	}
	if tok.eosID == 0 {
		if tok.sentencePiece {
			tok.eosID = 1 // <eos> — Gemma's canonical EOS id
		} else {
			tok.eosID = 151645 // Qwen3 default
		}
	}

	// A 0 fallback is indistinguishable from "not found" above when the
	// vocab legitimately maps the token to id 0 (<pad> on Gemma). Resolve
	// by direct vocab lookup in that case.
	if tok.eosID == 0 {
		if id, ok := tok.vocab["<eos>"]; ok {
			tok.eosID = id
		}
	}

	tok.spaceTok = "Ġ" // The BPE space marker used by GPT-2/Qwen tokenizers

	return tok, nil
}

// detectPreserveThinkingTemplate reads a chat_template.jinja file and
// reports whether it carries the preserve-thinking family markers
// (Qwen3.8's reference template: preserve_thinking kwarg + an open
// <think>\n generation cue). ok=false when the file is missing or lacks
// the markers (unknown → conservative default, 3.5-style template).
func detectPreserveThinkingTemplate(tplPath string) bool {
	data, err := os.ReadFile(tplPath)
	if err != nil {
		return false
	}
	tpl := string(data)
	return strings.Contains(tpl, "preserve_thinking") &&
		strings.Contains(tpl, "<think>")
}

// Encode converts a text string to a sequence of token IDs using BPE.
// Special tokens (e.g. <|im_start|>, <|im_end|>) are recognized as single units.
func (t *Tokenizer) Encode(text string) []int {
	if len(text) == 0 {
		return nil
	}
	if t.nfcNormalize {
		text = nfcNormalize(text)
	}
	t.encodeInit.Do(t.indexSpecialTokens)

	// One left-to-right pass: the first position where a special token
	// starts splits the text, the longest token winning at that position.
	var tokenIDs []int
	start := 0
	for i := 0; i < len(text); i++ {
		for _, tok := range t.specialByFirst[text[i]] {
			if strings.HasPrefix(text[i:], tok) {
				if i > start {
					tokenIDs = append(tokenIDs, t.encodeBPE(text[start:i])...)
				}
				tokenIDs = append(tokenIDs, t.specialTokens[tok])
				i += len(tok) - 1
				start = i + 1
				break
			}
		}
	}
	if start < len(text) {
		tokenIDs = append(tokenIDs, t.encodeBPE(text[start:])...)
	}
	return tokenIDs
}

// indexSpecialTokens buckets the special tokens by first byte, longest first.
func (t *Tokenizer) indexSpecialTokens() {
	for tok := range t.specialTokens {
		if tok != "" {
			t.specialByFirst[tok[0]] = append(t.specialByFirst[tok[0]], tok)
		}
	}
	for i := range t.specialByFirst {
		sort.Slice(t.specialByFirst[i], func(a, b int) bool {
			return len(t.specialByFirst[i][a]) > len(t.specialByFirst[i][b])
		})
	}
}

// encodeBPE applies BPE to regular (non-special) text.
func (t *Tokenizer) encodeBPE(text string) []int {
	// Gemma/SentencePiece: ▁ space markers and standalone \n tokens (same
	// predicate Decode uses — keep encode/decode routing identical).
	if t.sentencePiece {
		return t.encodeGemma(text)
	}
	// Qwen/GPT-2 byte-level: split via the HF pre-tokenizer regex (which
	// keeps newline runs standalone — see qwen_pretok.go) and byte-encode
	// each segment before BPE. digitGroup vocabularies (MiniCPM5,
	// Llama-3-style) pre-split digit runs into groups of up to 3 digits.
	words := qwenPreTokenizeMode(text, t.digitGroup)
	var tokenIDs []int
	for _, word := range words {
		tokenIDs = append(tokenIDs, t.words.lookup(word, t.bpeWordIDs)...)
	}
	return tokenIDs
}

// encodeBPEUncached is encodeBPE without the word cache.
func (t *Tokenizer) encodeBPEUncached(text string) []int {
	if t.sentencePiece {
		return t.encodeGemma(text)
	}
	var tokenIDs []int
	for _, word := range qwenPreTokenizeMode(text, t.digitGroup) {
		tokenIDs = append(tokenIDs, t.bpeWordIDs(word)...)
	}
	return tokenIDs
}

func (t *Tokenizer) bpeWordIDs(word string) []int {
	var ids []int
	for _, tokStr := range t.bpe(word) {
		if id, ok := t.vocab[tokStr]; ok {
			ids = append(ids, id)
		}
	}
	return ids
}

// wordCache memoizes BPE results per pre-tokenized word. Agent prompts
// re-encode the same system prompt, tool schemas and history every turn, so
// nearly every word is a hit after the first encode.
type wordCache struct {
	mu sync.RWMutex
	m  map[string][]int
}

const wordCacheMax = 1 << 16

func (c *wordCache) lookup(word string, encode func(string) []int) []int {
	c.mu.RLock()
	ids, ok := c.m[word]
	c.mu.RUnlock()
	if ok {
		return ids
	}
	ids = encode(word)
	c.mu.Lock()
	if c.m == nil || len(c.m) >= wordCacheMax {
		c.m = make(map[string][]int, 1024)
	}
	c.m[word] = ids
	c.mu.Unlock()
	return ids
}

// encodeGemma handles Gemma/SentencePiece-style tokenization where spaces
// are replaced with ▁ (U+2581) and \n is a standalone token.
func (t *Tokenizer) encodeGemma(text string) []int {
	var tokenIDs []int
	for _, r := range text {
		var bpeWord string
		if r == '\n' {
			bpeWord = "\n"
		} else if r == ' ' {
			bpeWord = "▁"
		} else {
			bpeWord = string(r)
		}
		// Try direct vocab lookup first
		if id, ok := t.vocab[bpeWord]; ok {
			tokenIDs = append(tokenIDs, id)
			continue
		}
		// Byte fallback: out-of-vocab runes become their UTF-8 bytes as
		// <0xXX> tokens. Skipping them (the old behavior) silently deletes
		// content — every character this vocab never merges (box-drawing,
		// rare scripts) vanished from the prompt the model saw.
		if bytes := []byte(string(r)); t.allBytesInVocab(bytes) {
			for _, by := range bytes {
				tokenIDs = append(tokenIDs, t.vocab[fmt.Sprintf("<0x%02X>", by)])
			}
			continue
		}
		// BPE merge
		tokens := t.bpe(bpeWord)
		for _, tokStr := range tokens {
			if id, ok := t.vocab[tokStr]; ok {
				tokenIDs = append(tokenIDs, id)
			}
		}
	}
	// Post-process: merge consecutive BPE tokens that form multi-char vocab entries
	// This handles cases like ▁i▁s needing to be one token
	return t.mergeGemmaTokens(tokenIDs)
}

// allBytesInVocab reports whether every byte has a <0xXX> fallback token,
// so the caller can emit a byte-fallback sequence for the whole rune.
func (t *Tokenizer) allBytesInVocab(bs []byte) bool {
	for _, by := range bs {
		if _, ok := t.vocab[fmt.Sprintf("<0x%02X>", by)]; !ok {
			return false
		}
	}
	return true
}

// mergeGemmaTokens applies a second pass of BPE merging on the tokenized
// output for Gemma's SentencePiece-style merges. Byte-fallback tokens
// (<0xXX>) act as barriers: HF's byte_fallback emits them as final tokens
// that never participate in merges, so re-joining them into the mergeable
// string (the naive approach) lets BPE eat their literal "<0xE2>" text and
// produces character soup. Each run between barriers is merged
// independently, with the barrier tokens passed through in place.
func (t *Tokenizer) mergeGemmaTokens(ids []int) []int {
	if len(ids) < 2 {
		return ids
	}
	isFallback := func(id int) bool {
		s, ok := t.idToTok[id]
		return ok && strings.HasPrefix(s, "<0x") && len(s) == 6 && s[5] == '>'
	}
	var result []int
	run := make([]string, 0, len(ids))
	flush := func() {
		if len(run) < 2 {
			for _, s := range run {
				if id, ok := t.vocab[s]; ok {
					result = append(result, id)
				}
			}
			run = run[:0]
			return
		}
		for _, tokStr := range t.bpe(strings.Join(run, "")) {
			if id, ok := t.vocab[tokStr]; ok {
				result = append(result, id)
			}
		}
		run = run[:0]
	}
	for _, id := range ids {
		if isFallback(id) {
			flush()
			result = append(result, id)
			continue
		}
		if s, ok := t.idToTok[id]; ok {
			run = append(run, s)
		}
	}
	flush()
	if len(result) == 0 {
		return ids // fallback
	}
	return result
}

// Decode converts token IDs back to text.
func (t *Tokenizer) Decode(ids []int) string {
	var sb strings.Builder
	var pending []byte // accumulating <0xXX> byte-fallback run
	flushPending := func() {
		if len(pending) > 0 {
			sb.Write(pending) // raw bytes: valid UTF-8 when encode produced them
			pending = pending[:0]
		}
	}
	for _, id := range ids {
		tok, ok := t.idToTok[id]
		if !ok {
			flushPending()
			continue
		}
		if t.sentencePiece {
			// Gemma/SentencePiece: tokens are raw Unicode. ▁ is the space
			// marker; <0xXX> tokens are byte-fallback and must be joined
			// with their neighbors before interpreting as UTF-8. Running
			// raw-Unicode tokens through the GPT-2 byte-level decoder
			// corrupts them (é is the literal rune U+00E9 in this vocab,
			// not byte 0xE9 remapped).
			if b, isFB := byteFallbackToken(tok); isFB {
				pending = append(pending, b)
				continue
			}
			flushPending()
			sb.WriteString(decodeSentencePiece(tok))
			continue
		}
		flushPending()
		// Convert BPE space-encoding back to regular spaces
		decoded := fromBPESpace(tok)
		sb.WriteString(decoded)
	}
	flushPending()
	return sb.String()
}

// byteFallbackToken reports whether tok is a <0xNN> byte-fallback token and
// its byte value.
func byteFallbackToken(tok string) (byte, bool) {
	if len(tok) != 6 || !strings.HasPrefix(tok, "<0x") || tok[5] != '>' {
		return 0, false
	}
	return hexByte(tok[3:5])
}

// decodeSentencePiece decodes one Gemma-style token: ▁ → space, anything
// else verbatim (byte-fallback <0xNN> tokens are handled by Decode).
func decodeSentencePiece(tok string) string {
	if !strings.Contains(tok, "▁") {
		return tok
	}
	return strings.ReplaceAll(tok, "▁", " ")
}

// hexByte parses two lowercase hex digits ("e2") into a byte.
func hexByte(s string) (byte, bool) {
	var b byte
	for i := 0; i < 2; i++ {
		c := s[i]
		switch {
		case c >= '0' && c <= '9':
			b = b<<4 | (c - '0')
		case c >= 'a' && c <= 'f':
			b = b<<4 | (c - 'a' + 10)
		case c >= 'A' && c <= 'F':
			b = b<<4 | (c - 'A' + 10)
		default:
			return 0, false
		}
	}
	return b, true
}

// bpe applies the BPE algorithm to a word, returning the subword tokens.
func (t *Tokenizer) bpe(word string) []string {
	if len(word) == 0 {
		return nil
	}

	// Quick check: if the whole word is in vocab, return it
	if _, ok := t.vocab[word]; ok {
		return []string{word}
	}

	// Split into characters
	symbols := []rune(word)
	if len(symbols) <= 1 {
		return []string{word}
	}

	// BPE merge loop
	pairs := getAllPairs(symbols)
	for len(symbols) > 1 {
		// Find the best pair (lowest rank)
		bestPair := ""
		bestRank := -1
		for _, pair := range pairs {
			rank, ok := t.encoder.ranks[string(pair)]
			if ok && (bestRank == -1 || rank < bestRank) {
				bestRank = rank
				bestPair = string(pair)
			}
		}

		if bestRank == -1 {
			break
		}

		// Merge all occurrences of bestPair
		newSymbols := []rune{}
		i := 0
		bestPairRunes := []rune(bestPair)
		for i < len(symbols) {
			if i < len(symbols)-1 && symbols[i] == bestPairRunes[0] && symbols[i+1] == bestPairRunes[1] {
				// Merge: keep first rune, the merged token is handled by
				// treating consecutive runes as a string
				newSymbols = append(newSymbols, 0) // placeholder for merged
				// Replace with a unique rune for the merged token
				// We need a different approach: work with strings
				break
			}
			newSymbols = append(newSymbols, symbols[i])
			i++
		}
		if i < len(symbols) {
			// Did the break above — fall back to string-based merge
			return t.bpeStringMerge(word)
		}
		symbols = newSymbols
		pairs = getAllPairs(symbols)
	}

	// Convert symbols back to strings
	result := make([]string, len(symbols))
	for i, s := range symbols {
		result[i] = string(s)
	}
	return result
}

// bpeStringMerge does the BPE merge using string symbols instead of runes.
// This handles multi-character merge tokens correctly.
func (t *Tokenizer) bpeStringMerge(word string) []string {
	symbols := []string{}
	for _, r := range word {
		symbols = append(symbols, string(r))
	}

	for len(symbols) > 1 {
		bestPair := ""
		bestRank := -1
		for i := 0; i < len(symbols)-1; i++ {
			pair := symbols[i] + symbols[i+1]
			rank, ok := t.encoder.ranks[pair]
			if ok && (bestRank == -1 || rank < bestRank) {
				bestRank = rank
				bestPair = pair
			}
		}

		if bestRank == -1 {
			break
		}

		newSymbols := []string{}
		i := 0
		for i < len(symbols) {
			if i < len(symbols)-1 && symbols[i]+symbols[i+1] == bestPair {
				newSymbols = append(newSymbols, bestPair)
				i += 2
			} else {
				newSymbols = append(newSymbols, symbols[i])
				i++
			}
		}
		symbols = newSymbols
	}

	return symbols
}

// getAllPairs returns all adjacent symbol pairs.
func getAllPairs(symbols []rune) []string {
	pairs := make([]string, 0, len(symbols)-1)
	for i := 0; i < len(symbols)-1; i++ {
		pairs = append(pairs, string(symbols[i])+string(symbols[i+1]))
	}
	return pairs
}

// fromBPESpace converts BPE space-encoding back to regular text.
// Handles both SentencePiece-style (▁) and GPT-2 byte-level encoding.
func fromBPESpace(token string) string {
	s := strings.ReplaceAll(token, "▁", " ") // Gemma SentencePiece space
	// GPT-2/Qwen byte-level: bytes < 33 or > 126 are mapped to chars >= U+0100.
	return decodeByteLevel(s)
}

// decodeByteLevel reverses the GPT-2 byte-level pre-tokenizer mapping using
// the same byteEncoder table the encode path uses (see qwen_pretok.go).
func decodeByteLevel(s string) string {
	var sb strings.Builder
	sb.Grow(len(s))
	for _, r := range s {
		if b, ok := qwenByteDecoder[r]; ok {
			sb.WriteByte(b)
			continue
		}
		sb.WriteRune(r)
	}
	return sb.String()
}

// HuggingFace tokenizer.json structures
type hfTokenizer struct {
	Model       hfModel        `json:"model"`
	AddedTokens []hfAddedToken `json:"added_tokens"`
	// NormalizerType captures the "type" of the pre-tokenization normalizer
	// section ("NFC" on Qwen3.8-family exports; absent on 3.5). Nesting is
	// flattened via the raw map so a Sequence normalizer's inner types don't
	// matter — only the top-level marker is needed.
	NormalizerType string `json:"-"`
}

func (h *hfTokenizer) UnmarshalJSON(data []byte) error {
	// A normalizer section: either {"type": "NFC"} or
	// {"type": "Sequence", "normalizers": [...]} — capture only a
	// top-level NFC marker.
	var raw struct {
		Model       hfModel          `json:"model"`
		AddedTokens []hfAddedToken   `json:"added_tokens"`
		Normalizer  *json.RawMessage `json:"normalizer"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	h.Model = raw.Model
	h.AddedTokens = raw.AddedTokens
	if raw.Normalizer != nil {
		var norm struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(*raw.Normalizer, &norm) == nil {
			h.NormalizerType = norm.Type
		}
	}
	return nil
}

type hfModel struct {
	Type   string         `json:"type"`
	Vocab  map[string]int `json:"vocab"`
	Merges []string       `json:"merges"`
}

// UnmarshalJSON accepts both the legacy tokenizer format (merges as
// [][]string, each pair split later) and the modern flat format (merges as
// []string like "Ġ Ġ"). Raw-HF Qwen3.5 exports ship the flat form.
func (m *hfModel) UnmarshalJSON(data []byte) error {
	var flat struct {
		Type   string         `json:"type"`
		Vocab  map[string]int `json:"vocab"`
		Merges []string       `json:"merges"`
	}
	if err := json.Unmarshal(data, &flat); err == nil && len(flat.Merges) > 0 {
		m.Type = flat.Type
		m.Vocab = flat.Vocab
		m.Merges = flat.Merges
		return nil
	}
	var legacy struct {
		Type   string         `json:"type"`
		Vocab  map[string]int `json:"vocab"`
		Merges [][]string     `json:"merges"`
	}
	if err := json.Unmarshal(data, &legacy); err != nil {
		return err
	}
	m.Type = legacy.Type
	m.Vocab = legacy.Vocab
	for _, pair := range legacy.Merges {
		if len(pair) == 2 {
			m.Merges = append(m.Merges, pair[0]+pair[1])
		}
	}
	return nil
}

type hfAddedToken struct {
	ID      int    `json:"id"`
	Content string `json:"content"`
	Special bool   `json:"special"`
}

// FormatChat applies the Qwen3 chat template to messages.
//
// Qwen3.5's reference template closes the think block when thinking is
// disabled: <think>\n\n</think>\n\n. That tells the model to answer directly
// instead of burning context on a reasoning essay — the right default for
// small local models (keeps them cogent and within the context budget). If
// a model emits a thinking block anyway, the generation loop still strips it
// via shouldFilterToken. Models without thinking tokens (plain qwen3) ignore
// the marker harmlessly.
func (t *Tokenizer) FormatChat(messages []ChatMessage) string {
	// Inkling 2 frames messages with its own role/content tokens.
	if t.isInkling() {
		return t.formatInklingChat(messages)
	}
	if t.isLFM3() {
		return t.formatLFM3Chat(messages, false)
	}
	// LFM2 uses its own chat format with BOS and <think> markers
	if _, isLFM2 := t.vocab["<|im_start|>"]; isLFM2 && t.bosID > 0 && t.specialTokens["<|startoftext|>"] > 0 {
		return t.formatLFM2Chat(messages)
	}
	// Gemma uses a different chat format than Qwen
	if _, isGemma := t.vocab["<|turn>"]; isGemma {
		return t.formatGemmaChat(messages)
	}
	// MiniCPM5 shares the <|im_start|>/<|im_end|> wrapper but its reference
	// template appends a bare newline after the assistant cue, not an empty
	// think block (see Model.FormatChatForModel).
	if t.isMiniCPM5() {
		return t.formatMiniCPM5Chat(messages)
	}
	if t.qwen4Template {
		return t.formatQwen4Chat(messages, nil, true)
	}
	if t.marksPreserveThinking {
		// Qwen3.8 family: thinking on by default (open <think>\n cue),
		// reasoning traces preserved in history.
		return t.formatPreserveThinkingChat(messages, true)
	}
	return t.formatQwenChat(messages)
}

// isMiniCPM5 reports whether this vocab is MiniCPM5's: a byte-level BPE with
// the <|im_start|>/<|im_end|> chat markers (like Qwen) plus MiniCPM5's
// distinctive /think //no_think control tokens.
func (t *Tokenizer) isMiniCPM5() bool {
	if t.sentencePiece {
		return false
	}
	if _, ok := t.vocab["<|im_start|>"]; !ok {
		return false
	}
	_, hasThink := t.specialTokens["/think"]
	_, hasNoThink := t.specialTokens["/no_think"]
	return hasThink && hasNoThink
}

// formatMiniCPM5Chat renders MiniCPM5's chat format: <|im_start|>role\n…<|im_end|>
// per message, assistant turns carrying an empty <think>\n\n</think>\n\n
// block in history (matching the reference template), and the generation
// cue being <|im_start|>assistant\n plus one extra newline.
//
// The extra newline matters: HF's pre-tokenizer merges a multi-newline tail
// into one Ċ-run token (assistant\n\n → 'assistant' + 'ĊĊ'), and the model
// is trained on that framing. A single trailing 'Ċ' reads as "turn over" —
// the model answers with <|im_end|> and generation stops immediately —
// while the 'ĊĊ' run reads as "start of the assistant body" and it answers.
func (t *Tokenizer) formatMiniCPM5Chat(messages []ChatMessage) string {
	return t.formatMiniCPM5Body(messages) + "<|im_start|>assistant\n\n\n"
}

func (t *Tokenizer) formatMiniCPM5Body(messages []ChatMessage) string {
	var sb strings.Builder
	for _, msg := range messages {
		sb.WriteString("<|im_start|>")
		sb.WriteString(msg.Role)
		sb.WriteString("\n")
		if msg.Role == "assistant" {
			sb.WriteString("<think>\n\n</think>\n\n")
		}
		sb.WriteString(msg.Content)
		sb.WriteString("<|im_end|>\n")
	}
	return sb.String()
}

// FormatChatPrefix renders messages the same way FormatChat does, but
// without the trailing "generate now" cue. Because every architecture's
// chat template appends one message at a time, the result is guaranteed to
// be an exact prefix of FormatChat(longerMessages) for any longerMessages
// sharing this leading sequence. Used to pre-warm a KV cache slot for
// content (system prompt + tool definitions) shared by many otherwise-
// unrelated conversations — see Model.WarmSystemPrefix.
func (t *Tokenizer) FormatChatPrefix(messages []ChatMessage) string {
	if t.isInkling() {
		return t.formatInklingBody(messages, "")
	}
	if t.isLFM3() {
		return "<|startoftext|>" + t.formatLFM3Body(messages)
	}
	if _, isLFM2 := t.vocab["<|im_start|>"]; isLFM2 && t.bosID > 0 && t.specialTokens["<|startoftext|>"] > 0 {
		return "<|startoftext|>" + t.formatLFM2Body(messages)
	}
	if _, isGemma := t.vocab["<|turn>"]; isGemma {
		return t.formatGemmaBody(messages)
	}
	if t.isMiniCPM5() {
		return t.formatMiniCPM5Body(messages)
	}
	if t.qwen4Template {
		return t.formatQwen4Prefix(messages, nil, true)
	}
	if t.marksPreserveThinking {
		return t.formatPreserveThinkingBody(messages)
	}
	return t.formatQwenBody(messages)
}

// FormatChatWithTools renders the conversation with a tool declaration.
// toolDeclare is the architecture's rendered tool block ("" for none);
// only the inkling template consumes it, other architectures ignore it.
func (t *Tokenizer) FormatChatWithTools(messages []ChatMessage, toolDeclare string) string {
	if t.isInkling() {
		return t.formatInklingBody(messages, toolDeclare) + "<|message_model|><|content_thinking|>"
	}
	return t.FormatChat(messages)
}

// snapshotHoldback returns how many trailing prompt tokens will not survive
// into the next turn's rendering of this conversation, so the prefix cache
// must snapshot before them. Inkling's generation cue opens a model turn and
// a reasoning block (<|message_model|><|content_thinking|>), but the template
// renders a following turn with its own message header instead, so a snapshot
// that includes either cue token is never a prefix of the next turn's prompt.
func (t *Tokenizer) snapshotHoldback(ids []int) int {
	if !t.inklingVocab || len(ids) < 2 {
		return 0
	}
	thinking, model := t.IDOf("<|content_thinking|>"), t.IDOf("<|message_model|>")
	if ids[len(ids)-1] == thinking && ids[len(ids)-2] == model {
		return 2
	}
	return 0
}

// isInkling reports whether this vocab is Inkling 2's: the message/content
// framing tokens (<|message_user|>, <|content_text|>, <|end_message|>) that
// no other family in this package uses.
func (t *Tokenizer) isInkling() bool {
	_, hasUser := t.specialTokens["<|message_user|>"]
	_, hasEnd := t.specialTokens["<|end_message|>"]
	return hasUser && hasEnd
}

// formatInklingChat renders Inkling 2's chat format and the generation cue.
// Each message is <|message_ROLE|><|content_text|>body<|end_message|>. The
// reference template (chat_template.jinja) prepends a thinking-effort system
// message before the first non-system turn and closes assistant turns with
// <|content_model_end_sampling|>; the effort level is the template's default
// (0.9), which is also the effort the generation cue's plain thinking block
// implies. The cue opens the thinking block: the model writes its reasoning,
// then closes it and writes its answer.
func (t *Tokenizer) formatInklingChat(messages []ChatMessage) string {
	return t.formatInklingBody(messages, "") + "<|message_model|><|content_thinking|>"
}

// formatInklingBody renders the conversation without the generation cue,
// matching chat_template.jinja: the thinking-effort system message goes
// before the first non-system turn (or at the end when every message is a
// system message), and each assistant turn closes with
// <|content_model_end_sampling|>.
func (t *Tokenizer) formatInklingBody(messages []ChatMessage, toolDeclare string) string {
	var sb strings.Builder
	// The reference template writes the tool declaration before everything
	// else, including the thinking-effort system message.
	sb.WriteString(toolDeclare)
	effort := "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
	effortEmitted := false
	emitEffort := func() {
		if !effortEmitted {
			sb.WriteString(effort)
			effortEmitted = true
		}
	}
	// The template resolves a tool result's name from the assistant call
	// with the matching id when the message itself carries none.
	callNames := map[string]string{}
	for _, msg := range messages {
		for _, tc := range msg.ToolCalls {
			if tc.ID != "" {
				callNames[tc.ID] = tc.Name
			}
		}
	}
	for _, msg := range messages {
		if msg.Role != "system" {
			emitEffort()
		}
		header := ""
		switch msg.Role {
		case "assistant":
			header = "<|message_model|>"
		case "system":
			header = "<|message_system|>"
		case "tool":
			header = "<|message_tool|>"
		default:
			header = "<|message_user|>"
		}
		name := msg.Name
		if name == "" && msg.Role == "tool" && msg.ToolCallID != "" {
			name = callNames[msg.ToolCallID]
		}
		header += name
		if msg.ReasoningContent != "" {
			sb.WriteString(header)
			sb.WriteString("<|content_thinking|>")
			sb.WriteString(msg.ReasoningContent)
			sb.WriteString("<|end_message|>")
		}
		// The template skips the text block on an assistant turn that has
		// tool calls or thinking but no content.
		emitText := msg.Content != ""
		if !emitText && msg.Role != "assistant" {
			emitText = true
		} else if !emitText && msg.Role == "assistant" {
			emitText = len(msg.ToolCalls) == 0 && msg.ReasoningContent == ""
		}
		if emitText {
			sb.WriteString(header)
			sb.WriteString("<|content_text|>")
			sb.WriteString(msg.Content)
			sb.WriteString("<|end_message|>")
		}
		if msg.Role == "assistant" {
			for _, tc := range msg.ToolCalls {
				sb.WriteString("<|message_model|>")
				sb.WriteString(tc.Name)
				sb.WriteString("<|content_invoke_tool_json|>")
				sb.WriteString(inklingInvokeJSON(tc))
				sb.WriteString("<|end_message|>")
			}
			sb.WriteString("<|content_model_end_sampling|>")
		}
	}
	emitEffort()
	return sb.String()
}

// inklingInvokeJSON renders one invoke block's payload: the template's
// {"name":"...","args":{...}} with the args keys sorted (dictsort) and
// compact separators.
// jsonNoEscape marshals v without Go's HTML escaping (\u003c for <, etc.).
// The inkling template's tojson never escapes, so a tool schema or argument
// containing <, > or & must round-trip verbatim or the model reads a string
// it was never trained on.
func jsonNoEscape(v any) string {
	var sb strings.Builder
	enc := json.NewEncoder(&sb)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
	return strings.TrimRight(sb.String(), "\n")
}

func inklingInvokeJSON(tc ToolCall) string {
	var args map[string]any
	if tc.Args != "" {
		if err := json.Unmarshal([]byte(tc.Args), &args); err != nil {
			args = map[string]any{}
		}
	}
	keys := make([]string, 0, len(args))
	for k := range args {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var sb strings.Builder
	name := jsonNoEscape(tc.Name)
	sb.WriteString(`{"name":` + name + `,"args":{`)
	for i, k := range keys {
		if i > 0 {
			sb.WriteString(",")
		}
		kj := jsonNoEscape(k)
		vj := jsonNoEscape(args[k])
		sb.WriteString(kj)
		sb.WriteString(":")
		sb.WriteString(vj)
	}
	sb.WriteString("}}")
	return sb.String()
}

func (t *Tokenizer) formatLFM2Chat(messages []ChatMessage) string {
	return "<|startoftext|>" + t.formatLFM2Body(messages) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
}

func (t *Tokenizer) formatLFM2Body(messages []ChatMessage) string {
	var sb strings.Builder
	for _, msg := range messages {
		sb.WriteString("<|im_start|>")
		sb.WriteString(msg.Role)
		sb.WriteString("\n")
		if msg.Role == "assistant" {
			sb.WriteString("<think>\n\n</think>\n\n")
		}
		sb.WriteString(msg.Content)
		sb.WriteString("<|im_end|>\n")
	}
	return sb.String()
}

// isLFM3 reports whether this is an LFM3 vocab: the LFM frame tokens
// (<|startoftext|>, <|im_start|>) plus a <think> token, which LFM2 lacks.
func (t *Tokenizer) isLFM3() bool {
	if _, ok := t.vocab["<|im_start|>"]; !ok {
		return false
	}
	if t.bosID <= 0 || t.specialTokens["<|startoftext|>"] <= 0 {
		return false
	}
	_, hasThink := t.specialTokens["<think>"]
	return hasThink
}

// FormatChatThinking renders messages with FormatChat's template and the
// generation cue for the requested thinking mode. Only LFM3 has a toggle;
// every other family gets FormatChat's cue regardless.
func (t *Tokenizer) FormatChatThinking(messages []ChatMessage, enableThinking bool) string {
	if t.isLFM3() {
		return t.formatLFM3Chat(messages, enableThinking)
	}
	if t.isQwen4() {
		return t.formatQwen4Chat(messages, nil, enableThinking)
	}
	return t.FormatChat(messages)
}

// formatLFM3Chat renders LFM3's chat template. Thinking off is the cue
// <think></think> with nothing between the tags; thinking on leaves the
// tag open for the model to close.
func (t *Tokenizer) formatLFM3Chat(messages []ChatMessage, enableThinking bool) string {
	body := "<|startoftext|>" + t.formatLFM3Body(messages) + "<|im_start|>assistant\n<think>"
	if enableThinking {
		return body
	}
	return body + "</think>"
}

// formatLFM3Body renders the turns before the generation cue. Past
// assistant turns carry an empty think block, as the template does when
// preserve_thinking is false; tool calls are appended verbatim to the
// content they follow.
func (t *Tokenizer) formatLFM3Body(messages []ChatMessage) string {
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
	return sb.String()
}

func (t *Tokenizer) formatGemmaChat(messages []ChatMessage) string {
	// The generation cue is always appended: even when the prompt ends
	// with tool responses (the model's open turn), the model needs the
	// <|turn>model marker to start emitting — verified empirically on the
	// stock e2b (without it, the first sampled token is <eos> and the turn
	// produces nothing).
	return t.formatGemmaBody(messages) + "<|turn>model\n"
}

func (t *Tokenizer) formatGemmaBody(messages []ChatMessage) string {
	var sb strings.Builder
	for i, msg := range messages {
		switch msg.Role {
		case "system", "developer":
			sb.WriteString("<|turn>system\n")
			sb.WriteString(msg.Content)
			sb.WriteString("<turn|>\n")
		case "tool":
			// Tool responses arrive pre-rendered by the provider layer
			// (<|tool_response>response:name{...}<tool_response|>) and
			// continue the model's open turn — no markers around them.
			sb.WriteString(msg.Content)
		case "user":
			sb.WriteString("<|turn>user\n")
			sb.WriteString(msg.Content)
			sb.WriteString("<turn|>\n")
		default: // assistant/model
			sb.WriteString("<|turn>model\n")
			sb.WriteString(msg.Content)
			// The model turn stays open when tool responses follow (they
			// append into it); otherwise close it.
			if !(i+1 < len(messages) && messages[i+1].Role == "tool") {
				sb.WriteString("<turn|>\n")
			}
		}
	}
	return sb.String()
}

func (t *Tokenizer) formatQwenChat(messages []ChatMessage) string {
	return t.formatQwenBody(messages) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
}

// formatPreserveThinkingBody renders messages per the Qwen3.8 reference
// template (preserve_thinking=true, its default): history assistant turns
// carry "<think>\n" + reasoning + "\n</think>\n\n" before the content —
// the full reasoning trace stays in the prompt. The content is trimmed as
// the reference template does: a model's raw reply starts with the
// "\n\n" it emitted after </think>, and replaying it untrimmed doubles the
// blank line, so the history stops matching the tokens the model generated.
// Tool declarations/tools prompt injection is the caller's (provider's)
// job, same as formatQwenBody.
func (t *Tokenizer) formatPreserveThinkingBody(messages []ChatMessage) string {
	var sb strings.Builder
	for _, msg := range messages {
		sb.WriteString("<|im_start|>")
		sb.WriteString(msg.Role)
		sb.WriteString("\n")
		content := msg.Content
		if msg.Role == "assistant" {
			sb.WriteString("<think>\n")
			sb.WriteString(strings.TrimSpace(msg.ReasoningContent))
			sb.WriteString("\n</think>\n\n")
			content = strings.TrimSpace(content)
		}
		sb.WriteString(content)
		sb.WriteString("<|im_end|>\n")
	}
	return sb.String()
}

// formatPreserveThinkingChat renders the full prompt including the
// generation cue: an OPEN <think>\n when thinking is enabled (the
// reference default — the model thinks and closes the block itself), or
// the closed empty block when disabled (identical to the 3.5 cue).
func (t *Tokenizer) formatPreserveThinkingChat(messages []ChatMessage, enableThinking bool) string {
	if enableThinking {
		return t.formatPreserveThinkingBody(messages) + "<|im_start|>assistant\n<think>\n"
	}
	return t.formatPreserveThinkingBody(messages) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
}

func (t *Tokenizer) formatQwenBody(messages []ChatMessage) string {
	var sb strings.Builder
	for _, msg := range messages {
		sb.WriteString("<|im_start|>")
		sb.WriteString(msg.Role)
		sb.WriteString("\n")
		content := msg.Content
		if msg.Role == "assistant" {
			sb.WriteString("<think>\n\n</think>\n\n")
			content = strings.TrimSpace(content)
		}
		sb.WriteString(content)
		sb.WriteString("<|im_end|>\n")
	}
	return sb.String()
}

// ToolCall is one tool invocation on an assistant turn. Args is the
// arguments as a JSON object's text (the OpenAI wire format).
type ToolCall struct {
	ID   string
	Name string
	Args string
}

// ChatMessage is a single message in a chat conversation.
type ChatMessage struct {
	Role    string // "system", "user", "assistant", or "tool"
	Content string
	// ReasoningContent is the assistant's thinking trace for this turn.
	// Only used by preserve-thinking templates (Qwen3.8 family): history
	// assistant turns render as "<think>\n" + ReasoningContent +
	// "\n</think>\n\n" + Content, keeping the full reasoning trace in the
	// prompt (the reference template's preserve_thinking=true default —
	// better multi-turn decision consistency and KV-cache reuse). Ignored
	// by the Qwen3.5/MiniCPM5/LFM2 empty-block templates and Gemma.
	ReasoningContent string
	// Name is the tool name on a tool result (or an assistant turn the
	// template renders with a name). The inkling template appends it to
	// the message header.
	Name string
	// ToolCalls carries an assistant turn's tool invocations (inkling
	// template: one invoke block per call).
	ToolCalls []ToolCall
	// ToolCallID ties a tool result to the assistant's call that produced
	// it; when Name is empty the inkling template resolves the name from
	// the matching call.
	ToolCallID string
}

// VocabSize returns the vocabulary size.
func (t *Tokenizer) VocabSize() int {
	return len(t.vocab)
}

// IDOf returns the token ID for an atomic (added) token, or 0 if the
// tokenizer has no such token. Used to resolve <think>/</think>.
func (t *Tokenizer) IDOf(content string) int {
	if id, ok := t.specialTokens[content]; ok {
		return id
	}
	return 0
}

// EOSID returns the end-of-sequence token ID the tokenizer detected
// (<|im_end|> for Qwen chat models, falling back to the Qwen3 default).
// This is distinct from config.json's eos_token_id (which on multimodal
// Qwen3.5 wrappers points at <|endoftext|>, not the chat terminator the
// model actually emits).
func (t *Tokenizer) EOSID() int { return t.eosID }

// DigitGroupEnabled reports whether this vocabulary uses the \p{N}{1,3}
// grouped digit pre-split (MiniCPM5 / Llama-3 style) instead of Qwen's
// single-digit split. Exported for tests.
func (t *Tokenizer) DigitGroupEnabled() bool { return t.digitGroup }

// multimodalTokenIDs returns IDs of modality-placeholder tokens — the
// image/audio/video entries a multimodal checkpoint's vocab carries that a
// text-only decode loop can never legitimately emit (<image_pad|>,
// <audio|>, <vision_start|>, ...; spelling varies per family). Matched on
// substring over added tokens rather than an exact list. Text-side markers
// like Gemma4's <|channel>/<channel|> contain none of these substrings and
// are unaffected.
func (t *Tokenizer) multimodalTokenIDs() map[int]bool {
	banned := map[int]bool{}
	for content, id := range t.specialTokens {
		lower := strings.ToLower(content)
		if strings.Contains(lower, "image") ||
			strings.Contains(lower, "audio") ||
			strings.Contains(lower, "video") ||
			strings.Contains(lower, "vision") ||
			// MiniCPM5's control tokens <｜tool_call｜>-style markers use
			// fullwidth vertical-bar decorations on tokens that are
			// internal protocol delimiters, not user-visible text.
			(strings.Contains(lower, "｜") && strings.Contains(lower, "message")) {
			banned[id] = true
		}
	}
	return banned
}

// SortedTokens returns tokens sorted by ID (for debugging).
func (t *Tokenizer) SortedTokens() []string {
	ids := make([]int, 0, len(t.idToTok))
	for id := range t.idToTok {
		ids = append(ids, id)
	}
	sort.Ints(ids)
	tokens := make([]string, len(ids))
	for i, id := range ids {
		tokens[i] = t.idToTok[id]
	}
	return tokens
}
