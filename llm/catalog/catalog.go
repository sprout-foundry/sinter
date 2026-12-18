package catalog

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/sprout-foundry/sinter/llm"
)

const gb = 1024 * 1024 * 1024

// CatalogModel describes a known local model for auto-selection. Dir is the
// model directory name relative to the models root; HFRepo is the
// HuggingFace repo to download it from.
//
// Two RAM thresholds place a model on the suggested/stretch/blocked matrix:
//   - MinRAMSelect: the minimum RAM at which a user may choose this model at
//     all (with a risk warning if below MinRAMSuggested). Below this, the
//     model is not selectable — it would not fit even with an OOM warning.
//   - MinRAMSuggested: the RAM at which this model becomes the safe default
//     (no warning). A value of math.MaxUint64 means the model never becomes
//     the unwarned default — it's always an explicit, warned choice (used
//     for the top-of-line model).
//
// ModelCatalog is ordered smallest to largest; for any given RAM budget the
// "suggested" pick is the largest entry whose MinRAMSuggested fits, and the
// "stretch" pick is the very next entry up, if its MinRAMSelect also fits —
// see TieredCatalogForRAM.
type CatalogModel struct {
	Name            string // canonical name (e.g. "qwen3.5-4b") — the stable ID used for selection
	Dir             string // directory name under the models root
	HFRepo          string // HuggingFace repo (mlx-community layout)
	HFInclude       string // glob pattern for hf download --include (e.g. "5bit/*"); empty downloads everything
	MinRAMSelect    uint64 // minimum total RAM (bytes) at which this model is selectable at all
	MinRAMSuggested uint64 // minimum total RAM (bytes) at which this model becomes the unwarned default
	ServerBackend   string // "sinter" (Go native) or "mlx_lm" (Python mlx_lm.server); empty defaults to "sinter"
	// ExplicitOnly models load only when a person names them: they are
	// never the suggested default and RAM-based selection never picks one,
	// not even as a fallback when nothing else is installed. They stay
	// selectable (with the stretch warning) wherever they fit.
	ExplicitOnly bool
	// Adapter is an optional sprout-tuned LoRA merged into the base weights
	// at load time. The file is fetched into Dir alongside the HFRepo
	// download, so one catalog entry ships both; a model with an Adapter
	// is the tuned model, and the untuned weights are never loaded on their
	// own. The SHA256 pins the exact artifact: a mismatch re-downloads.
	Adapter *AdapterSource
	// DownloadBytes is the approximate on-disk size of the installed model
	// (weights plus tokenizer and config), used to check free disk space
	// before a download starts and to tell the user what a model costs.
	// A rounded-up figure: the download itself takes the repo's real sizes.
	DownloadBytes uint64
	// Blurb positions the model in one line for a picker: quality and
	// speed relative to its neighbours, in the terms a user chooses by.
	Blurb string
}

// AdapterSource names one LoRA file in a sprout-owned HuggingFace repo.
type AdapterSource struct {
	HFRepo string // e.g. "sprout-foundry/lfm3-sprout-adapters"
	File   string // repo path, e.g. "lfm3-vl-2b/lora_sprout.safetensors"
	SHA256 string // hex digest of File
}

// ModelCatalog lists downloadable models, ordered smallest to largest.
// Quantization defaults to Q4 ("4bit") across the board for now — Q5 is the
// long-term target once a clean export of the sprout-tuned models exists.
var ModelCatalog = []CatalogModel{
	{
		// MiniCPM5-2B (OpenBMB): dense 2B LlamaForCausalLM, 128K context.
		// Runs on sinter's "llama" arch (qwen2 implementation — no QK norm,
		// untied lm_head). Official OpenBMB MLX 4-bit export. Same always-
		// fits tier as gemma4-e2b; listed FIRST so the equal-MinRAMSuggested
		// input-order tie-break makes it the suggested default — SOTA for
		// its size class and the right pick for 8GB machines.
		Name:            "minicpm5-2b",
		DownloadBytes:   2 * gb,
		Blurb:           "Compact and fast; strong for its size, weaker on long agentic tasks",
		Dir:             "minicpm5-2b-mlx",
		HFRepo:          "openbmb/MiniCPM5-2B-MLX",
		MinRAMSelect:    0,
		MinRAMSuggested: 0,
	},
	{
		Name:            "gemma4-e2b",
		DownloadBytes:   4 * gb,
		Blurb:           "Compact and fast; a light general-purpose choice",
		Dir:             "gemma-4-e2b-it-5bit",
		HFRepo:          "mlx-community/gemma-4-e2b-it-5bit",
		MinRAMSelect:    0,
		MinRAMSuggested: 0,
	},
	{
		// LFM3-VL-2B (Liquid AI): dense 2B decoder with a SigLIP-style
		// vision tower, on the lfm3 architecture. Runs on sinter natively
		// (thinking off by default). The default everywhere below 24GB: with
		// the sprout adapter it scores 9/9 agentic and 9/10 quality in
		// sprout's cross-model battery (ahead of qwen3.5-9b on quality) at
		// 1.7-3.5x the speed of every alternative, for 3.5 GB at a 30K
		// context. The adapter is what makes it the default: without it the
		// base model is 8/9 and 7/10 (the miss is scope — asked to diagnose,
		// it goes on to repair and never answers), and three system-prompt
		// variants left that trajectory byte-identical. 5-bit.
		// MinRAMSuggested 1 (not 0) so it outranks the always-fitting
		// minicpm/gemma pair, which stay eligible alternatives
		// (see docs/PROGRESS-vision.md).
		Name:            "lfm3-vl-2b",
		DownloadBytes:   2 * gb,
		Blurb:           "Fastest decode in the catalog (75 tok/s, 2x qwen3.5-4b); vision; sprout-tuned for tool use",
		Dir:             "lfm3-vl-2b-5bit",
		HFRepo:          "LiquidAI/LFM3-VL-2B-MLX-5bit",
		MinRAMSelect:    0,
		MinRAMSuggested: 1,
		Adapter: &AdapterSource{
			HFRepo: "SproutFoundry/lfm3-sprout-adapters",
			File:   "lfm3-vl-2b/lora_sprout.safetensors",
			SHA256: "35ebd135897b3a9d096b3ca262e472cea428e964d54d2a987871c8d9653f3794",
		},
	},
	{
		// qwen3.5-4b is a selectable upgrade on 8GB+ machines but never the
		// default: below 24GB the 2B LFM3-VL is the faster pick, and from
		// 24GB the 9B fits and is the better one. Ties with LFM3 at
		// MinRAMSuggested 1 and is listed after it, so the input-order
		// tie-break never picks it.
		//
		// The download is the sprout-tuned export (LoRA merged, 5-bit, tower
		// kept): 8/8 on the agentic battery against the stock 4-bit's 6/8 —
		// typed tool arguments, refusing an unmatched request and stopping
		// after the answer all flip to pass — at the same decode speed. A
		// stock 4-bit install keeps working; the resolver prefers the tuned
		// directory once it is there.
		Name:            "qwen3.5-4b",
		DownloadBytes:   4_479_019_032 + 20<<20,
		Blurb:           "A quality step up from lfm3-vl-2b at half its decode speed; sprout-tuned for tool use, vision",
		Dir:             "qwen3.5-4b-sprout-tuned-mlx-q5",
		HFRepo:          "SproutFoundry/qwen3.5-4b-sprout-tuned-mlx-q5",
		MinRAMSelect:    8 * gb,
		MinRAMSuggested: 1,
	},
	{
		Name:            "qwen3.5-9b",
		DownloadBytes:   6 * gb,
		Blurb:           "Higher quality than the 4B; slower decode (25 tok/s), the same as inkling-2-mini",
		Dir:             "qwen3.5-9b-4bit",
		HFRepo:          "mlx-community/Qwen3.5-9B-MLX-4bit",
		MinRAMSelect:    16 * gb,
		MinRAMSuggested: 24 * gb,
	},
	{
		// Qwen3.8-27B: dense 27B on the qwen3_5_text architecture (64
		// layers, 48/16 DeltaNet heads, 24/4 GQA head_dim 256, untied
		// embeddings, output_gate_type=swish — vLLM treats swish as an
		// alias of the silu output gate this implementation already
		// applies, see llm/qwen35/delta_net.go rmsNormGated). Ships the
		// preserve-thinking chat template: thinking on by default (open
		// <think>\n cue) with reasoning traces kept in history — handled
		// by Tokenizer's marksPreserveThinking family (see
		// formatPreserveThinkingChat). MLX community 4-bit export.
		// Explicit only: a dense 27B reads every weight for every token,
		// so on most Macs it is too slow to be anyone's unasked default.
		Name:            "qwen3.8-27b",
		DownloadBytes:   15 * gb,
		Blurb:           "Dense 27B — the slowest decode in the catalog (16 tok/s); inkling-2-mini is faster and better",
		Dir:             "qwen3.8-27b-4bit",
		HFRepo:          "mlx-community/Qwen3.8-27B-4bit",
		MinRAMSelect:    32 * gb,
		MinRAMSuggested: math.MaxUint64,
		ExplicitOnly:    true,
	},
	{
		// Inkling 2 Mini (Thinking Machines): a looped MoE decoder with
		// NVFP4 experts, so it needs the MLX backend. The high-quality
		// choice: it out-scores qwen3.6-35b-a3b on quality at about 0.4x
		// its decode speed (26 vs 61 tok/s on an M1 Max), and it is 1.6x
		// faster than the dense qwen3.8-27b while beating it on quality
		// too. Its cost is prefill: every token makes 48 layer visits (24
		// layers, the 12 core ones run three passes), so it prefills at
		// ~300 tok/s against 16-43K for the Qwens — a 4K prompt waits
		// ~13 s for its first token. Listed before qwen3.6
		// so the 48 GB tie makes it the default there; qwen3.6 is the
		// speed pick as an eligible alternative. Speculation does not
		// help it: see docs/INKLING-speed.md.
		Name:            "inkling-2-mini",
		DownloadBytes:   17 * gb,
		Blurb:           "High quality; faster than qwen3.8-27b, about half the decode speed of qwen3.6-35b-a3b, slow first token on long prompts",
		Dir:             "inkling-2-mini-4bit",
		HFRepo:          "mlx-community/Inkling-2-Mini-4bit",
		MinRAMSelect:    32 * gb,
		MinRAMSuggested: 48 * gb,
	},
	{
		Name:          "qwen3.6-35b-a3b",
		DownloadBytes: 20 * gb,
		Blurb:         "Fast for its size (MoE, 3B active) — 2.4x inkling-2-mini's decode speed, with instant prefill; a notch below it on quality",
		Dir:           "qwen3.6-35b-a3b-4bit",
		// MoE: ~35B total params, ~3B active per token. Full expert set must
		// still be resident, so the memory cost tracks total params, not
		// active params (~18 GiB). Reading only ~3B parameters per token
		// makes it far faster than a dense model of its quality, so it is
		// the speed pick where it fits with room for the KV cache and the OS.
		HFRepo:          "mlx-community/Qwen3.6-35B-A3B-4bit",
		MinRAMSelect:    32 * gb,
		MinRAMSuggested: 48 * gb,
	},
	{
		// Edge0-35B-A3B-preview: the same qwen3_5_moe language model as the
		// entry above, minus the vision tower and MTP head, with a rank-16
		// Recover-LoRA shipped alongside the base checkpoint (merged at load
		// — see llm/lora.go). Quantization and quality match the mlx-community
		// build; the edge0 framework's SSD expert streaming (3 GiB active) is
		// a runtime feature sinter does not implement, so the resident cost
		// is the same ~18 GiB.
		Name:            "edge0-35b-a3b",
		DownloadBytes:   20 * gb,
		Blurb:           "Same language model as qwen3.6-35b-a3b without vision or MTP",
		Dir:             "Edge0-35b-a3b-preview",
		HFRepo:          "Edge0/Edge0-35B-A3B-preview",
		MinRAMSelect:    32 * gb,
		MinRAMSuggested: math.MaxUint64,
	},
	{
		// Qwen4-35B-A3B: a 256-expert MoE (8 active) with Gated DeltaNet
		// linear attention, hyper-connections, per-layer n-gram embeddings
		// and vision (llm/qwen4). It is about twice the size of the other
		// 35B-A3B builds although everything but the 0.9 GB tower is 4-bit:
		// the n-gram embedding tables are 20B parameters on their own (16
		// tables of ~10M rows in each of two layers, 11.5 GB), so the
		// checkpoint is ~56B parameters and ~30 GiB resident. It needs
		// 48 GB. Explicit only until it has a score on the agentic
		// battery, like qwen3.8-27b.
		Name:            "qwen4-35b-a3b",
		DownloadBytes:   32_179_115_760 + 20<<20,
		Blurb:           "Qwen4 MoE with vision (3B active); a 32 GB download, and it needs 48 GB RAM",
		Dir:             "qwen4-35b-a3b-4bit",
		HFRepo:          "mlx-community/Qwen4-35B-A3B-4bit",
		MinRAMSelect:    48 * gb,
		MinRAMSuggested: math.MaxUint64,
		ExplicitOnly:    true,
	},
}

// TierStatus classifies a catalog model against a specific RAM budget.
type TierStatus int

const (
	// TierBlocked models are too big to select even with a warning.
	TierBlocked TierStatus = iota
	// TierEligible models are smaller than the suggested tier — a safe
	// downgrade, selectable with no warning (just not the default).
	TierEligible
	// TierStretch models fit but risk OOM — selectable with a warning.
	// Exactly one tier above suggested, never more.
	TierStretch
	// TierSuggested is the safe default for this RAM budget.
	TierSuggested
)

func (s TierStatus) String() string {
	switch s {
	case TierSuggested:
		return "suggested"
	case TierStretch:
		return "stretch"
	case TierEligible:
		return "eligible"
	default:
		return "blocked"
	}
}

// TieredModel pairs a catalog entry with its classification for a specific
// RAM budget.
type TieredModel struct {
	Model  CatalogModel
	Status TierStatus
}

// sortedCatalog returns ModelCatalog sorted by MinRAMSuggested ascending,
// ties broken by input order (stable) — MaxUint64 entries (never-suggested,
// top-of-line models) sort last. The tie rule matters: models with
// MinRAMSuggested 0 (fit anywhere) keep their listed order, so the first
// entry stays the suggested default for small machines. This defines the
// tier progression TieredCatalogForRAM walks: the order a model becomes the
// suggested default is the same order it can ever be a stretch pick for the
// tier below it.
func sortedCatalog() []CatalogModel {
	sorted := make([]CatalogModel, len(ModelCatalog))
	copy(sorted, ModelCatalog)
	sort.SliceStable(sorted, func(i, j int) bool { return sorted[i].MinRAMSuggested < sorted[j].MinRAMSuggested })
	return sorted
}

// TieredCatalogForRAM classifies every catalog model against ramBytes:
// exactly one is TierSuggested (the safe default); everything smaller is
// TierEligible (a safe downgrade — "their machine or lower" is always
// selectable); at most one adjacent entry above suggested is TierStretch
// (selectable with a warning); anything further up is TierBlocked. All
// entries are returned — callers that want to show the full catalog (with
// blocked entries visible-but-unselectable) get that for free; callers that
// only want the pickable set can filter on Status != TierBlocked.
func TieredCatalogForRAM(ramBytes uint64) []TieredModel {
	sorted := sortedCatalog()

	// The suggested pick is the entry with the LARGEST MinRAMSuggested that
	// fits the RAM budget. When several entries share the winning threshold
	// (e.g. multiple always-fitting small models), the FIRST of them wins —
	// input order breaks ties, so the long-established default keeps its
	// role and later same-tier entries become eligible alternatives.
	suggestedIdx := -1
	bestThreshold := uint64(0)
	first := true
	for i, m := range sorted {
		if ramBytes >= m.MinRAMSuggested && (first || m.MinRAMSuggested > bestThreshold) {
			suggestedIdx = i
			bestThreshold = m.MinRAMSuggested
			first = false
		}
	}
	if suggestedIdx == -1 {
		suggestedIdx = 0 // smallest entry always fits
	}
	out := make([]TieredModel, len(sorted))
	for i, m := range sorted {
		status := TierBlocked
		switch {
		case i == suggestedIdx:
			status = TierSuggested
		case i < suggestedIdx:
			status = TierEligible
		case ramBytes >= m.MinRAMSelect && m.MinRAMSelect != math.MaxUint64:
			// Everything the machine can hold is at worst a stretch pick:
			// i == suggestedIdx+1 (the classic one-up stretch) or a
			// MinRAMSelect=0 model (fits everywhere — a warned alternative,
			// shown as stretch rather than eligible because it ties with the
			// suggested tier). Genuinely oversized models stay blocked.
			status = TierStretch
			// A peer that shares the suggested pick's threshold is a safe
			// alternative, not a risk: the machine meets the RAM the tier
			// was defined around, so the OOM warning would be false. Which
			// of the peers is the default is settled by list order above.
			if m.MinRAMSuggested == sorted[suggestedIdx].MinRAMSuggested {
				status = TierEligible
			}
		}
		out[i] = TieredModel{Model: m, Status: status}
	}
	return out
}

// SuggestedForRAM returns the safe-default catalog model for ramBytes.
func SuggestedForRAM(ramBytes uint64) CatalogModel {
	for _, tm := range TieredCatalogForRAM(ramBytes) {
		if tm.Status == TierSuggested {
			return tm.Model
		}
	}
	// Unreachable: the smallest catalog entry always has MinRAMSuggested 0.
	return ModelCatalog[0]
}

// SelectableForRAM reports whether a named catalog model (by CatalogModel.Name)
// can be selected at ramBytes, and its tier status. Used to gate `/model`
// selection: TierBlocked should be refused (subject to the
// SINTER_ALLOW_OVERWEIGHT escape hatch used elsewhere in this package for
// the same purpose), TierStretch should warn but proceed.
func SelectableForRAM(name string, ramBytes uint64) (TierStatus, bool) {
	for _, tm := range TieredCatalogForRAM(ramBytes) {
		if strings.EqualFold(tm.Model.Name, name) {
			return tm.Status, true
		}
	}
	return TierBlocked, false
}

// InstalledModel describes a model directory found on disk. Unlike
// CatalogModel (downloadable defaults), InstalledModel is discovered at
// runtime by scanning the models directory — it captures sprout-tuned
// variants, different quantization levels, and manually-added models.
type InstalledModel struct {
	Name      string // human-readable label (directory name)
	Dir       string // absolute path to the model directory
	SizeBytes int64  // total weight files size on disk
	IsTuned   bool   // sprout-tuned variant (has "sprout-tuned" in name)
	ParamSize string // rough param count: "0.8b", "4b", "9b", etc.
	QuantBits string // quantization hint extracted from name ("4bit", "q5", "q8")
}

// ListInstalledModels scans modelsRoot for directories containing model
// weights (safetensors or gguf). Returns all found models, sorted by size
// (largest params first, then by name).
func ListInstalledModels(modelsRoot string) []InstalledModel {
	entries, err := os.ReadDir(modelsRoot)
	if err != nil {
		return nil
	}
	var models []InstalledModel
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		dir := filepath.Join(modelsRoot, e.Name())
		if !hasWeights(dir) {
			continue
		}
		im := InstalledModel{
			Name:      e.Name(),
			Dir:       dir,
			SizeBytes: dirSize(dir),
			IsTuned:   strings.Contains(e.Name(), "sprout-tuned"),
			ParamSize: extractParamSize(e.Name()),
			QuantBits: extractQuantBits(e.Name()),
		}
		models = append(models, im)
	}
	sort.Slice(models, func(i, j int) bool {
		pi, pj := paramOrder(models[i].ParamSize), paramOrder(models[j].ParamSize)
		if pi != pj {
			return pi > pj // larger params first
		}
		return models[i].Name < models[j].Name
	})
	return models
}

// HasWeights checks if a directory contains model weight files.
func HasWeights(dir string) bool {
	return hasWeights(dir)
}

// ExtractParamSize extracts a parameter-size string like "4b" from a model name.
func ExtractParamSize(name string) string {
	return extractParamSize(name)
}

func hasWeights(dir string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, e := range entries {
		name := e.Name()
		if strings.HasSuffix(name, ".safetensors") ||
			strings.HasSuffix(name, ".gguf") ||
			name == "model.safetensors.index.json" {
			return true
		}
	}
	return false
}

func dirSize(dir string) int64 {
	var size int64
	filepath.Walk(dir, func(_ string, info os.FileInfo, _ error) error {
		if info != nil && !info.IsDir() {
			size += info.Size()
		}
		return nil
	})
	return size
}

func extractParamSize(name string) string {
	name = strings.ToLower(name)
	// Match patterns like "0.8b", "1.7b", "4b", "9b", "35b-a3b", "0.6b"
	// Scan for a number (optionally with a decimal point) followed by "b".
	for i := 0; i < len(name); i++ {
		if name[i] >= '0' && name[i] <= '9' {
			j := i
			for j < len(name) && ((name[j] >= '0' && name[j] <= '9') || name[j] == '.') {
				j++
			}
			if j > i && j < len(name) && name[j] == 'b' {
				return name[i : j+1]
			}
		}
	}
	return ""
}

func extractQuantBits(name string) string {
	name = strings.ToLower(name)
	for _, pattern := range []string{"mlx-q5", "-q5", "5bit", "mlx-q8", "-q8", "8bit", "4bit", "mlx-q4", "-q4"} {
		if strings.Contains(name, pattern) {
			return pattern
		}
	}
	if strings.Contains(name, "f16") || strings.Contains(name, "bf16") {
		return "f16"
	}
	return ""
}

func paramOrder(s string) int {
	if s == "" {
		return 0
	}
	var n float64
	fmt.Sscanf(s, "%f", &n)
	return int(n * 100)
}

// RecommendModelForRAM picks the best model for the machine purely by RAM,
// ignoring what's installed. Use this to tell a user what to download.
func RecommendModelForRAM(ramBytes uint64) *CatalogModel {
	m := SuggestedForRAM(ramBytes)
	return &m
}

// SelectModelForRAM picks the best model from ModelCatalog for the given
// physical RAM (bytes) that is actually installed and fits, preferring
// sprout-tuned variants. Returns the catalog entry resolved to an absolute
// directory (nil if nothing installed fits).
//
// Candidate order: the suggested (safe) tier first, then progressively
// smaller tiers, and — only if nothing at or below the suggested tier is
// installed at all — the one stretch tier up, never further. This mirrors
// bestInstalledModel's philosophy elsewhere in this package (the
// recommendation is a suggestion, not a hard gate: a machine with only a
// larger tuned model installed should still run it rather than refuse to
// start), while still never auto-selecting a genuinely blocked model.
// Interactive selection of a stretch model with an explicit warning is a
// separate, user-initiated path (see SelectableForRAM) — this is only the
// unattended "what loads with no explicit choice" path.
//
// A catalog entry whose dir is missing is skipped so a partial install
// degrades gracefully to the next candidate instead of failing at load time.
func SelectModelForRAM(modelsRoot string, ramBytes uint64) (*CatalogModel, error) {
	// Remote inference (a llama.cpp server doing the work — Snapdragon X /
	// Adreno): the MLX unified-memory gate and the conservative RAM tiers
	// are tuned for in-process Metal loading and do not apply. The server
	// owns its own memory budget, so the largest installed catalog model is
	// the right default. This is what makes the 35B MoE the default on a
	// 30GB Snapdragon box instead of the tier logic demoting it to the 9B.
	if llm.RemoteInferenceActive() {
		// The server is the source of truth for what inference runs on — it
		// may be serving a different model than the largest one installed
		// locally. Ask it first so the label matches reality; fall back to
		// the installed-model scan only when the served model isn't in the
		// catalog (or the server won't say).
		if served := llm.RemoteServedModel(); served != "" {
			if m := servedModelCatalogModel(served); m != nil {
				return m, nil
			}
		}
		if m := largestInstalledCatalogModel(modelsRoot); m != nil {
			return m, nil
		}
		// Nothing installed that the catalog knows: fall through to the
		// tier walk (which may still find a non-catalog dir via the
		// caller's BestInstalledModel fallback).
	}

	tiered := TieredCatalogForRAM(ramBytes)
	suggestedIdx := 0
	for i, tm := range tiered {
		if tm.Status == TierSuggested {
			suggestedIdx = i
		}
	}

	// Walk order: the suggested tier first, then its same-tier peers above
	// it (eligible entries the machine fully meets — they rank with the
	// suggested pick, ahead of smaller models), then eligible (smaller)
	// tiers largest-to-smallest, then the stretch tiers. All non-blocked
	// tiers are tried — with several always-fitting entries in the
	// catalog, walking only suggestedIdx+1 for the stretch step can skip
	// an installed model a tier further up (e.g. a machine with only a
	// qwen3.5-4b tuned variant installed, at 8GB, once a second 0-RAM
	// catalog entry occupies the +1 slot: the old walk returned "nothing
	// fits" despite a perfectly fitting installed model).
	order := make([]int, 0, len(tiered))
	order = append(order, suggestedIdx)
	for i := suggestedIdx + 1; i < len(tiered); i++ {
		if tiered[i].Status == TierEligible {
			order = append(order, i)
		}
	}
	for i := suggestedIdx - 1; i >= 0; i-- {
		order = append(order, i)
	}
	for i := suggestedIdx + 1; i < len(tiered); i++ {
		if tiered[i].Status == TierStretch {
			order = append(order, i)
		}
	}

	for _, i := range order {
		m := tiered[i].Model
		if m.ExplicitOnly {
			continue // loads only when a person names it
		}
		if tuned := findTunedVariantForModel(modelsRoot, m); tuned != nil {
			return tuned, nil
		}
		dir := filepath.Join(modelsRoot, m.Dir)
		if st, err := os.Stat(dir); err != nil || !st.IsDir() {
			continue // not installed — try next candidate
		}
		if err := llm.ModelMemoryGate(dir); err != nil {
			continue // weights don't fit — try next candidate
		}
		m.Dir = dir // resolve to the absolute path for the caller
		return &m, nil
	}
	return nil, fmt.Errorf("no model from catalog fits %d bytes RAM in %s (install a model or pass -model explicitly)", ramBytes, modelsRoot)
}

// findTunedVariantForModel looks for a sprout-tuned variant installed on
// disk matching m's parameter size, preferred over m's own plain catalog
// dir when present (mlx-q5 > q5 > q8 > unquantized — see preferTunedQuant).
func findTunedVariantForModel(modelsRoot string, m CatalogModel) *CatalogModel {
	targetParams := extractParamSize(m.Name)
	if targetParams == "" {
		return nil
	}
	installed := ListInstalledModels(modelsRoot)
	var bestTuned *InstalledModel
	for i := range installed {
		im := &installed[i]
		if !im.IsTuned || im.ParamSize != targetParams {
			continue
		}
		if err := llm.ModelMemoryGate(im.Dir); err != nil {
			continue
		}
		if bestTuned == nil || preferTunedQuant(im, bestTuned) {
			bestTuned = im
		}
	}
	if bestTuned == nil {
		return nil
	}
	return &CatalogModel{
		Name:            bestTuned.Name,
		Dir:             bestTuned.Dir,
		MinRAMSelect:    m.MinRAMSelect,
		MinRAMSuggested: m.MinRAMSuggested,
	}
}

// servedModelCatalogModel maps a model path/name reported by a remote
// llama.cpp server (via llm.RemoteServedModel) to the catalog entry whose
// model it is, so the label sprout-local shows matches what inference
// actually runs on. Matching is by canonical name or HF repo appearing in
// the served path (case-insensitive); the GGUF/MLX filename usually contains
// the model name (e.g. ".../LFM3-VL-2B-Q4_K_M.gguf" -> lfm3-vl-2b). Returns
// nil when the served model isn't in the catalog, so the caller can fall
// back to the installed-model scan.
func servedModelCatalogModel(served string) *CatalogModel {
	if served == "" {
		return nil
	}
	needle := strings.ToLower(filepath.Base(served))
	if needle == "" {
		needle = strings.ToLower(served)
	}
	// Prefer the longest (most specific) candidate that matches: several
	// entries share a prefix ("qwen3.5-4b" vs "qwen3.5-9b", tuned Dir vs
	// base Name), so first-match in catalog order can pick the wrong model.
	best := (*CatalogModel)(nil)
	bestLen := 0
	for j := range ModelCatalog {
		m := &ModelCatalog[j]
		if m.ExplicitOnly {
			continue
		}
		cands := []string{m.Name, m.Dir}
		if m.HFRepo != "" {
			parts := strings.Split(m.HFRepo, "/")
			cands = append(cands, parts[len(parts)-1])
		}
		for _, cand := range cands {
			lc := strings.ToLower(cand)
			if lc == "" || !strings.Contains(needle, lc) {
				continue
			}
			if len(lc) > bestLen {
				bestLen = len(lc)
				out := *m
				best = &out
			}
			break // one matching candidate per entry is enough
		}
	}
	return best
}

// largestInstalledCatalogModel returns the largest installed model that
// maps to a catalog entry, for the remote-inference path where the MLX RAM
// tiers and unified-memory gate do not apply. Installed dirs are matched to
// catalog entries by param size (35b-a3b, 9b, …); ExplicitOnly entries are
// skipped (they load only when a person names them). Returns nil when
// nothing installed matches the catalog, so the caller can fall back to the
// tier walk.
func largestInstalledCatalogModel(modelsRoot string) *CatalogModel {
	installed := ListInstalledModels(modelsRoot) // sorted largest-params first
	for i := range installed {
		im := &installed[i]
		params := im.ParamSize
		if params == "" {
			continue
		}
		var best *CatalogModel
		for j := range ModelCatalog {
			m := &ModelCatalog[j]
			if m.ExplicitOnly {
				continue
			}
			if extractParamSize(m.Name) != params {
				continue
			}
			// Prefer the largest catalog match; among same-size entries the
			// first (list order) wins, consistent with tier tie-breaks.
			if best == nil || paramOrder(extractParamSize(m.Name)) > paramOrder(extractParamSize(best.Name)) {
				best = m
			}
		}
		if best != nil {
			out := *best
			out.Dir = im.Dir // resolve to the installed absolute dir
			return &out
		}
	}
	return nil
}

// preferTunedQuant returns true if a is a better quantization than b for
// local inference. Prefers mlx-q5 (balanced speed/quality) over q5 and q8.
func preferTunedQuant(a, b *InstalledModel) bool {
	score := func(q string) int {
		switch q {
		case "mlx-q5":
			return 3
		case "q5", "-q5":
			return 2
		case "q8", "-q8":
			return 1
		default:
			return 0
		}
	}
	return score(a.QuantBits) > score(b.QuantBits)
}
