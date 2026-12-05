//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"os"
	"strings"
)

// Qwen4's chat template. It differs from the Qwen3.5 and Qwen3.8 templates
// the way the reference (chat_template.jinja) does:
//
//   - A system line naming the reasoning effort always comes first:
//     "<|im_start|>system\nReasoning effort is set to high.<|im_end|>". The
//     caller's own system message is a second system turn after it.
//   - Tool declarations, when any, follow the effort line inside that first
//     system turn.
//   - History assistant turns are "<think>" + reasoning + "</think>" +
//     content + tool calls, with reasoning and content trimmed.
//   - Tool results close with a newline before <|im_end|>.
//   - The generation cue is "<think>" when thinking and "<think></think>"
//     when not; neither carries the newlines the 3.5 cue has.
//
// Detected from the template file by the effort line's wording (see
// detectQwen4Template).

// qwen4TemplateMarker is the expression Qwen4's chat_template.jinja uses to
// build its effort system line. Matched whole, so a template that merely
// mentions the phrase in prose or a comment is not taken for Qwen4's.
const qwen4TemplateMarker = "'Reasoning effort is set to ' + effort + '.'"

// detectQwen4Template reports whether a chat_template.jinja is Qwen4's.
func detectQwen4Template(tplPath string) bool {
	data, err := os.ReadFile(tplPath)
	if err != nil {
		return false
	}
	return strings.Contains(string(data), qwen4TemplateMarker)
}

// isQwen4 reports whether this model's chat template is Qwen4's.
func (t *Tokenizer) isQwen4() bool { return t.qwen4Template }

// effortLabel is the reasoning effort the system line names. The template's
// default is high; thinking off is the effort "off".
const (
	qwen4EffortOn  = "high"
	qwen4EffortOff = "off"
)

// formatQwen4Chat renders the conversation and the generation cue.
// thinking selects the cue and the effort the system line names.
func (t *Tokenizer) formatQwen4Chat(messages []ChatMessage, tools []ToolSpec, thinking bool) string {
	effort := qwen4EffortOn
	if !thinking {
		effort = qwen4EffortOff
	}
	var sb strings.Builder
	t.formatQwen4Body(&sb, messages, tools, effort)
	sb.WriteString("<|im_start|>assistant\n<think>")
	if !thinking {
		sb.WriteString("</think>")
	}
	return sb.String()
}

// formatQwen4Prefix renders the conversation without the generation cue,
// for cache warming: it is a prefix of formatQwen4Chat's output for the
// same messages, tools and thinking setting.
func (t *Tokenizer) formatQwen4Prefix(messages []ChatMessage, tools []ToolSpec, thinking bool) string {
	effort := qwen4EffortOn
	if !thinking {
		effort = qwen4EffortOff
	}
	var sb strings.Builder
	t.formatQwen4Body(&sb, messages, tools, effort)
	return sb.String()
}

// formatQwen4Body renders every message, without the generation cue.
func (t *Tokenizer) formatQwen4Body(sb *strings.Builder, messages []ChatMessage, tools []ToolSpec, effort string) {
	sb.WriteString("<|im_start|>system\nReasoning effort is set to ")
	sb.WriteString(effort)
	sb.WriteString(".")
	if len(tools) > 0 {
		sb.WriteString("\n\n")
		writeQwen4Tools(sb, tools)
	}
	sb.WriteString("<|im_end|>\n")
	// callOrder holds the ids of the most recent assistant turn's calls;
	// see orderToolResults.
	var callOrder []string
	for i := 0; i < len(messages); i++ {
		msg := messages[i]
		switch msg.Role {
		case "system", "developer":
			writeQwen4Turn(sb, "system", msg.Content)
		case "user":
			writeQwen4Turn(sb, "user", msg.Content)
		case "assistant":
			sb.WriteString("<|im_start|>assistant\n<think>")
			sb.WriteString(strings.TrimSpace(msg.ReasoningContent))
			sb.WriteString("</think>")
			sb.WriteString(strings.TrimSpace(msg.Content))
			for _, tc := range msg.ToolCalls {
				writeQwen4ToolCall(sb, tc)
			}
			sb.WriteString("<|im_end|>\n")
		case "tool":
			// Results for one assistant turn may arrive in any order. The
			// reference renders them in the order the calls were made when
			// every result names a call of that turn, and as given otherwise.
			end := i
			for end < len(messages) && messages[end].Role == "tool" {
				end++
			}
			for _, res := range orderToolResults(messages[i:end], callOrder) {
				sb.WriteString("<|im_start|>tool\n")
				sb.WriteString(res.Content)
				sb.WriteString("\n<|im_end|>\n")
			}
			i = end - 1
		}
		// Only an assistant turn's own calls order the results that follow.
		if msg.Role == "assistant" {
			callOrder = callOrder[:0]
			for _, tc := range msg.ToolCalls {
				callOrder = append(callOrder, tc.ID)
			}
		} else if msg.Role != "tool" {
			callOrder = callOrder[:0]
		}
	}
}

// orderToolResults returns one run of tool results in the order of the
// ids in callOrder, without changing the slice it was given. A result
// whose id is not in callOrder leaves the run in arrival order.
func orderToolResults(results []ChatMessage, callOrder []string) []ChatMessage {
	rank := make(map[string]int, len(callOrder))
	for i, id := range callOrder {
		if _, seen := rank[id]; !seen {
			rank[id] = i
		}
	}
	order := make([]int, len(results))
	for i, res := range results {
		r, ok := rank[res.ToolCallID]
		if !ok {
			return results
		}
		order[i] = r
	}
	ordered := append([]ChatMessage(nil), results...)
	for i := 1; i < len(order); i++ {
		for j := i; j > 0 && order[j] < order[j-1]; j-- {
			order[j], order[j-1] = order[j-1], order[j]
			ordered[j], ordered[j-1] = ordered[j-1], ordered[j]
		}
	}
	return ordered
}

func writeQwen4Turn(sb *strings.Builder, role, content string) {
	sb.WriteString("<|im_start|>")
	sb.WriteString(role)
	sb.WriteString("\n")
	sb.WriteString(content)
	sb.WriteString("<|im_end|>\n")
}

const qwen4ToolFormat = "If you choose to call a function, use exactly this format:\n" +
	"<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"

// writeQwen4Tools renders the tool declaration block of the system turn:
// "# Tools\n\n...\n<tools>\n" + one JSON spec per line + "\n</tools>\n\n" +
// the call-format instructions.
func writeQwen4Tools(sb *strings.Builder, tools []ToolSpec) {
	sb.WriteString("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n")
	sb.WriteString("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
	for _, tool := range tools {
		sb.WriteString(qwen4ToolSpecJSON(tool))
		sb.WriteString("\n")
	}
	sb.WriteString("</tools>\n\n")
	sb.WriteString(qwen4ToolFormat)
}

// qwen4ToolSpecJSON renders one tool in the reference's wire form: a
// {"type": "function", "function": {...}} object, or the bare function
// object when the spec already nests one. Keys keep their order.
func qwen4ToolSpecJSON(tool ToolSpec) string {
	// A ToolSpec carries the flat function fields; the reference wraps them.
	fn := jsonValue{kind: 'o'}
	fn.fields = append(fn.fields, jsonField{key: "name", value: jsonString(tool.Name)})
	fn.fields = append(fn.fields, jsonField{key: "description", value: jsonString(tool.Description)})
	params := jsonValue{kind: 'o'}
	if len(tool.Parameters) > 0 {
		if parsed, err := parseOrderedJSON(string(tool.Parameters)); err == nil {
			params = parsed
		}
	}
	fn.fields = append(fn.fields, jsonField{key: "parameters", value: params})
	typ := tool.Type
	if typ == "" {
		typ = "function"
	}
	outer := jsonValue{kind: 'o'}
	outer.fields = append(outer.fields,
		jsonField{key: "type", value: jsonString(typ)},
		jsonField{key: "function", value: fn})
	return outer.String()
}

func jsonString(s string) jsonValue { return jsonValue{kind: 's', str: s} }

// writeQwen4ToolCall renders a past call in the XML form the model emits:
// <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...
// </function>\n</tool_call>. A string argument is written as is, any other
// JSON value as JSON. Args that are not a JSON object render no parameters,
// so one malformed call cannot break the whole prompt.
func writeQwen4ToolCall(sb *strings.Builder, tc ToolCall) {
	sb.WriteString("<tool_call>\n<function=")
	sb.WriteString(tc.Name)
	sb.WriteString(">\n")
	if args, err := parseOrderedJSON(tc.Args); err == nil && args.kind == 'o' {
		for _, f := range args.fields {
			sb.WriteString("<parameter=")
			sb.WriteString(f.key)
			sb.WriteString(">\n")
			if f.value.kind == 's' {
				sb.WriteString(f.value.str)
			} else {
				f.value.write(sb)
			}
			sb.WriteString("\n</parameter>\n")
		}
	}
	sb.WriteString("</function>\n</tool_call>")
}
