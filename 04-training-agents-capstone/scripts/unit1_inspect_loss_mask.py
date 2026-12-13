# /// script
# dependencies = [
#     "transformers>=4.51.0",
#     "jinja2>=3.1.0",
# ]
# ///

"""Unit 1 local inspector: multi-turn Qwen3 agent trajectory tokenization and assistant-only loss masking.

Runs purely on CPU without downloading model weights (fetches only the ~10 MB tokenizer config).
Demonstrates how a multi-turn `run_python` coding rollout is rendered into flat tokens and how
`{% generation %}...{% endgeneration %}` markers restrict cross-entropy loss strictly to
model-authored actions and `<|im_end|>` stop tokens.

Usage:
    uv run 04-training-agents-capstone/scripts/unit1_inspect_loss_mask.py
    uv run 04-training-agents-capstone/scripts/unit1_inspect_loss_mask.py --error-recovery-demo
"""

from __future__ import annotations

import argparse
from typing import Any

from transformers import AutoTokenizer

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run Python code in the live session. Variables and functions persist across calls.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "The Python code to execute."}
                },
                "required": ["code"],
            },
        },
    }
]

# Simplified Qwen3 training chat template equipped with `{% generation %}` markers,
# mirroring how TRL (`SFTConfig(assistant_only_loss=True)`) masks non-generated tokens:
# - System prompt + tool JSON definitions -> masked (0)
# - User task prompt -> masked (0)
# - Tool outputs (`role == "tool"`, wrapped inside `<|im_start|>user\n<tool_response>...`) -> masked (0)
# - Assistant header + pre-filled empty `<think>\n\n</think>\n\n` (thinking disabled) -> masked (0)
# - Assistant `<tool_call>` / final answer + closing `<|im_end|>` -> counted in loss (1)
QWEN3_GENERATION_MASK_TEMPLATE = r"""{%- if tools %}
{{- '<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>' }}
{%- for tool in tools %}
{{- '\n' }}
{{- tool | tojson }}
{%- endfor %}
{{- '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{%- if message.role == "user" %}
{{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
{%- elif message.role == "tool" %}
{{- '<|im_start|>user\n<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' }}
{%- elif message.role == "assistant" %}
{{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' }}
{%- generation %}
{%- if message.content %}
{{- message.content }}
{%- endif %}
{%- if message.tool_calls %}
{%- for tc in message.tool_calls %}
{%- if (loop.first and message.content) or (not loop.first) %}{{- '\n' }}{%- endif %}
{{- '<tool_call>\n{"name": "' + tc.function.name + '", "arguments": ' }}
{%- if tc.function.arguments is string %}
{{- tc.function.arguments }}
{%- else %}
{{- tc.function.arguments | tojson }}
{%- endif %}
{{- '}\n</tool_call>' }}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>' }}
{%- endgeneration %}
{{- '\n' }}
{%- endif %}
{%- endfor %}"""


def build_clean_trajectory() -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": (
                "Task: Write a function to find the shared elements from the given two lists.\n\n"
                "Example test: assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))"
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "run_python",
                        "arguments": {
                            "code": (
                                "def similar_elements(a, b):\n"
                                "    return tuple(set(a) & set(b))\n\n"
                                "print(similar_elements((3, 4, 5, 6), (5, 7, 4, 10)))"
                            )
                        },
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "(4, 5)\n"},
        {"role": "assistant", "content": "The function returns the shared elements."},
    ]


def build_error_recovery_trajectory() -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": (
                "Task: Write a function to find the shared elements from the given two lists.\n\n"
                "Example test: assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))"
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "run_python",
                        "arguments": {
                            "code": (
                                "def similar_elements(a, b):\n"
                                "    return tuple(a & b)\n\n"
                                "print(similar_elements((3, 4, 5, 6), (5, 7, 4, 10)))"
                            )
                        },
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "TypeError: unsupported operand type(s) for &: 'tuple' and 'tuple'\n",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "run_python",
                        "arguments": {
                            "code": (
                                "def similar_elements(a, b):\n"
                                "    return tuple(set(a) & set(b))\n\n"
                                "assert set(similar_elements((3, 4, 5, 6), (5, 7, 4, 10))) == set((4, 5))\n"
                                "print('ok')"
                            )
                        },
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": "ok\n"},
        {"role": "assistant", "content": "Converted inputs to sets before intersection; example test passes."},
    ]


def group_mask_spans(input_ids: list[int], mask: list[int], tokenizer: Any) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    if not input_ids:
        return spans
    start = 0
    cur = mask[0]
    for idx in range(1, len(input_ids)):
        if mask[idx] != cur:
            spans.append((cur, idx - start, tokenizer.decode(input_ids[start:idx], skip_special_tokens=False)))
            start = idx
            cur = mask[idx]
    spans.append((cur, len(input_ids) - start, tokenizer.decode(input_ids[start:], skip_special_tokens=False)))
    return spans


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Qwen3 multi-turn trajectory tokenization and loss mask.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B", help="Tokenizer repository ID.")
    parser.add_argument(
        "--error-recovery-demo",
        action="store_true",
        help="Inspect a 3-turn self-correction trace where Turn 1 hits a TypeError and Turn 2 fixes it.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    messages = build_error_recovery_trajectory() if args.error_recovery_demo else build_clean_trajectory()

    encoded = tokenizer.apply_chat_template(
        messages,
        tools=TOOLS,
        chat_template=QWEN3_GENERATION_MASK_TEMPLATE,
        tokenize=True,
        return_assistant_tokens_mask=True,
        return_dict=True,
    )
    input_ids: list[int] = list(encoded["input_ids"])
    assistant_mask: list[int] = [int(x) for x in encoded["assistant_masks"]]

    total_tokens = len(input_ids)
    counted_tokens = sum(assistant_mask)
    context_tokens = total_tokens - counted_tokens

    print(f"=== Trajectory Loss-Mask Summary ({args.model}) ===")
    print(f"Messages in trace : {len(messages)}")
    print(f"Total tokens      : {total_tokens}")
    print(f"Counted (mask=1)  : {counted_tokens} ({counted_tokens / total_tokens:.1%})")
    print(f"Masked  (mask=0)  : {context_tokens} ({context_tokens / total_tokens:.1%})\n")

    spans = group_mask_spans(input_ids, assistant_mask, tokenizer)
    for idx, (flag, n_tok, text) in enumerate(spans, start=1):
        tag = "LOSS  (mask=1, label=token_id)" if flag == 1 else "CTX   (mask=0, label=-100)    "
        preview = repr(text if len(text) <= 120 else text[:58] + " ... " + text[-52:])
        print(f"[{idx:02d}] {tag} | {n_tok:3d} tokens | {preview}")

    # Invariant checks
    counted_texts = [text for flag, _, text in spans if flag == 1]
    masked_texts = [text for flag, _, text in spans if flag == 0]
    assert all(t.endswith("<|im_end|>") for t in counted_texts), "Every counted assistant turn must include <|im_end|>!"
    assert not any("<tool_response>" in t for t in counted_texts), "Tool responses must never appear in mask=1 spans!"
    assert not any("<think>" in t for t in counted_texts), "Pre-filled empty <think> blocks must remain mask=0!"
    assert any("<tool_response>" in t for t in masked_texts), "Expected <tool_response> in masked context spans!"
    print("\n[verified] All mask invariants passed: <|im_end|> included in mask=1; <tool_response> and empty <think> masked out.")


if __name__ == "__main__":
    main()
