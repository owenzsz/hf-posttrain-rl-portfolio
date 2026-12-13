# Copyright 2020-2026 The HuggingFace Team (upstream reference: huggingface/training-agents-course).
# Adapted and documented for the hf-posttrain-rl-portfolio capstone under the Apache License 2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# /// script
# dependencies = [
#     "vllm==0.29.0",
#     "transformers==5.23.0",
#     "openai==3.63.0",
#     "datasets==5.2.0",
# ]
# ///

"""Unit 1 general-capability retention benchmark: paired GSM8K evaluation without tools.

Measures catastrophic forgetting after narrow coding post-training (SFT vs. GRPO) across the
first 500 problems of the GSM8K test split (3 samples/problem at temperature 1.0 by default),
reporting problem-by-problem paired differences and 5,000-draw 95% bootstrap intervals.

Example (paired retention check on HF Jobs with read-only model volume mount, zero tokens):
    hf jobs uv run \
      --flavor a100-large \
      --timeout 1h \
      -v hf://<username>/<trained-repo>:/models/trained:ro \
      04-training-agents-capstone/scripts/unit1_evaluate_retention.py \
      --models Qwen/Qwen3-1.7B /models/trained \
      --tokenizer Qwen/Qwen3-1.7B
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import random
import re
import statistics
import subprocess
import time
from itertools import combinations

from datasets import load_dataset
from openai import OpenAI

PROMPT_TEMPLATE = """Solve this math problem. Reason step by step, then give the final answer on the last line as "Answer: <number>".

{question}"""

TURN_STATS: list[tuple[int, bool]] = []
BOOTSTRAP_DRAWS = 5000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GSM8K retention check, paired against the base model.")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model IDs or mounted paths to evaluate in turn. Put the base model first.",
    )
    parser.add_argument("--num-problems", type=int, default=500, help="First N problems of GSM8K test (1,319 total).")
    parser.add_argument("--num-samples", type=int, default=3, help="Samples per problem, averaged per task.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--print-samples", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Tokenizer repository ID (e.g., Qwen/Qwen3-1.7B for fine-tuned checkpoints).",
    )
    return parser.parse_args()


def to_number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def final_number(answer: str) -> float | None:
    tagged = re.findall(r"Answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", answer)
    numbers = tagged or re.findall(r"-?[\d,]*\.?\d+", answer)
    return to_number(numbers[-1]) if numbers else None


def solve_one(client: OpenAI, model: str, problem: dict, args: argparse.Namespace) -> tuple[float, str]:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(question=problem["question"])}],
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    TURN_STATS.append((response.usage.completion_tokens, response.choices[0].finish_reason == "length"))
    answer = response.choices[0].message.content or ""
    predicted = final_number(answer)
    correct = predicted is not None and problem["reference"] is not None and abs(predicted - problem["reference"]) < 1e-6
    return float(correct), answer


def _server_ready(client: OpenAI) -> bool:
    try:
        client.models.list()
        return True
    except Exception:
        return False


def evaluate_model(model: str, problems: list, args: argparse.Namespace) -> list[float]:
    cmd = ["vllm", "serve", model, "--port", "8000", "--max-model-len", str(args.max_model_len)]
    if args.tokenizer:
        cmd += ["--tokenizer", args.tokenizer]
    server_log = open("vllm_server.log", "w", encoding="utf-8")
    env = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_USE_DEEP_GEMM": "0"}
    server = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT, env=env)
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
    try:
        for _ in range(120):
            time.sleep(10)
            if server.poll() is not None:
                break
            try:
                client.models.list()
                break
            except Exception:
                continue
        if server.poll() is not None or not _server_ready(client):
            with open("vllm_server.log", encoding="utf-8") as f:
                lines = f.readlines()
            print("".join(line for line in lines if "ERROR" in line or "Error" in line)[-6000:], flush=True)
            print("".join(lines[-15:]), flush=True)
            raise RuntimeError(f"vLLM server for {model} never came up")

        print(f"[eval] {model}: server up, evaluating {len(problems)} runs", flush=True)
        scores = [0.0] * len(problems)
        samples = []
        finished = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(solve_one, client, model, p, args): i for i, p in enumerate(problems)}
            for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
                i = futures[future]
                try:
                    scores[i], answer = future.result()
                    if len(samples) < args.print_samples:
                        samples.append((scores[i], problems[i], answer))
                except Exception as e:
                    print(f"[eval] problem failed: {type(e).__name__}: {e}", flush=True)
                finished.append(scores[i])
                if n % 250 == 0:
                    print(f"[eval] {model}: {n}/{len(problems)}, running mean {statistics.mean(finished):.4f}", flush=True)
        if TURN_STATS:
            tokens = statistics.mean(t for t, _ in TURN_STATS)
            truncated = sum(c for _, c in TURN_STATS)
            print(
                f"[eval] {model}: {tokens:.0f} tokens per answer on average, "
                f"{truncated} of {len(TURN_STATS)} cut at --max-tokens",
                flush=True,
            )
        for score, problem, answer in samples:
            print(f"\n[sample] {model} correct={score:.0f} reference={problem['reference']:g}\n{answer[-1500:]}", flush=True)
        return scores
    finally:
        server_log.close()
        server.terminate()
        server.wait(timeout=60)
        time.sleep(10)


def load_problems(num_problems: int) -> list[dict]:
    test = load_dataset("openai/gsm8k", "main", split="test")
    problems = []
    for i in range(min(num_problems, len(test))):
        reference = to_number(test[i]["answer"].split("####")[-1].strip())
        problems.append({"task_id": i, "question": test[i]["question"], "reference": reference})
    return problems


def bootstrap_ci(values: list[float], rng: random.Random, draws: int = BOOTSTRAP_DRAWS):
    k = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=k)) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1], means


def per_problem(problems: list, scores: list[float]) -> dict[int, float]:
    by: dict[int, list[float]] = {}
    for p, score in zip(problems, scores):
        by.setdefault(p["task_id"], []).append(score)
    return {t: statistics.mean(s) for t, s in by.items()}


def compare(results: dict[str, dict[int, float]], seed: int = 0) -> None:
    rng = random.Random(seed)
    print("\n[compare] paired differences (same problems, same job), later model minus earlier", flush=True)
    for a, b in combinations(results, 2):
        ta, tb = results[a], results[b]
        common = sorted(set(ta) & set(tb))
        diffs = [tb[t] - ta[t] for t in common]
        lo, hi, draws = bootstrap_ci(diffs, rng)
        p_above = sum(d > 0 for d in draws) / len(draws)
        better, worse = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        print(
            f"[compare] {b} - {a}: {statistics.mean(diffs):+.4f} [{lo:+.4f}, {hi:+.4f}], "
            f"share of draws above 0 {p_above:.3f}, "
            f"problems better/worse/tied {better}/{worse}/{len(common) - better - worse}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    test = load_problems(args.num_problems)
    print(f"[eval] problem set: GSM8K test, first {len(test)} problems", flush=True)
    problems = test * args.num_samples

    results: dict[str, float] = {}
    by_problem: dict[str, dict[int, float]] = {}
    for model in args.models:
        TURN_STATS.clear()
        start = time.time()
        scores = evaluate_model(model, problems, args)
        print(f"[eval] {model}: evaluated in {(time.time() - start) / 60:.1f} min", flush=True)
        results[model] = statistics.mean(scores)
        by_problem[model] = per_problem(problems, scores)
        print(f"[eval] RESULT {model}: GSM8K accuracy = {results[model]:.4f}", flush=True)

    print("\n[eval] FINAL COMPARISON", flush=True)
    for model, score in results.items():
        print(f"  {model}: {score:.4f}", flush=True)
    if len(by_problem) > 1:
        compare(by_problem)


if __name__ == "__main__":
    main()
