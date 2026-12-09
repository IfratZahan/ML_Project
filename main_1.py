#!/usr/bin/env python
"""MATH-500 x Qwen3 comparison: no-thinking vs thinking."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from math_eval import grade

METHODS = ["no_think", "think"]
USER_SUFFIX = "\n\nPut your final answer within \\boxed{}."
SYSTEM_PROMPT = (
    "Understand the problem. Compute if necessary. Verify if necessary. "
    "Then stop. Do not re-verify."
)


def build_messages(question: str, system_prompt: str | None = None):
    user = {"role": "user", "content": question.strip() + USER_SUFFIX}
    if system_prompt:
        return [
            {"role": "system", "content": system_prompt.strip()},
            user,
        ]
    return [user]


def method_config(method: str, system_prompt: str):
    if method == "no_think":
        return False, None
    if method == "think":
        return True, None
    raise ValueError(f"Unknown method: {method}")


def split_think(out_ids, think_start_id, think_end_id, enable_thinking):
    if think_end_id is not None and think_end_id in out_ids:
        end_index = len(out_ids) - 1 - out_ids[::-1].index(think_end_id)
        thinking_ids = out_ids[:end_index]
        if (
            thinking_ids
            and think_start_id is not None
            and thinking_ids[0] == think_start_id
        ):
            thinking_ids = thinking_ids[1:]
        return thinking_ids, out_ids[end_index + 1:], True
    if enable_thinking:
        return out_ids, [], False
    return [], out_ids, True


class BaseRunner:
    def _init_ids(self):
        self.think_start_id = self.tok.convert_tokens_to_ids("<think>")
        self.think_end_id = self.tok.convert_tokens_to_ids("</think>")
        unk_id = self.tok.unk_token_id
        if self.think_end_id is None or self.think_end_id == unk_id:
            raise ValueError("Tokenizer has no valid </think> token")
        self.stop_ids = {self.tok.eos_token_id, self.tok.pad_token_id}
        self.stop_ids.discard(None)

    def build_prompt(self, messages, enable_thinking):
        return self.tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def count_tokens(self, text):
        return len(self.tok(text).input_ids)

    def _trim(self, ids):
        ids = list(ids)
        finished = bool(ids) and ids[-1] in self.stop_ids
        while ids and ids[-1] in self.stop_ids:
            ids.pop()
        return ids, finished

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True).strip()


class HFRunner(BaseRunner):
    def __init__(self, model_name, dtype="auto", device_map="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device_map,
        )
        self.model.eval()
        self._init_ids()

    def generate(self, text, gen_kwargs):
        kwargs = dict(gen_kwargs)
        seed = kwargs.pop("seed", None)
        if seed is not None:
            self.torch.manual_seed(seed)
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(seed)

        inputs = self.tok([text], return_tensors="pt").to(self.model.device)
        n_prompt_tokens = inputs.input_ids.shape[1]
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                pad_token_id=(
                    self.tok.pad_token_id
                    if self.tok.pad_token_id is not None
                    else self.tok.eos_token_id
                ),
                **kwargs,
            )
        ids, finished = self._trim(output[0][n_prompt_tokens:].tolist())
        return ids, n_prompt_tokens, finished


class VLLMRunner(BaseRunner):
    def __init__(self, model_name, max_model_len=40960, gpu_memory_utilization=0.90):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.llm = LLM(
            model=model_name,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self._init_ids()

    def generate(self, text, gen_kwargs):
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=gen_kwargs["temperature"],
            top_p=gen_kwargs["top_p"],
            top_k=gen_kwargs["top_k"],
            max_tokens=gen_kwargs["max_new_tokens"],
            seed=gen_kwargs.get("seed"),
        )
        request = self.llm.generate([text], params)[0]
        completion = request.outputs[0]
        ids, _ = self._trim(completion.token_ids)
        return ids, len(request.prompt_token_ids), completion.finish_reason == "stop"


def load_done(path: Path):
    done = set()
    valid = []
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        done.add((record["id"], record["method"]))
        valid.append(line)
    path.write_text(("\n".join(valid) + "\n") if valid else "", encoding="utf-8")
    return done


def append_result(path: Path, record: dict):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def run_all(runner, data, methods, args, outdir: Path):
    results_path = outdir / "results.jsonl"
    done = load_done(results_path)
    print(f"{len(done)} records already on disk in {results_path}", flush=True)

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
    }
    print("Decoding configuration:", gen_kwargs, flush=True)

    tally = {
        method: {"n": 0, "correct": 0, "tokens": 0}
        for method in methods
    }

    for query_index, row in enumerate(data, start=1):
        status_line = []
        for method in methods:
            key = (row["id"], method)
            if key in done:
                status_line.append(f"{method}=skip")
                continue

            enable_thinking, system_prompt = method_config(method, args.system_prompt)
            messages = build_messages(row["problem"], system_prompt)
            prompt_text = runner.build_prompt(messages, enable_thinking)

            system_prompt_tokens = 0
            if system_prompt is not None:
                baseline = runner.build_prompt(
                    build_messages(row["problem"], None),
                    enable_thinking,
                )
                system_prompt_tokens = (
                    runner.count_tokens(prompt_text) - runner.count_tokens(baseline)
                )

            start = time.time()
            out_ids, n_prompt_tokens, finished = runner.generate(
                prompt_text,
                gen_kwargs,
            )
            latency = time.time() - start

            thinking_ids, answer_ids, think_closed = split_think(
                out_ids,
                runner.think_start_id,
                runner.think_end_id,
                enable_thinking,
            )
            thinking_text = runner.decode(thinking_ids)
            answer_text = runner.decode(answer_ids)
            predicted_answer, correct = grade(answer_text, row["answer"])

            trajectory_tokens = len(thinking_ids) + len(answer_ids)
            record = {
                "query_index": query_index,
                "id": row["id"],
                "method": method,
                "question": row["problem"],
                "level": row.get("level"),
                "subject": row.get("subject"),
                "gold_answer": row["answer"],
                "pred_answer": predicted_answer,
                "correct": bool(correct),
                "enable_thinking": enable_thinking,
                "has_system_prompt": system_prompt is not None,
                "system_prompt": system_prompt or "",
                "thinking_tokens": len(thinking_ids),
                "answer_tokens": len(answer_ids),
                "trajectory_tokens": trajectory_tokens,
                "effective_total_tokens": trajectory_tokens,
                "total_tokens": trajectory_tokens,
                "prompt_tokens": n_prompt_tokens,
                "system_prompt_tokens": system_prompt_tokens,
                "think_closed": think_closed,
                "finished": finished,
                "latency_s": round(latency, 2),
                "thinking_text": thinking_text,
                "answer_text": answer_text,
            }
            append_result(results_path, record)
            done.add(key)

            values = tally[method]
            values["n"] += 1
            values["correct"] += int(correct)
            values["tokens"] += trajectory_tokens
            label = "OK" if correct else "X"
            status_line.append(
                f"{method}: {len(thinking_ids)}+{len(answer_ids)}="
                f"{trajectory_tokens}tok {label} {latency:.1f}s"
            )

        print(
            f"[q {query_index}/{len(data)}] {row['id']} | " + " | ".join(status_line),
            flush=True,
        )
        if query_index % args.report_every == 0:
            summaries = []
            for method, values in tally.items():
                if values["n"]:
                    summaries.append(
                        f"{method}={100 * values['correct'] / values['n']:.1f}%/"
                        f"{values['tokens'] / values['n']:.0f}tok"
                    )
            print("   running: " + "  ".join(summaries), flush=True)


def load_math500(limit=None, path=None):
    if path:
        rows = [
            json.loads(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        from datasets import load_dataset

        rows = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))

    data = []
    for index, row in enumerate(rows):
        data.append(
            {
                "id": row.get("unique_id") or f"math500-{index}",
                "problem": row["problem"],
                "answer": str(row["answer"]),
                "level": row.get("level"),
                "subject": row.get("subject"),
            }
        )
    return data[:limit] if limit is not None else data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    parser.add_argument("--method", default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--outdir", default="results_adaptive")
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report-every", type=int, default=1)
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    args = parser.parse_args()

    methods = METHODS if args.method == "all" else [
        value.strip() for value in args.method.split(",") if value.strip()
    ]
    unknown = [method for method in methods if method not in METHODS]
    if unknown:
        raise SystemExit(f"Unknown method(s): {unknown}; available: {METHODS}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.json").write_text(
        json.dumps(vars(args), indent=2),
        encoding="utf-8",
    )

    data = load_math500(args.limit, args.data_file)
    print(f"{len(data)} problems | model={args.model} | backend={args.backend}")
    print("Methods per query:", " -> ".join(methods))

    runner = VLLMRunner(args.model) if args.backend == "vllm" else HFRunner(args.model)
    run_all(runner, data, methods, args, outdir)
    print(f"\nDone. Results: {outdir / 'results.jsonl'}")


if __name__ == "__main__":
    main()

