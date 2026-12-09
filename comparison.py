#!/usr/bin/env python
"""MATH-500 x Qwen3: no-thinking, thinking, and adaptive steering.

Keep your existing baseline math_eval.py alongside this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from math_eval import grade
from adaptive_balanced import adaptive_generate

ADAPTIVE_VERSION = "candidate_aware_balanced_v3"

METHODS = ["no_think", "think", "adaptive"]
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
    if method in ("think", "adaptive"):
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
        self.stop_ids = {self.tok.eos_token_id}
        config = getattr(getattr(self, "model", None), "generation_config", None)
        eos = getattr(config, "eos_token_id", None)
        self.stop_ids.update(eos if isinstance(eos, list) else [eos])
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
        self.context_limit = self.model.config.max_position_embeddings
        self._init_ids()

    def generate(self, text, gen_kwargs):
        kwargs = dict(gen_kwargs)
        seed = kwargs.pop("seed", None)
        if seed is not None:
            self.torch.manual_seed(seed)
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(seed)

        if isinstance(text, list):
            input_ids = self.torch.tensor([text], dtype=self.torch.long, device=self.model.device)
            inputs = {"input_ids": input_ids, "attention_mask": self.torch.ones_like(input_ids)}
        else:
            inputs = self.tok([text], return_tensors="pt", add_special_tokens=False).to(self.model.device)
        n_prompt_tokens = inputs["input_ids"].shape[1]
        if n_prompt_tokens + kwargs["max_new_tokens"] > self.context_limit:
            raise ValueError("Prompt plus output budget exceeds model context length")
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
        ids = output[0][n_prompt_tokens:].tolist()
        return ids, n_prompt_tokens, bool(ids and ids[-1] in self.stop_ids)


class VLLMRunner(BaseRunner):
    def __init__(self, model_name, max_model_len=40960, gpu_memory_utilization=0.90):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.context_limit = max_model_len
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.llm = LLM(
            model=model_name,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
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
        prompt = {"prompt_token_ids": text} if isinstance(text, list) else text
        n = len(text) if isinstance(text, list) else len(self.tok.encode(text, add_special_tokens=False))
        if n + gen_kwargs["max_new_tokens"] > self.context_limit:
            raise ValueError("Prompt plus output budget exceeds model context length")
        request = self.llm.generate([prompt], params, use_tqdm=False)[0]
        completion = request.outputs[0]
        ids = list(completion.token_ids)
        return ids, len(request.prompt_token_ids), completion.finish_reason == "stop"


def load_records(path: Path):
    """Read only. Never silently discard or rewrite existing result lines."""
    records = {}
    if not path.exists():
        return records
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            key = (record["id"], record["method"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Invalid result at {path}:{number}. Existing file was not changed. "
                "Back up and repair the damaged line before resuming."
            ) from exc
        if key in records and records[key] != record:
            print(
                f"Warning: duplicate result for {key} at line {number}; "
                "using the last saved record.",
                flush=True,
            )
        records[key] = record
    return records


def load_done(path: Path):
    return set(load_records(path))


def append_result(path: Path, record: dict):
    # A valid final JSON record may lack a terminating newline.
    needs_newline = False
    if path.exists() and path.stat().st_size:
        with path.open("rb") as existing:
            existing.seek(-1, os.SEEK_END)
            needs_newline = existing.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as file:
        if needs_newline:
            file.write("\n")
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def run_all(runner, data, methods, args, outdir: Path):
    results_path = outdir / "comparison_methods.jsonl"
    records = load_records(results_path)
    done = set(records)
    report_path = outdir / "comparison_methods.txt"

    def report(message):
        print(message, flush=True)
        with report_path.open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")

    report(f"\n=== Comparison run: {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    report(f"{len(done)} records already on disk in {results_path}")

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
    }
    report("Decoding configuration: " + json.dumps(gen_kwargs))
    report(f"New adaptive results use {ADAPTIVE_VERSION}; saved results remain unchanged.")
    source_hashes = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("comparison.py", "adaptive_balanced.py")
    }
    append_result(outdir / "resume_runs.jsonl", {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "adaptive_implementation": ADAPTIVE_VERSION,
        "source_sha256": source_hashes,
        "existing_records": len(done),
    })

    active_ids = {row["id"] for row in data}

    def summarize():
        summary = {}
        report("\nMETHOD       N   ACCURACY   AVG TOKENS   AVG SECONDS")
        groups = {}
        for method in methods:
            selected = [r for (qid, m), r in records.items()
                        if m == method and qid in active_ids]
            if method != "adaptive":
                groups[method] = selected
            else:
                versions = sorted({r.get("adaptive_implementation", "legacy_unversioned")
                                   for r in selected})
                for version in versions:
                    cohort = [r for r in selected
                              if r.get("adaptive_implementation", "legacy_unversioned") == version]
                    groups[f"adaptive/{version}"] = cohort
                    # Paired summaries compare only questions present in BOTH methods.
                    for baseline in ("think", "no_think"):
                        pairs = [r for r in cohort if (r["id"], baseline) in records]
                        if pairs:
                            groups[f"paired/{version}/{baseline}"] = [
                                records[(r["id"], baseline)] for r in pairs]
                            groups[f"paired/{version}/adaptive_vs_{baseline}"] = pairs
        for method, selected in groups.items():
            n = len(selected)
            if not n:
                continue
            values = {
                "n": n,
                "correct": sum(int(r["correct"]) for r in selected),
                "accuracy_pct": 100 * sum(int(r["correct"]) for r in selected) / n,
                "avg_total_tokens": sum(r["total_tokens"] for r in selected) / n,
                "avg_latency_s": sum(r["latency_s"] for r in selected) / n,
            }
            summary[method] = values
            report(f"{method:<10} {n:>3} {values['accuracy_pct']:>9.2f}% "
                   f"{values['avg_total_tokens']:>12.1f} {values['avg_latency_s']:>13.2f}")
        (outdir / "comparison_methods_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")

    skipped_questions = 0
    for query_index, row in enumerate(data, start=1):
        if all((row["id"], method) in done for method in methods):
            skipped_questions += 1
            continue
        report(f"\n[Question {query_index}/{len(data)}] {row['id']} | level={row.get('level')}")
        for method in methods:
            key = (row["id"], method)
            if key in done:
                report(f"  {method}: loaded saved result")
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

            report(f"  Running {method}... (cap={args.max_new_tokens} tokens)")
            start = time.time()
            adaptive_meta = {}
            if method == "adaptive":
                out_ids, n_prompt_tokens, finished, adaptive_meta = adaptive_generate(
                    runner, prompt_text, row.get("level"), gen_kwargs,
                )
            else:
                out_ids, n_prompt_tokens, finished = runner.generate(prompt_text, gen_kwargs)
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

            trajectory_tokens = len(out_ids)  # Includes injected text and control/EOS tokens.
            record = {
                **adaptive_meta,
                "implementation_version": (
                    ADAPTIVE_VERSION if method == "adaptive" else "baseline_unchanged"
                ),
                "source_sha256": source_hashes,
                "generated_tokens": adaptive_meta.get("generated_tokens", len(out_ids)),
                "injected_tokens": adaptive_meta.get("injected_tokens", 0),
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

            records[key] = record
            report(f"  {method}: {'OK' if correct else 'WRONG'} | "
                   f"pred={predicted_answer!r} | tokens={trajectory_tokens} | "
                   f"time={latency:.2f}s")

        report("\nMETHOD     CORRECT   TOTAL TOKENS   INJECTED   SECONDS   PREDICTED ANSWER")
        for method in methods:
            r = records[(row["id"], method)]
            report(f"{method:<10} {str(r['correct']):<8} {r['total_tokens']:>12} "
                   f"{r.get('injected_tokens', 0):>10} {r['latency_s']:>9.2f}   "
                   f"{r['pred_answer']!r}")
        report(f"Gold answer: {row['answer']}")
        if query_index % args.report_every == 0:
            summarize()

    report(f"Skipped {skipped_questions} fully completed questions without generation.")
    report("\n=== FINAL SUMMARY (including resumed records) ===")
    summarize()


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
                "id": row.get("id") or row.get("unique_id") or f"math500-{index}",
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
    parser.add_argument("--outdir", default="comparison_methods")
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report-every", type=int, default=1)
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    parser.add_argument("--max-model-len", type=int, default=40960)
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 32768:
        parser.error("--max-new-tokens must be between 1 and 32768")
    if args.report_every < 1 or (args.limit is not None and args.limit < 1):
        parser.error("report-every and limit must be positive")

    methods = METHODS if args.method == "all" else [
        value.strip() for value in args.method.split(",") if value.strip()
    ]
    if not methods or len(set(methods)) != len(methods):
        parser.error("Specify one or more distinct methods")
    unknown = [method for method in methods if method not in METHODS]
    if unknown:
        raise SystemExit(f"Unknown method(s): {unknown}; available: {METHODS}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    # Refuse accidental mixing of experiments when resuming.
    config_path = outdir / "config.json"
    config = vars(args)
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise SystemExit("Configuration changed; choose a new --outdir")
    if (outdir / "comparison_methods.jsonl").exists() and not config_path.exists():
        raise SystemExit("Results exist without config.json; choose a new --outdir")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    data = load_math500(args.limit, args.data_file)
    print(f"{len(data)} problems | model={args.model} | backend={args.backend}")
    print("Methods per query:", " -> ".join(methods))

    done = load_done(outdir / "comparison_methods.jsonl")
    pending = [(index, row["id"], method)
               for index, row in enumerate(data, 1) for method in methods
               if (row["id"], method) not in done]
    if not pending:
        print("All requested question/method pairs are already saved. No model loaded.")
        return
    print(f"{len(pending)} missing results; first: question {pending[0][0]}, "
          f"{pending[0][1]}, method={pending[0][2]}")
    runner = VLLMRunner(args.model, max_model_len=args.max_model_len) if args.backend == "vllm" else HFRunner(args.model)
    run_all(runner, data, methods, args, outdir)
    print(f"\nDone. Results: {outdir / 'comparison_methods.jsonl'}")


if __name__ == "__main__":
    main()

