"""Complexity-conditioned sequential steering for Qwen3.

The token budget includes generated and injected tokens,
excluding the original prompt.
"""
from __future__ import annotations

import re


STEERING_PHRASES = (
    "[Think shorter]",
    "[Dont rethink]",
    "[Avoid repeating calculations]",
    "[Focus on the essential next step]",
    "[If solved, finish thinking and give the final boxed answer]",
)


def window_for_level(level):
    """Map MATH-500 difficulty to a generation interval."""
    match = re.fullmatch(
        r"(?:Level\s*)?([1-5])",
        str(level).strip(),
        re.I,
    )
    if not match:
        raise ValueError(f"Expected MATH level 1..5, got {level!r}")

    level = int(match[1])

    if level <= 2:
        return "easy", 200
    if level == 3:
        return "moderate", 300
    return "complex", 500


def adaptive_generate(
    runner,
    prompt_text,
    level,
    gen_kwargs,
    phrases=STEERING_PHRASES,
):
    """Generate one assistant sequence with sequential steering.

    runner.generate accepts token IDs and returns:
        (new_token_ids, input_token_count, finished)

    Gold answers are not used during generation.
    """
    complexity, window = window_for_level(level)
    budget = gen_kwargs["max_new_tokens"]

    if not isinstance(budget, int) or not 1 <= budget <= 32768:
        raise ValueError("max_new_tokens must be in 1..32768")

    if not phrases or any(
        not isinstance(p, str) or not p.strip()
        for p in phrases
    ):
        raise ValueError("Provide at least one nonempty steering phrase")

    prompt_ids = runner.tok.encode(
        prompt_text,
        add_special_tokens=False,
    )

    if len(prompt_ids) + budget > runner.context_limit:
        raise ValueError(
            f"Need {len(prompt_ids) + budget} context tokens, "
            f"but model limit is {runner.context_limit}. "
            "Increase supported context or reduce budget."
        )

    phrase_ids = [
        runner.tok.encode(
            "\n" + phrase + "\n",
            add_special_tokens=False,
        )
        for phrase in phrases
    ]

    if any(not ids for ids in phrase_ids):
        raise ValueError("A steering phrase encoded to no tokens")

    output = []
    events = []
    generated = 0
    injected = 0
    calls = 0
    thinking = True
    finished = False
    stop_reason = "budget"

    while len(output) < budget:
        remaining = budget - len(output)
        chunk_size = min(window, remaining) if thinking else remaining

        kwargs = dict(gen_kwargs, max_new_tokens=chunk_size)

        # Use a different deterministic seed for each continuation.
        if kwargs.get("seed") is not None:
            kwargs["seed"] += calls

        chunk, _, finished = runner.generate(
            prompt_ids + output,
            kwargs,
        )
        calls += 1
        chunk = list(chunk)

        if len(chunk) > chunk_size:
            raise RuntimeError("Backend exceeded requested token window")

        output.extend(chunk)
        generated += len(chunk)

        # Stop steering once thinking has ended.
        if runner.think_end_id in chunk:
            thinking = False

        if finished:
            stop_reason = "eos"
            break

        if not chunk:
            stop_reason = "empty_generation"
            break

        if len(chunk) < chunk_size:
            raise RuntimeError(
                "Backend stopped early without reporting completion"
            )

        if len(output) == budget:
            break

        if thinking:
            index = len(events) % len(phrases)
            ids = phrase_ids[index]

            # Near the cap, use the remaining budget without inserting
            # an incomplete instruction.
            if len(ids) + 1 >= budget - len(output):
                kwargs = dict(
                    gen_kwargs,
                    max_new_tokens=budget - len(output),
                )

                if kwargs.get("seed") is not None:
                    kwargs["seed"] += calls

                tail, _, finished = runner.generate(
                    prompt_ids + output,
                    kwargs,
                )
                calls += 1
                tail = list(tail)

                if len(tail) > kwargs["max_new_tokens"]:
                    raise RuntimeError("Backend exceeded remaining budget")

                output.extend(tail)
                generated += len(tail)

                if runner.think_end_id in tail:
                    thinking = False

                stop_reason = (
                    "eos"
                    if finished
                    else (
                        "budget"
                        if len(output) == budget
                        else "empty_generation"
                    )
                )
                break

            events.append({
                "phrase": phrases[index],
                "after_generated_tokens": generated,
                "trajectory_offset": len(output),
                "token_count": len(ids),
            })

            output.extend(ids)
            injected += len(ids)

    return output, len(prompt_ids), finished, {
        "complexity": complexity,
        "complexity_source": "dataset_level",
        "window_size": window,
        "generated_tokens": generated,
        "injected_tokens": injected,
        "injection_count": len(events),
        "injection_events": events,
        "generation_calls": calls,
        "stop_reason": stop_reason,
        "budget_tokens": budget,
    }