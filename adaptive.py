"""Candidate-aware efficiency steering. Accuracy and savings are unverified.

Same runner contract and return tuple as the supplied adaptive_generate.
Use a Qwen3 thinking-enabled chat-template prompt. Budget counts generated
and injected tokens, excluding the prompt. No gold answers are consulted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

STEERING_PHRASES = (
    "A candidate answer is available. Make one concise check against the "
    "original conditions. If it passes, finish thinking and give the final "
    "boxed answer, preserving required bases, units, signs, domains, and "
    "all requested solutions. If it fails or is incomplete, correct it "
    "before answering.",
)
LOOP_PHRASE = (
    "Continue from the established results rather than repeating them. "
    "Resolve the remaining uncertainty with a concise new step. Verify "
    "the answer against the original conditions before finishing."
)



@dataclass(frozen=True)
class Policy:
    # Untuned conservative defaults; calibrate on a separate development set.
    warmup_tokens: int = 768
    check_interval: int = 384
    lookback_tokens: int = 2048
    repeated_words: int = 40
    minimum_tail_tokens: int = 512
    enable_steering: bool = True  # False is the matched chunk-only ablation.

    def __post_init__(self):
        for name in ('warmup_tokens', 'check_interval', 'lookback_tokens',
                     'repeated_words', 'minimum_tail_tokens'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')


def repeated_passage(text, width=40):
    """Detect a repeated, nonoverlapping word span; not a correctness score.

    Keep numbers, signs and notation intact to avoid treating different
    calculations as identical. The caller separately checks sentence or paragraph boundaries.
    """
    words = text.split()
    seen = {}
    for i in range(len(words) - width + 1):
        key = tuple(words[i:i + width])
        if key in seen and i - seen[key] >= width:
            return True
        seen.setdefault(key, i)
    return False


def has_boxed_candidate(text):
    """Only a syntactic cue: a complete box does not establish correctness."""
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth = 1
        for i in range(start, len(text)):
            # Ignore escaped braces in LaTeX set notation.
            if text[i] in "{}":
                backslashes = 0
                j = i - 1
                while j >= 0 and text[j] == "\\":
                    backslashes += 1
                    j -= 1
                if backslashes % 2:
                    continue
                depth += 1 if text[i] == "{" else -1
                if depth == 0:
                    if text[start:i].strip():
                        return True
                    break
    return False


def at_boundary(text):
    return bool(re.search(r"(?:[.!?]\s+|\n\s*\n)$", text))


def _generate(runner, prompt_text, level, gen_kwargs, phrases, policy, hf):
    budget = gen_kwargs['max_new_tokens']
    if type(budget) is not int or not 1 <= budget <= 32768:
        raise ValueError('max_new_tokens must be in 1..32768')
    if gen_kwargs.get('num_beams', 1) != 1 or gen_kwargs.get('num_return_sequences', 1) != 1:
        raise ValueError('Only one sequence is supported')
    if not phrases or any(not isinstance(p, str) or not p.strip() for p in phrases):
        raise ValueError('Provide nonempty steering phrases')
    # Exactly one intervention maximum. Never cycle compression instructions.
    instruction = runner.tok.encode('\n' + phrases[0] + '\n', add_special_tokens=False)
    if not instruction:
        raise ValueError('Steering instruction encoded to no tokens')
    prompt = runner.tok.encode(prompt_text, add_special_tokens=False)
    if len(prompt) + budget > runner.context_limit:
        raise ValueError('Prompt plus output budget exceeds model context length')
    out, events = [], []
    calls = generated = injected = 0
    thinking, finished = True, False
    reason = 'budget'
    seed = gen_kwargs.get('seed')
    while len(out) < budget:
        remaining = budget - len(out)
        # Stop chunking after intervention or the model's own thinking close.
        limit = (policy.warmup_tokens if calls == 0 else policy.check_interval)
        size = min(remaining, limit) if thinking and not events else remaining
        kwargs = dict(gen_kwargs, max_new_tokens=size)
        if seed is not None:
            if hf and calls:
                # Preserve torch RNG state; the supplied cache runner otherwise
                # reseeds on every call. This is NOT a guarantee of bitwise
                # equality with monolithic generation on all backends.
                kwargs.pop('seed', None)
            elif not hf:
                # Stateless backends use a reproducible seed per request.
                kwargs['seed'] = (seed + calls) % (2 ** 32)
        chunk, _, finished = runner.generate(prompt + out, kwargs)
        calls += 1
        chunk = list(chunk)
        if len(chunk) > size:
            raise RuntimeError('Backend exceeded requested token window')
        out.extend(chunk)
        generated += len(chunk)
        if runner.think_end_id in chunk:
            thinking = False
        if finished:
            reason = 'eos'
            break
        if not chunk:
            reason = 'empty_generation'
            break
        if len(chunk) < size:
            raise RuntimeError('Backend stopped early without reporting completion')
        if (thinking and not events and policy.enable_steering
                and generated >= policy.warmup_tokens
                and budget - len(out) >= len(instruction) + policy.minimum_tail_tokens):
            tail = runner.tok.decode(out[-policy.lookback_tokens:], skip_special_tokens=False)
            trigger = None
            selected = instruction
            if at_boundary(tail):
                if has_boxed_candidate(tail):
                    trigger = 'boxed_candidate_then_verify'
                elif repeated_passage(tail, policy.repeated_words):
                    trigger = 'repeated_passage'
                    selected = runner.tok.encode(
                        '\n' + LOOP_PHRASE + '\n', add_special_tokens=False
                    )
            if (trigger and selected and budget - len(out)
                    >= len(selected) + policy.minimum_tail_tokens):
                events.append(dict(
                    phrase=phrases[0] if trigger == 'boxed_candidate_then_verify' else LOOP_PHRASE,
                    after_generated_tokens=generated,
                    trajectory_offset=len(out), token_count=len(selected),
                    trigger=trigger,
                ))
                out.extend(selected)
                injected += len(selected)

    return out, len(prompt), bool(finished), dict(
        adaptive_implementation='candidate_aware_balanced_v3',
        complexity_source='unused', dataset_level=level,
        window_size=policy.check_interval,
        generated_tokens=generated, injected_tokens=injected,
        injection_count=len(events), injection_events=events,
        generation_calls=calls, stop_reason=reason, budget_tokens=budget,
        thinking_ended=not thinking, steering_enabled=policy.enable_steering,
        rng_policy='seed_once' if hf else 'seed_per_request',
    )


def adaptive_generate(runner, prompt_text, level, gen_kwargs,
                      phrases=STEERING_PHRASES, *, policy=None):
    """Drop-in entry point. Level is logged, never used to restrict reasoning.

    HF calls reuse the supplied cache adapter; other runners keep their own
    generation implementation. Custom phrases use ONLY their first entry.
    """
    policy = Policy() if policy is None else policy
    hf = hasattr(runner, 'model') and hasattr(runner, 'torch')
    active = _CachedHFRunner(runner) if hf else runner
    try:
        result = _generate(active, prompt_text, level, gen_kwargs, phrases, policy, hf)
        if hf:
            result[3]['cache_reused_calls'] = active.reused_calls
        return result
    finally:
        if hf:
            active.clear()


class _CachedHFRunner:
    """One question's HF cache; delegate all other attributes to the runner.

    Keep full token IDs for generate's logits processors and output slicing.
    Transformers uses the supplied cache length to forward only uncached IDs.
    This includes the last sampled token and any newly inserted instruction.
    """

    def __init__(self, runner):
        self.runner = runner
        self.past_key_values = None
        self.previous_sequence = []
        self.reused_calls = 0

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def clear(self):
        self.past_key_values = None
        self.previous_sequence = []

    def generate(self, token_ids, gen_kwargs):
        torch = self.runner.torch
        model = self.runner.model
        kwargs = dict(gen_kwargs)
        seed = kwargs.pop("seed", None)
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        token_ids = list(token_ids)
        n_input = len(token_ids)
        if n_input + kwargs["max_new_tokens"] > self.context_limit:
            raise ValueError("Prompt plus output budget exceeds model context length")
        if kwargs.get("num_beams", 1) != 1 or kwargs.get("num_return_sequences", 1) != 1:
            raise ValueError("Cached adaptive generation supports one sequence only")

        if self.past_key_values is not None:
            if token_ids[:len(self.previous_sequence)] != self.previous_sequence:
                raise ValueError("Continuation changed the cached prefix")
            cached = int(self.past_key_values.get_seq_length())
            if not 0 < cached < n_input:
                raise RuntimeError(f"Invalid cache length {cached} for {n_input} input tokens")
            kwargs["past_key_values"] = self.past_key_values
            self.reused_calls += 1

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=model.device)
        # Use the full mask: cached prefix + all uncached tokens.
        attention_mask = torch.ones_like(input_ids)
        kwargs.update(
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=False,
            output_attentions=False,
            output_hidden_states=False,
            pad_token_id=(self.tok.pad_token_id if self.tok.pad_token_id is not None
                          else self.tok.eos_token_id),
        )
        with torch.inference_mode():
            result = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs,
            )

        cache = getattr(result, "past_key_values", None)
        if cache is None or not hasattr(cache, "get_seq_length"):
            raise RuntimeError(
                "The HF model did not return a reusable Cache object. "
                "Check your Transformers version and Qwen3 configuration. "
                "Validate cache compatibility with your installed Transformers version."
            )
        sequence = result.sequences[0].tolist()
        if sequence[:n_input] != token_ids:
            raise RuntimeError("Generation did not preserve the supplied token prefix")
        self.past_key_values = cache
        self.previous_sequence = sequence
        new_ids = sequence[n_input:]
        return new_ids, n_input, bool(new_ids and new_ids[-1] in self.stop_ids)

