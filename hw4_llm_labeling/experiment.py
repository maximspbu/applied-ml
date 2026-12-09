"""Measure label quality, token usage and latency on an offline support benchmark."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
from typing import Any

from benchmark import (
    EN,
    EN_OUTPUT,
    LABEL_PATTERN,
    LABELS,
    MINIMAL_OUTPUT,
    RU,
    RU_OUTPUT,
    Example,
    parse_one,
    read_examples,
)
from gepa import optimize
from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from mlx_lm import load, stream_generate

MODELS = {
    "0.5B": ("mlx-community/Qwen2.5-0.5B-Instruct-4bit", "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"),
    "3B": ("mlx-community/Qwen2.5-3B-Instruct-4bit", "4f83f8f146fdf28b512a06562b671d7af4fab457"),
}
BATCH_OUTPUT = (
    "Treat messages independently. Return one line per message in the format number: label. No explanation."
)
REFLECT = """Improve the routing instructions using the examples and feedback below.
Preserve all five class names. Explain ambiguous cases briefly, and do not include benchmark messages.
Write only the improved instructions in triple backticks, in at most 115 words.

Current instructions:
<curr_param>

Examples:
<side_info>
"""


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float


@dataclass(frozen=True)
class Request:
    ids: list[str]
    gold: list[str]
    predicted: list[str]
    reply: Completion
    elapsed: float


class LocalModel:
    def __init__(self, size: str) -> None:
        self.name, revision = MODELS[size]
        self.model, self.tokenizer = load(self.name, revision=revision)

    def complete(self, system: str, user: str, max_tokens: int) -> Completion:
        start = perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True,
        )
        pieces = []
        for response in stream_generate(self.model, self.tokenizer, prompt, max_tokens=max_tokens):
            pieces.append(response.text)
        return Completion(
            "".join(pieces), response.prompt_tokens, response.generation_tokens, perf_counter() - start
        )


def request(
    model: LocalModel,
    examples: Sequence[Example],
    instruction: str,
    output: str,
    max_tokens: int,
    queued: Sequence[Example] = (),
) -> Request:
    started = perf_counter()
    for other in queued:
        model.complete(EN + "\n" + MINIMAL_OUTPUT, other.text, max_tokens=12)
    if len(examples) == 1 and output != BATCH_OUTPUT:
        reply = model.complete(instruction + "\n" + output, examples[0].text, max_tokens)
        labels = [parse_one(reply.text)]
    else:
        messages = "\n".join(f"{index}: {example.text}" for index, example in enumerate(examples, 1))
        reply = model.complete(instruction + "\n" + output, messages, max_tokens)
        parsed: dict[int, list[str]] = {}
        for index, label in re.findall(rf"(?im)^\s*(\d+)\s*:\s*({LABEL_PATTERN})[ .*]*$", reply.text):
            parsed.setdefault(int(index), []).append(label.lower())
        labels = [
            parsed[index][0] if len(parsed.get(index, [])) == 1 else "invalid"
            for index in range(1, len(examples) + 1)
        ]
    return Request(
        [example.id for example in examples],
        [example.label for example in examples],
        labels,
        reply,
        perf_counter() - started,
    )


class RoutingAdapter(GEPAAdapter[Example, dict[str, str], str]):
    def __init__(self, model: LocalModel) -> None:
        self.model = model
        self.calls: list[Completion] = []

    def evaluate(
        self,
        batch: list[Example],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[dict[str, str], str]:
        requests = [request(self.model, [item], candidate["guide"], MINIMAL_OUTPUT, 12) for item in batch]
        self.calls.extend(row.reply for row in requests)
        outputs = [row.predicted[0] for row in requests]
        return EvaluationBatch(
            outputs=outputs,
            scores=[float(output == item.label) for output, item in zip(outputs, batch, strict=True)],
            trajectories=[
                {"text": item.text, "predicted": output, "expected": item.label}
                for item, output in zip(batch, outputs, strict=True)
            ]
            if capture_traces
            else None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[dict[str, str], str],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        return {
            component: [
                {
                    "Input": trace["text"],
                    "Prediction": trace["predicted"],
                    "Expected label": trace["expected"],
                }
                for trace in (eval_batch.trajectories or [])
            ]
            for component in components_to_update
        }


def tune(
    small: LocalModel,
    large: LocalModel,
    splits: dict[str, list[Example]],
) -> tuple[str, dict[str, Any]]:
    adapter = RoutingAdapter(small)
    reflections: list[Completion] = []

    def reflect(prompt: str) -> str:
        response = large.complete(
            "You refine classification instructions from labeled examples.", prompt, 180
        )
        reflections.append(response)
        return response.text

    started = perf_counter()
    result = optimize(
        seed_candidate={"guide": EN},
        trainset=splits["train"],
        valset=splits["dev"],
        adapter=adapter,
        reflection_lm=reflect,
        reflection_prompt_template=REFLECT,
        reflection_minibatch_size=5,
        max_metric_calls=145,
        seed=42,
        skip_perfect_score=False,
    )
    if not reflections:
        raise RuntimeError("GEPA finished without calling the reflection model")
    return result.best_candidate["guide"], {
        "seconds": perf_counter() - started,
        "evaluations": len(adapter.calls),
        "reflections": len(reflections),
        "input_tokens": sum(call.input_tokens for call in adapter.calls + reflections),
        "output_tokens": sum(call.output_tokens for call in adapter.calls + reflections),
        "best_instruction": result.best_candidate["guide"],
        "dev_scores": result.val_aggregate_scores,
    }


def metrics(requests: Sequence[Request]) -> dict[str, float | int]:
    gold = [label for row in requests for label in row.gold]
    predicted = [label for row in requests for label in row.predicted]
    pairs = list(zip(gold, predicted, strict=True))
    f1 = [
        2
        * sum(expected == actual == label for expected, actual in pairs)
        / (gold.count(label) + predicted.count(label))
        for label in LABELS
    ]
    n_correct = sum(expected == actual for expected, actual in pairs)
    elapsed = [row.elapsed for row in requests]
    return {
        "requests": len(requests),
        "n": len(gold),
        "correct": n_correct,
        "accuracy": n_correct / len(gold),
        "macro_f1": sum(f1) / len(f1),
        "invalid": predicted.count("invalid"),
        "input_tokens": sum(row.reply.input_tokens for row in requests),
        "output_tokens": sum(row.reply.output_tokens for row in requests),
        "total_seconds": sum(elapsed),
        "median_request_seconds": median(elapsed),
        "p95_request_seconds": quantiles(elapsed, n=20, method="inclusive")[18],
        "seconds_per_label": sum(elapsed) / len(gold),
    }


def measure(
    test: list[Example],
    run: Callable[[Sequence[Example]], Request],
    batch_size: int = 1,
) -> list[Request]:
    return [run(test[start : start + batch_size]) for start in range(0, len(test), batch_size)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    splits = read_examples(Path(__file__).with_name("benchmark.tsv"))
    test = splits["test"]
    results: dict[str, Any] = {
        "started": datetime.now().astimezone().isoformat(),
        "models": MODELS,
        "experiments": {},
    }

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pending = args.out.with_suffix(args.out.suffix + ".tmp")
        pending.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(args.out)

    def record(name: str, rows: list[Request]) -> None:
        summary = metrics(rows)
        results["experiments"][name] = {"summary": summary, "requests": [asdict(row) for row in rows]}
        save()
        print(name, json.dumps(summary), flush=True)

    small, large = LocalModel("0.5B"), LocalModel("3B")
    for model in (small, large):
        model.complete(EN + "\n" + MINIMAL_OUTPUT, splits["train"][0].text, max_tokens=10)

    variants = [
        ("ru_0.5B", small, RU, RU_OUTPUT, 80, 1),
        ("en_0.5B", small, EN, EN_OUTPUT, 80, 1),
        ("minimal_0.5B", small, EN, MINIMAL_OUTPUT, 12, 1),
        ("en_3B", large, EN, EN_OUTPUT, 80, 1),
        ("minimal_3B", large, EN, MINIMAL_OUTPUT, 12, 1),
        ("batch_3B", large, EN, BATCH_OUTPUT, 90, 5),
    ]
    for name, model, instruction, output, limit, batch_size in variants:
        record(
            name,
            measure(
                test,
                partial(request, model, instruction=instruction, output=output, max_tokens=limit),
                batch_size,
            ),
        )
    optimized, results["optimization"] = tune(small, large, splits)
    record("gepa_0.5B", measure(test, lambda batch: request(small, batch, optimized, MINIMAL_OUTPUT, 12)))

    # Replay the same arrivals with an empty queue and with two actual earlier inference calls.
    queue_test = [item for label in LABELS for item in [x for x in test if x.label == label][:3]]
    background = splits["train"][:2]
    empty, busy = {}, {}
    for i, example in enumerate(queue_test):
        workloads = [(empty, ()), (busy, background)]
        if i % 2:
            workloads.reverse()
        for rows, queued in workloads:
            rows[example.id] = request(small, [example], EN, MINIMAL_OUTPUT, 12, queued=queued)
    record("empty_queue_0.5B", list(empty.values()))
    record("busy_queue_0.5B", list(busy.values()))
    results["finished"] = datetime.now().astimezone().isoformat()
    save()


if __name__ == "__main__":
    main()
