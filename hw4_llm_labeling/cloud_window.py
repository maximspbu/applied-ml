"""Measure one provider/model in a real, timestamped time window."""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from statistics import median, quantiles
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from benchmark import EN, LABELS, MINIMAL_OUTPUT, Example, parse_one, read_examples


def probe(endpoint: str, api_key: str, model: str, item: Example) -> dict:
    body = {
        "model": model,
        "max_completion_tokens": 64,
        "messages": [
            {"role": "system", "content": EN + "\n" + MINIMAL_OUTPUT},
            {"role": "user", "content": item.text},
        ],
    }
    http_request = Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    started = time.perf_counter()
    sampled_at = datetime.now().astimezone().isoformat()
    payload = {}
    try:
        with urlopen(http_request, timeout=60) as response:
            payload = json.load(response)
            status = response.status
            headers = response.headers
    except HTTPError as exc:
        status, headers = exc.code, exc.headers
        if status != 429 and status < 500:
            raise SystemExit(
                f"Provider returned HTTP {status}; verify model, API settings and credentials."
            ) from None
    except (URLError, TimeoutError):
        status, headers = None, {}
    elapsed = time.perf_counter() - started
    usage = payload.get("usage") or {}
    text = payload["choices"][0]["message"].get("content") if payload else None
    return {
        "id": item.id,
        "timestamp": sampled_at,
        "expected": item.label,
        "predicted": parse_one(text or ""),
        "status": status,
        "elapsed": elapsed,
        "model": payload.get("model"),
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "headers": {
            name.lower(): value
            for name, value in headers.items()
            if name.lower().startswith("x-ratelimit-")
            or name.lower() in {"retry-after", "openai-processing-ms"}
        },
    }


def summarize(rows: list[dict], input_price: float | None, output_price: float | None) -> dict:
    successful = [row for row in rows if row["status"] == 200]
    elapsed = [row["elapsed"] for row in successful]
    in_tokens = sum(row["input_tokens"] or 0 for row in successful)
    out_tokens = sum(row["output_tokens"] or 0 for row in successful)
    complete_usage = bool(successful) and all(
        row["input_tokens"] is not None and row["output_tokens"] is not None for row in successful
    )
    return {
        "requests": len(rows),
        "accuracy": sum(row["expected"] == row["predicted"] for row in rows) / len(rows),
        "rate_limited": sum(row["status"] == 429 for row in rows),
        "other_failed": sum(row["status"] not in (200, 429) for row in rows),
        "p50_success_seconds": median(elapsed) if elapsed else None,
        "p95_success_seconds": quantiles(elapsed, n=20, method="inclusive")[18] if len(elapsed) > 1 else None,
        "input_tokens": in_tokens if complete_usage else None,
        "output_tokens": out_tokens if complete_usage else None,
        "gross_cost_usd": (
            (input_price * in_tokens + output_price * out_tokens) / 1e6
            if complete_usage and input_price is not None and output_price is not None
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--window", required=True, help="Name this time window for later comparison.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--gap-seconds", type=float, default=1.0)
    parser.add_argument("--input-usd-per-million", type=float)
    parser.add_argument("--output-usd-per-million", type=float)
    args = parser.parse_args()
    if args.gap_seconds < 0:
        parser.error("--gap-seconds must be nonnegative")
    if any(
        price is not None and price < 0 for price in (args.input_usd_per_million, args.output_usd_per_million)
    ):
        parser.error("Token prices must be nonnegative")
    if not args.base_url.startswith("https://"):
        parser.error("--base-url must use HTTPS")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        parser.error("Set OPENAI_API_KEY in the environment.")
    splits = read_examples(Path(__file__).with_name("benchmark.tsv"))
    by_label = {label: [item for item in splits["test"] if item.label == label][:3] for label in LABELS}
    sample = [item for round_items in zip(*by_label.values(), strict=True) for item in round_items]
    rows = []
    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    for index, item in enumerate(sample):
        if index:
            time.sleep(args.gap_seconds)
        rows.append(probe(endpoint, api_key, args.model, item))
    summary = summarize(rows, args.input_usd_per_million, args.output_usd_per_million)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "window": args.window,
                "model": args.model,
                "endpoint": endpoint,
                "gap_seconds": args.gap_seconds,
                "summary": summary,
                "requests": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
