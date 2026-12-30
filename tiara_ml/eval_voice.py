"""Holdout voice-fidelity evaluator for Project Tiara.

Calls any OpenAI-compatible inference server (e.g. Ollama / llama-server on your
8GB VPS) against eval.jsonl and compares length, multi-bubble rate, and tone.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path


def _call_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict],
    api_key: str = "ollama",
    temperature: float = 0.7,
    max_tokens: int = 160,
) -> str:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


def evaluate_holdout(
    eval_path: Path,
    base_url: str,
    model: str,
    out_report: Path,
    limit: int = 20,
    api_key: str = "ollama",
) -> dict:
    records = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:limit]

    comparisons: list[dict] = []
    real_lengths: list[int] = []
    gen_lengths: list[int] = []
    real_multiline = 0
    gen_multiline = 0

    for rec in records:
        msgs = rec["messages"]
        prompt_msgs = msgs[:-1]
        real_reply = msgs[-1]["content"]
        gen_reply = _call_chat_completion(
            base_url=base_url, model=model, messages=prompt_msgs, api_key=api_key
        )

        real_lengths.append(len(real_reply))
        gen_lengths.append(len(gen_reply))
        if "\n" in real_reply:
            real_multiline += 1
        if "\n" in gen_reply:
            gen_multiline += 1

        comparisons.append(
            {
                "tier": rec.get("metadata", {}).get("tier", "unknown"),
                "prompt": prompt_msgs[-1]["content"],
                "real_reply": real_reply,
                "tiara_reply": gen_reply,
            }
        )

    n = max(len(comparisons), 1)
    summary = {
        "samples_evaluated": len(comparisons),
        "avg_real_chars": round(sum(real_lengths) / n, 1),
        "avg_tiara_chars": round(sum(gen_lengths) / n, 1),
        "real_multiline_rate": round(real_multiline / n, 2),
        "tiara_multiline_rate": round(gen_multiline / n, 2),
        "comparisons": comparisons,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Tiara's voice fidelity on eval.jsonl.")
    parser.add_argument("--eval-file", type=Path, default=Path("data/processed/eval.jsonl"))
    parser.add_argument("--base-url", type=str, default="http://localhost:11434/v1")
    parser.add_argument("--model", type=str, default="tiara-voice")
    parser.add_argument("--api-key", type=str, default="ollama")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("outputs/voice_eval_report.json"))
    args = parser.parse_args()

    report = evaluate_holdout(
        eval_path=args.eval_file,
        base_url=args.base_url,
        model=args.model,
        out_report=args.out,
        limit=args.limit,
        api_key=args.api_key,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "comparisons"}, indent=2))


if __name__ == "__main__":
    main()
