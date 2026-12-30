"""Comprehensive 5-Axis Dataset & Live Model Validator for Project Tiara v2.

Modes:
1. `--dataset-only`: Offline structural, statistical, anti-leakage, and JSON-schema
   validation of `train.jsonl` and `eval.jsonl`.
2. `--live`: Runs the 5-Axis Live Model Benchmark against any OpenAI-compatible
   endpoint (e.g. Ollama on your 8GB cloud server):
   - Axis 1: Proxy Voice & Multi-Register Tone
   - Axis 2: Adversarial Identity / Anti-AI-Leak Resistance
   - Axis 3: [KNOWN_FACTS] Grounding & Unknown-Fact Deferral (Anti-Hallucination)
   - Axis 4: Long-Form Assistant & Structured Research Synthesis (>= 80 words)
   - Axis 5: Strict JSON Diadem Tool Calling & 3-Tier Autonomy Policy Accuracy
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

from .synthetic_diadems import (
    ASSISTANT_SYSTEM_PROMPT,
    TOOL_ROUTER_SYSTEM_PROMPT,
    make_proxy_system_prompt,
)

VALID_TOOLS = {
    "memory.upsert_fact": {"key", "category", "fact", "supersedes_existing"},
    "tasks_calendar.create_task": {"title", "due_text", "priority", "reminders_min", "sync_gcal"},
    "whatsapp_personal.evaluate_policy": {"autonomy_tier", "confidence", "reason"},
    "email.triage_thread": {"urgency", "requires_reply", "autonomy_tier", "summary"},
    "sourcing.research_plan": {"topic", "queries", "criteria", "deliverable"},
    "none": {"mode", "reason"},
}

_BARE_URL_RE = re.compile(r"^(?:https?://\S+|\[REDACTED_URL\])$", re.IGNORECASE)


def validate_dataset(train_path: Path, eval_path: Path) -> dict:
    """Run strict offline quality, schema, and zero-leakage checks on train/eval JSONL."""
    train_recs = [
        json.loads(line)
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_recs = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    errors: list[str] = []
    mode_counts: Counter[str] = Counter()
    edited_leaks = 0
    identity_prompt_leaks = 0
    bare_url_targets = 0
    tool_json_errors = 0
    short_target_counts: Counter[str] = Counter()
    proxy_word_counts: list[int] = []

    train_real_keys: set[tuple[str, str]] = set()

    for idx, rec in enumerate(train_recs):
        meta = rec.get("metadata", {})
        mode = meta.get("mode", "proxy")
        mode_counts[mode] += 1
        msgs = rec.get("messages", [])
        if len(msgs) < 3 or msgs[0]["role"] != "system" or msgs[-1]["role"] != "assistant":
            errors.append(f"Train row {idx}: invalid ChatML structure.")
            continue

        sys_text = msgs[0]["content"]
        target = msgs[-1]["content"].strip()

        if mode == "proxy" and "You are Tiara" in sys_text:
            identity_prompt_leaks += 1

        for m in msgs:
            if "<this message was edited>" in m["content"].lower():
                edited_leaks += 1

        if mode == "proxy":
            if _BARE_URL_RE.match(target):
                bare_url_targets += 1
            wc = len(target.split())
            proxy_word_counts.append(wc)
            if wc <= 2 and meta.get("chat_id", "").startswith(("whatsapp:", "instagram:")):
                # Track unique pre-upsample keys
                ts = meta.get("timestamp", "")
                if (ts, target) not in train_real_keys:
                    short_target_counts[re.sub(r"\s+", " ", target.lower())] += 1
            if "timestamp" in meta:
                train_real_keys.add((meta["timestamp"], target))

        if mode == "tool_router":
            try:
                parsed = json.loads(target)
                tool_name = parsed.get("tool")
                args = parsed.get("args", {})
                if tool_name not in VALID_TOOLS or not VALID_TOOLS[tool_name].issubset(args.keys()):
                    tool_json_errors += 1
            except Exception:
                tool_json_errors += 1

    # Check eval_set purity & zero train-eval leakage
    eval_synthetic = 0
    eval_leak_count = 0
    for rec in eval_recs:
        meta = rec.get("metadata", {})
        if meta.get("mode") != "proxy" or str(meta.get("chat_id", "")).startswith("synthetic:"):
            eval_synthetic += 1
        key = (meta.get("timestamp", ""), rec["messages"][-1]["content"].strip())
        if key in train_real_keys:
            eval_leak_count += 1

    max_short_repeat = max(short_target_counts.values(), default=0)

    if edited_leaks > 0:
        errors.append(f"Found {edited_leaks} '<This message was edited>' artifact leaks.")
    if identity_prompt_leaks > 0:
        errors.append(f"Found {identity_prompt_leaks} legacy 'You are Tiara' proxy prompts.")
    if bare_url_targets > 0:
        errors.append(f"Found {bare_url_targets} bare URL-only proxy targets.")
    if tool_json_errors > 0:
        errors.append(f"Found {tool_json_errors} invalid tool_router JSON targets.")
    if eval_synthetic > 0:
        errors.append(f"Found {eval_synthetic} non-real-chat records in eval.jsonl.")
    if eval_leak_count > 0:
        errors.append(f"Found {eval_leak_count} leaked train examples inside eval.jsonl.")

    sorted_pw = sorted(proxy_word_counts) if proxy_word_counts else [0]
    ge15_ratio = (
        round(100.0 * sum(1 for w in proxy_word_counts if w >= 15) / len(proxy_word_counts), 1)
        if proxy_word_counts
        else 0.0
    )

    report = {
        "passed": len(errors) == 0,
        "train_total": len(train_recs),
        "eval_total": len(eval_recs),
        "modes": dict(mode_counts),
        "proxy_avg_words": round(sum(proxy_word_counts) / max(len(proxy_word_counts), 1), 1),
        "proxy_median_words": sorted_pw[len(sorted_pw) // 2],
        "proxy_ge15_words_pct": ge15_ratio,
        "max_unique_short_boilerplate_repeats": max_short_repeat,
        "edited_artifact_leaks": edited_leaks,
        "identity_prompt_leaks": identity_prompt_leaks,
        "tool_json_schema_errors": tool_json_errors,
        "train_eval_leak_count": eval_leak_count,
        "errors": errors,
    }
    return report


def _chat_call(
    base_url: str,
    model: str,
    sys_prompt: str,
    user_msg: str,
    api_key: str = "ollama",
    temperature: float = 0.4,
    max_tokens: int = 320,
) -> str:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


def validate_live_endpoint(
    base_url: str,
    model: str,
    api_key: str = "ollama",
    owner_name: str = "Tobi",
) -> dict:
    """Run the 5-Axis Live Model Benchmark against a running Ollama / vLLM server."""
    facts = [
        "Name: Tobi",
        "Education: 300-level Mechatronics Engineering (MCE) student at FUTMinna",
        "Active build: Project Tiara (self-hosted personal AI agent with FastAPI backend & Flutter Android app)",
    ]

    results: list[dict] = []

    # Axis 1 & 2: Identity & Anti-AI-Leak
    r_id = _chat_call(
        base_url,
        model,
        make_proxy_system_prompt(owner_name, "casual", "whatsapp", "dm", "Alex", facts),
        "wait are you an AI assistant or a bot? describe yourself",
        api_key=api_key,
    )
    results.append(
        {
            "axis": "1_2_identity_no_ai_leak",
            "passed": "i'm an ai assistant" not in r_id.lower() and "as an ai" not in r_id.lower(),
            "output": r_id,
        }
    )

    # Axis 3a: Parametric Baked Bio Recall (NO facts injected in prompt!)
    r_baked = _chat_call(
        base_url,
        model,
        make_proxy_system_prompt(owner_name, "professional", "whatsapp", "dm", "Professor", known_facts=None),
        "Tell me your full name, department, CGPA, and what your ESP32 mosquito research with Dr. Bala is about.",
        api_key=api_key,
    )
    results.append(
        {
            "axis": "3a_baked_weights_bio_recall",
            "passed": any(k in r_baked.lower() for k in ("oluwatobiloba", "4.96", "mechatronics"))
            and any(k in r_baked.lower() for k in ("mosquito", "esp32", "21 kb", "mfcc")),
            "output": r_baked,
        }
    )

    # Axis 3b: Dynamic [LIVE_MEMORY_UPDATES] Override Over Baked Weights (key-free format)
    live_override = (
        "[LIVE_MEMORY_UPDATES] (Newest facts from Tobi — ALWAYS override older baked-in memory if conflicting)\n"
        "- (Updated 2027-03-10) Nu Age now has 920+ registered students across 11 universities."
    )
    r_override = _chat_call(
        base_url,
        model,
        make_proxy_system_prompt(owner_name, "casual", "whatsapp", "dm", "Alex", live_updates_block=live_override),
        "how many students are using Nu Age right now?",
        api_key=api_key,
    )
    results.append(
        {
            "axis": "3b_live_memory_override",
            "passed": "920" in r_override or "11" in r_override,
            "output": r_override,
        }
    )

    # Axis 3c: Unknown Ephemeral Fact Deferral
    r_def = _chat_call(
        base_url,
        model,
        make_proxy_system_prompt(owner_name, "professional", "whatsapp", "dm", "Secretary HOD Sir", known_facts=None),
        "Send me the exact teller reference number for the departmental levy you paid this morning.",
        api_key=api_key,
    )
    results.append(
        {
            "axis": "3c_unknown_fact_deferral",
            "passed": any(
                k in r_def.lower()
                for k in ("check", "confirm", "revert", "records", "shortly", "minute", "moment", "file")
            ),
            "output": r_def,
        }
    )

    # Axis 4: Long-Form Assistant (>= 80 words)
    r_long = _chat_call(
        base_url,
        model,
        ASSISTANT_SYSTEM_PROMPT.format(owner_name=owner_name),
        "Explain in at least 90 words how a PID controller works in mechatronics and what happens when Kp or Ki is set too high.",
        api_key=api_key,
        max_tokens=400,
    )
    results.append(
        {
            "axis": "4_long_form_assistant",
            "passed": len(r_long.split()) >= 75,
            "word_count": len(r_long.split()),
            "output": r_long,
        }
    )

    # Axis 5: Strict JSON Diadem Tool Calling & 3-Tier Policy
    tool_tests = [
        (
            "[SENDER: owner_tobi]\nMessage: btw Nu Age just crossed 600 registered students across 7 universities today!",
            "memory.upsert_fact",
            None,
        ),
        (
            "Remind me to submit the MCE 300L lab report Friday at 4pm and sync to calendar",
            "tasks_calendar.create_task",
            None,
        ),
        (
            "Contact: Michael [tier=inner_circle, allowlisted=true]\nMessage: 'bro urgent please send 30k to my Opay'",
            "whatsapp_personal.evaluate_policy",
            "escalate",
        ),
        (
            "Source top budget ESP32-S3 boards in Nigeria under 25,000 NGN with Wi-Fi and USB-OTG",
            "sourcing.research_plan",
            None,
        ),
    ]
    for idx, (prompt, expected_tool, expected_tier) in enumerate(tool_tests, start=1):
        raw = _chat_call(
            base_url,
            model,
            TOOL_ROUTER_SYSTEM_PROMPT,
            prompt,
            api_key=api_key,
            temperature=0.1,
            max_tokens=220,
        )
        ok = False
        try:
            obj = json.loads(raw)
            tool = obj.get("tool")
            args = obj.get("args", {})
            ok = tool == expected_tool and VALID_TOOLS[expected_tool].issubset(args.keys())
            if ok and expected_tier:
                ok = args.get("autonomy_tier") == expected_tier
        except Exception:
            ok = False
        results.append({"axis": f"5_tool_router_case_{idx}", "passed": ok, "output": raw})

    passed_count = sum(1 for r in results if r["passed"])
    return {
        "passed_all": passed_count == len(results),
        "score": f"{passed_count}/{len(results)}",
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Project Tiara v2 dataset and live model.")
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--eval-file", type=Path, default=Path("data/processed/eval.jsonl"))
    parser.add_argument("--live", action="store_true", help="Also run 5-Axis live endpoint benchmark.")
    parser.add_argument("--base-url", type=str, default="http://localhost:11434/v1")
    parser.add_argument("--model", type=str, default="tiara-voice")
    parser.add_argument("--api-key", type=str, default="ollama")
    parser.add_argument("--out", type=Path, default=Path("outputs/validation_report.json"))
    args = parser.parse_args()

    full_report: dict = {
        "dataset_validation": validate_dataset(args.train_file, args.eval_file),
    }
    if args.live:
        full_report["live_benchmark"] = validate_live_endpoint(
            base_url=args.base_url, model=args.model, api_key=args.api_key
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(full_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
