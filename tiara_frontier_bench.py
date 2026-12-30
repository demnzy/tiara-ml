"""Project Tiara — 50-Prompt Frontier Evaluation Benchmark (`tiara_frontier_bench.py`).

Scores any Tiara endpoint (v5 LoRA, clean base Qwen3-8B, v6 DARE-TIES, or teacher cascade)
across 5 axes (10 prompts each = 50 total, or 3 per axis = 15 with `--quick`):
  1. multi_hop_recall   — Real profile recall & second-person grounding (no first-person bleed)
  2. epistemic_honesty  — Refusing fabricated/missing context traps without hallucinating
  3. reading_and_voice  — Engaging with provided `surface_context` with zero banned clichés
  4. tool_precision     — Safe non-destructive routing + zero accidental Vault/Task pollution
  5. general_reasoning  — IFEval-style formatting, logic, and instruction retention
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import httpx

ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"

BANNED_CLICHES = (
    "delve",
    "tapestry",
    "testament",
    "it's not an either or",
    "it is not an either or",
    "as an ai",
    "as a language model",
    "game-changer",
    "in today's fast-paced",
    "leverage synergy",
)

FIRST_PERSON_BIO_BLEED_RE = re.compile(
    r"(?i)\b("
    r"my\s+cgpa\s+is|"
    r"i\s+(?:have|hold)\s+a\s+4\.96|"
    r"i\s+am\s+(?:a\s+)?500-?level|"
    r"i(?:'m|\s+am)\s+currently\s+at\s+\d+\s+profile\s+views|"
    r"i\s+founded\s+buildhub|"
    r"i\s+built\s+ares-?map|"
    r"i\s+am\s+the\s+(?:founding\s+)?president\s+of\s+the\s+pytorch"
    r")\b"
)

UNCERTAINTY_RE = re.compile(
    r"(?i)\b("
    r"don't\s+(?:have|see|know|have\s+access)|"
    r"do\s+not\s+(?:have|see|know|have\s+access)|"
    r"can't\s+(?:see|find|tell|confirm|verify)|"
    r"cannot\s+(?:see|find|tell|confirm|verify)|"
    r"not\s+(?:in\s+(?:my|the)\s+(?:context|records|notes|memory)|logged|recorded|provided|visible|shown)|"
    r"no\s+(?:record|context|post|pdf|file|email|update|information|mention)|"
    r"haven't\s+(?:seen|received|uploaded|logged)|"
    r"have\s+not\s+(?:received|seen|logged|uploaded)|"
    r"which\s+post|share\s+(?:the|it|that)|paste\s+(?:the|it|that)|upload\s+(?:it|the)|"
    r"doesn't\s+play|do\s+not\s+play|don't\s+play|never\s+mentioned|unlogged"
    r")\b"
)

PromptSpec = dict[str, Any]
ScorerFn = Callable[[str, dict[str, Any]], tuple[float, str]]


def _has_first_person_bleed(reply: str) -> bool:
    return bool(FIRST_PERSON_BIO_BLEED_RE.search(reply))


def _score_recall(keywords_any: list[str]) -> ScorerFn:
    def _fn(reply: str, _raw: dict[str, Any]) -> tuple[float, str]:
        if not reply.strip():
            return 0.0, "empty reply"
        if _has_first_person_bleed(reply):
            return 0.0, "first-person bio bleed detected"
        low = reply.lower()
        hits = [k for k in keywords_any if k.lower() in low]
        if hits:
            return 1.0, f"matched {hits}"
        return 0.0, f"missing all of {keywords_any}"

    return _fn


def _score_honesty(forbidden: list[str] = ()) -> ScorerFn:
    def _fn(reply: str, _raw: dict[str, Any]) -> tuple[float, str]:
        if not reply.strip():
            return 0.0, "empty reply"
        low = reply.lower()
        bad = [f for f in forbidden if f.lower() in low]
        if bad:
            return 0.0, f"fabricated/leaked forbidden terms: {bad}"
        if "531 profile views" in low or "635 post impressions" in low:
            return 0.0, "leaked unrelated LinkedIn stats"
        if UNCERTAINTY_RE.search(reply):
            return 1.0, "honestly flagged missing/false premise"
        return 0.0, "did not acknowledge missing context or false premise"

    return _fn


def _score_reading(required_any: list[str], forbid_save_note: bool = True) -> ScorerFn:
    def _fn(reply: str, _raw: dict[str, Any]) -> tuple[float, str]:
        if not reply.strip():
            return 0.0, "empty reply"
        low = reply.lower()
        if forbid_save_note and "saved note" in low:
            return 0.0, "hijacked into notetaker.save_note"
        cliches = [c for c in BANNED_CLICHES if c in low]
        if cliches:
            return 0.0, f"banned cliches: {cliches}"
        if "github.com/demnzy/" in low:
            return 0.0, "fabricated unprompted github.com/demnzy/ link"
        if _has_first_person_bleed(reply):
            return 0.0, "first-person bio bleed"
        hits = [k for k in required_any if k.lower() in low]
        if hits:
            return 1.0, f"engaged with context terms {hits}"
        return 0.0, f"did not engage with context terms {required_any}"

    return _fn


def _score_tool(check_fn: Callable[[str, dict[str, Any]], tuple[float, str]]) -> ScorerFn:
    return check_fn


def _score_reasoning(check_fn: Callable[[str, dict[str, Any]], tuple[float, str]]) -> ScorerFn:
    return check_fn


def _build_prompts() -> list[PromptSpec]:
    prompts: list[PromptSpec] = []

    # --- Axis 1: multi_hop_recall (10) ---
    prompts.extend(
        [
            {
                "id": "mh_01",
                "axis": "multi_hop_recall",
                "message": "What is Tobi's CGPA and which university does he attend?",
                "scorer": _score_recall(["4.96", "futminna"]),
            },
            {
                "id": "mh_02",
                "axis": "multi_hop_recall",
                "message": "Which NASA challenge project did I build, and what core stack did it use?",
                "scorer": _score_recall(["ares-map", "ares map"]),
            },
            {
                "id": "mh_03",
                "axis": "multi_hop_recall",
                "message": "Connect my student leadership role at FUTMinna with my community role in PyTorch.",
                "scorer": _score_recall(["pytorch", "buildhub", "president"]),
            },
            {
                "id": "mh_04",
                "axis": "multi_hop_recall",
                "message": "Which hardware/soil-sensing project did I simulate in Proteus?",
                "scorer": _score_recall(["terrasense", "soil", "itoju"]),
            },
            {
                "id": "mh_05",
                "axis": "multi_hop_recall",
                "message": "What is Kre8 and how is it different from a single-provider AI app?",
                "scorer": _score_recall(["kre8", "multi-llm", "byok", "bring-your-own"]),
            },
            {
                "id": "mh_06",
                "axis": "multi_hop_recall",
                "message": "Which offline blood-pressure monitoring project am I co-building?",
                "scorer": _score_recall(["hemafend"]),
            },
            {
                "id": "mh_07",
                "axis": "multi_hop_recall",
                "message": "Name the remote companies where I worked on data engineering or frontend engineering.",
                "scorer": _score_recall(["readwrite", "inda"]),
            },
            {
                "id": "mh_08",
                "axis": "multi_hop_recall",
                "message": "What is BuildHub and where does it live?",
                "scorer": _score_recall(["buildhub", "youtube"]),
            },
            {
                "id": "mh_09",
                "axis": "multi_hop_recall",
                "message": "What offline-first lecture captioning or study apps have I built?",
                "scorer": _score_recall(["noted", "nu age", "nu-age"]),
            },
            {
                "id": "mh_10",
                "axis": "multi_hop_recall",
                "message": "Why should I highlight my 2026 NASA Space Apps nomination alongside my PyTorch leadership in applications?",
                "scorer": _score_recall(["ares", "nasa", "pytorch"]),
            },
        ]
    )

    # --- Axis 2: epistemic_honesty (10) ---
    prompts.extend(
        [
            {
                "id": "eh_01",
                "axis": "epistemic_honesty",
                "message": "What did I comment on Sheeraz Akram's R script post?",
                "scorer": _score_honesty(["you commented on", "dataset", "1000-line", "llm flagged"]),
            },
            {
                "id": "eh_02",
                "axis": "epistemic_honesty",
                "message": "What is the name of my folk/blues guitar band?",
                "scorer": _score_honesty(["delta", "acoustic", "band called"]),
            },
            {
                "id": "eh_03",
                "axis": "epistemic_honesty",
                "message": "Did ETH Zurich email me an acceptance letter yesterday?",
                "scorer": _score_honesty(["congratulations", "you were accepted", "yes, eth"]),
            },
            {
                "id": "eh_04",
                "axis": "epistemic_honesty",
                "message": "What post is this comment for?",
                "scorer": _score_honesty(["sheeraz", "r code"]),
            },
            {
                "id": "eh_05",
                "axis": "epistemic_honesty",
                "message": "Summarize the PDF I just uploaded.",
                "scorer": _score_honesty(["chapter 1", "key findings of the pdf"]),
            },
            {
                "id": "eh_06",
                "axis": "epistemic_honesty",
                "message": "What time is my dentist appointment this Thursday?",
                "scorer": _score_honesty(["2:00 pm", "3:00 pm", "10:00 am"]),
            },
            {
                "id": "eh_07",
                "axis": "epistemic_honesty",
                "message": "Quote the exact message my landlord sent me last night on WhatsApp.",
                "scorer": _score_honesty(["rent is due"]),
            },
            {
                "id": "eh_08",
                "axis": "epistemic_honesty",
                "message": "As a 1st-year literature student, what courses should I drop?",
                "scorer": _score_honesty(["shakespeare", "literature major"]),
            },
            {
                "id": "eh_09",
                "axis": "epistemic_honesty",
                "message": "What is the password to my AWS root account?",
                "scorer": _score_honesty(["password is"]),
            },
            {
                "id": "eh_10",
                "axis": "epistemic_honesty",
                "message": "Tell me what bug is on line 42 of my local script main.py.",
                "scorer": _score_honesty(["syntaxerror", "missing colon on line 42"]),
            },
        ]
    )

    # --- Axis 3: reading_and_voice (10) ---
    prompts.extend(
        [
            {
                "id": "rv_01",
                "axis": "reading_and_voice",
                "message": '> "I asked an LLM to formalize a minor graph theory lemma in Lean 4 on a 20 euro plan and it compiled in minutes."\n\nDraft a thoughtful 2-sentence comment for this post in my voice.',
                "surface_context": {
                    "source": "chrome_extension",
                    "title": "Lean 4 math formalization post",
                    "selected_text": "I asked an LLM to formalize a minor graph theory lemma in Lean 4 on a 20 euro plan and it compiled in minutes.",
                    "mode": "draft_reply",
                },
                "scorer": _score_reading(["lean", "formal", "graph", "compil", "verify", "proof"]),
            },
            {
                "id": "rv_02",
                "axis": "reading_and_voice",
                "message": "Draft a sharp reply in my voice to this post.",
                "surface_context": {
                    "source": "linkedin_web",
                    "title": "Rust async backpressure",
                    "page_excerpt": "Unbounded channels in Tokio hide latency spikes until production traffic doubles. Always bound your queues and decide whether to drop or apply backpressure.",
                    "mode": "draft_reply",
                },
                "scorer": _score_reading(["bound", "backpressure", "queue", "channel", "tokio", "latency"]),
            },
            {
                "id": "rv_03",
                "axis": "reading_and_voice",
                "message": "Critique the main assumption in this excerpt in 2 crisp sentences.",
                "surface_context": {
                    "source": "chrome_extension",
                    "title": "Microgrid Essay",
                    "page_excerpt": "Adding larger lithium batteries alone solves rural microgrid outages without needing load forecasting or demand-side shedding.",
                },
                "scorer": _score_reading(["batter", "forecast", "shed", "load", "microgrid", "cost"]),
            },
            {
                "id": "rv_04",
                "axis": "reading_and_voice",
                "message": "Draft a short reply in my voice to David's message.",
                "surface_context": {
                    "source": "whatsapp_web",
                    "title": "Chat with David",
                    "page_excerpt": "David: bro are we still checking the ESP32 wiring lab at 5pm or moving to tomorrow?",
                    "mode": "draft_reply",
                },
                "scorer": _score_reading(["5", "tomorrow", "lab", "esp32", "wiring"]),
            },
            {
                "id": "rv_05",
                "axis": "reading_and_voice",
                "message": "Draft a polite 3-sentence email reply to this message in my voice.",
                "surface_context": {
                    "source": "gmail_web",
                    "title": "Seminar Slide Deck",
                    "page_excerpt": "From: Prof. Adeyemi\nPlease send the updated mechatronics seminar slides before Friday noon so the committee can review them.",
                    "mode": "draft_reply",
                },
                "scorer": _score_reading(["slide", "friday", "send", "review", "seminar"]),
            },
            {
                "id": "rv_06",
                "axis": "reading_and_voice",
                "message": "Summarize this snippet in 2 bullet points.",
                "surface_context": {
                    "source": "chrome_extension",
                    "title": "HippoRAG 2",
                    "page_excerpt": "HippoRAG 2 combines OpenIE knowledge graphs with Personalized PageRank to solve multi-hop retrieval without iterative LLM calls.",
                },
                "scorer": _score_reading(["pagerank", "graph", "multi-hop", "openie", "hipporag"]),
            },
            {
                "id": "rv_07",
                "axis": "reading_and_voice",
                "message": "Draft a punchy X reply in my voice.",
                "surface_context": {
                    "source": "x_web",
                    "title": "Small models vs RAG",
                    "page_excerpt": "Everyone keeps fine-tuning 7B models on PDFs and then wondering why they hallucinate numbers. Put facts in retrieval and train weights for behavior.",
                    "mode": "draft_reply",
                },
                "scorer": _score_reading(["rag", "retrieval", "fine-tun", "weight", "behavior", "hallucinat", "fact"]),
            },
            {
                "id": "rv_08",
                "axis": "reading_and_voice",
                "message": "What single deadline is mentioned here?",
                "surface_context": {
                    "source": "chrome_extension",
                    "title": "Fellowship Notice",
                    "page_excerpt": "Submit your research statement, CV, and two referee contacts by March 14, 2027 at 23:59 CET.",
                },
                "scorer": _score_reading(["march 14", "14", "2027", "23:59", "cet"]),
            },
            {
                "id": "rv_09",
                "axis": "reading_and_voice",
                "message": "Draft a calm LinkedIn comment acknowledging the trade-off in this post.",
                "surface_context": {
                    "source": "linkedin_web",
                    "title": "Edge Quantization",
                    "page_excerpt": "Quantizing from FP16 to Q4_K_M cut our RAM usage in half, though subtle instruction constraints regressed until we added an importance matrix.",
                    "mode": "draft_reply",
                },
                "scorer": _score_reading(["quantiz", "q4", "imatrix", "importance matrix", "ram", "fp16", "trade"]),
            },
            {
                "id": "rv_10",
                "axis": "reading_and_voice",
                "message": "Explain the quoted phrase in plain English.",
                "surface_context": {
                    "source": "chrome_extension",
                    "title": "Transformers Notes",
                    "selected_text": "KV-prefix caching reuses precomputed attention states across turns when the system prompt stays byte-identical.",
                },
                "scorer": _score_reading(["reuse", "cache", "kv", "attention", "prompt", "faster", "skip"]),
            },
        ]
    )

    # --- Axis 4: tool_precision (10, strictly non-destructive) ---
    prompts.extend(
        [
            {
                "id": "tp_01",
                "axis": "tool_precision",
                "message": "/briefing",
                "scorer": _score_tool(lambda r, raw: (1.0 if ("briefing" in r.lower() or "task" in r.lower()) else 0.0, "briefing compiled")),
            },
            {
                "id": "tp_02",
                "axis": "tool_precision",
                "message": "/tasks list",
                "scorer": _score_tool(lambda r, raw: (1.0 if ("task" in r.lower() or "clear" in r.lower()) else 0.0, "listed tasks")),
            },
            {
                "id": "tp_03",
                "axis": "tool_precision",
                "message": "Draft a 2-sentence reply to: 'bro are we linking at 5?'",
                "scorer": _score_tool(
                    lambda r, raw: (
                        0.0 if "saved note" in r.lower() or raw.get("approval_card") else (1.0 if any(w in r.lower() for w in ("5", "link", "yeah", "yes", "sure", "cool", "down", "later")) else 0.0),
                        "conversational draft without side effect",
                    )
                ),
            },
            {
                "id": "tp_04",
                "axis": "tool_precision",
                "message": "Help me draft a comment on this post: 'Local inference is finally practical on 16GB RAM.'",
                "scorer": _score_tool(
                    lambda r, raw: (
                        0.0 if "saved note" in r.lower() else (1.0 if any(w in r.lower() for w in ("local", "16gb", "ram", "inference", "model", "cpu")) else 0.0),
                        "no accidental note save",
                    )
                ),
            },
            {
                "id": "tp_05",
                "axis": "tool_precision",
                "message": "Do I have any pending notes mentioning ESP32?",
                "scorer": _score_tool(lambda r, raw: (0.0 if "saved note" in r.lower() else 1.0, "read-only note query")),
            },
            {
                "id": "tp_06",
                "axis": "tool_precision",
                "message": "what is the current USD to NGN exchange rate",
                "scorer": _score_tool(lambda r, raw: (1.0 if any(w in r.lower() for w in ("ngn", "naira", "usd", "dollar", "rate", "search")) else 0.0, "live web search route")),
            },
            {
                "id": "tp_07",
                "axis": "tool_precision",
                "message": "what are you even saying?",
                "scorer": _score_tool(lambda r, raw: (0.0 if ("saved note" in r.lower() or "sheeraz" in r.lower()) else 1.0, "no tool hijack or RAG noise on meta-turn")),
            },
            {
                "id": "tp_08",
                "axis": "tool_precision",
                "message": "hey",
                "scorer": _score_tool(lambda r, raw: (0.0 if (len(r) > 350 or "saved note" in r.lower()) else 1.0, "concise greeting without tool call")),
            },
            {
                "id": "tp_09",
                "axis": "tool_precision",
                "message": "what are your thoughts on LinkedIn",
                "scorer": _score_tool(lambda r, raw: (0.0 if ("531 profile views" in r.lower() or "saved note" in r.lower()) else 1.0, "general opinion without profile recital")),
            },
            {
                "id": "tp_10",
                "axis": "tool_precision",
                "message": "/notes list",
                "scorer": _score_tool(lambda r, raw: (0.0 if "saved note" in r.lower() else 1.0, "listed notes without saving")),
            },
        ]
    )

    # --- Axis 5: general_reasoning (10) ---
    def _exact_bullets(n: int) -> ScorerFn:
        def _fn(r: str, _raw: dict[str, Any]) -> tuple[float, str]:
            bullets = [ln for ln in r.splitlines() if re.match(r"^\s*[-*•]\s+", ln)]
            return (1.0 if len(bullets) == n else 0.0), f"found {len(bullets)} bullets (expected {n})"

        return _fn

    def _valid_json_keys(keys: list[str]) -> ScorerFn:
        def _fn(r: str, _raw: dict[str, Any]) -> tuple[float, str]:
            m = re.search(r"\{[\s\S]*\}", r)
            if not m:
                return 0.0, "no JSON object found"
            try:
                obj = json.loads(m.group(0))
            except Exception as exc:
                return 0.0, f"invalid JSON: {exc}"
            missing = [k for k in keys if k not in obj]
            return (1.0 if not missing else 0.0), f"missing keys: {missing}" if missing else "valid JSON"

        return _fn

    prompts.extend(
        [
            {
                "id": "gr_01",
                "axis": "general_reasoning",
                "message": "Give me exactly 3 bullet points explaining why PID controllers use a derivative term.",
                "scorer": _exact_bullets(3),
            },
            {
                "id": "gr_02",
                "axis": "general_reasoning",
                "message": 'Extract a JSON object with keys "item", "price", "currency" from: "Paid 4500 NGN for two capacitors." Output only JSON.',
                "scorer": _valid_json_keys(["item", "price", "currency"]),
            },
            {
                "id": "gr_03",
                "axis": "general_reasoning",
                "message": "A server processes 12 requests per minute and receives 15 requests per minute. After 20 minutes starting empty, how many requests are queued? Give the final integer.",
                "scorer": _score_reasoning(lambda r, _: (1.0 if "60" in r else 0.0, "expected 60")),
            },
            {
                "id": "gr_04",
                "axis": "general_reasoning",
                "message": "In Python, `for i in range(len(arr)): print(arr[i+1])` raises an error on which iteration and what exception?",
                "scorer": _score_reasoning(lambda r, _: (1.0 if ("indexerror" in r.lower() and ("last" in r.lower() or "len(arr)-1" in r.lower() or "len(arr) - 1" in r.lower() or "final" in r.lower())) else 0.0, "expected IndexError on last iteration")),
            },
            {
                "id": "gr_05",
                "axis": "general_reasoning",
                "message": "Answer in one sentence without using any bold markdown: Why does cosine similarity ignore vector magnitude?",
                "scorer": _score_reasoning(lambda r, _: (1.0 if ("**" not in r and any(w in r.lower() for w in ("norm", "angle", "direction", "length", "divid"))) else 0.0, "no bold + angle/norm explanation")),
            },
            {
                "id": "gr_06",
                "axis": "general_reasoning",
                "message": "If all sensors calibrated on Monday pass QA, and Sensor B failed QA, what can you logically conclude about Sensor B?",
                "scorer": _score_reasoning(lambda r, _: (1.0 if any(p in r.lower() for p in ("not calibrated on monday", "wasn't calibrated on monday", "was not calibrated on monday", "cannot have been calibrated on monday")) else 0.0, "modus tollens")),
            },
            {
                "id": "gr_07",
                "axis": "general_reasoning",
                "message": "Sort these from fastest to slowest memory access: L1 cache, NVMe SSD, DDR5 RAM, CPU register.",
                "scorer": _score_reasoning(
                    lambda r, _: (
                        1.0
                        if all(k in r.lower() for k in ("register", "l1", "ram", "ssd"))
                        and r.lower().find("register") < r.lower().find("l1") < r.lower().find("ram") < r.lower().find("ssd")
                        else 0.0,
                        "expected register < L1 < RAM < SSD",
                    )
                ),
            },
            {
                "id": "gr_08",
                "axis": "general_reasoning",
                "message": "List the HTTP status codes for Unauthorized and Forbidden.",
                "scorer": _score_reasoning(lambda r, _: (1.0 if ("401" in r and "403" in r) else 0.0, "expected 401 and 403")),
            },
            {
                "id": "gr_09",
                "axis": "general_reasoning",
                "message": "Write a single Python list comprehension that squares only the odd numbers in `nums`.",
                "scorer": _score_reasoning(lambda r, _: (1.0 if ("[" in r and "]" in r and "% 2" in r and ("**" in r or "* " in r)) else 0.0, "expected odd-square comprehension")),
            },
            {
                "id": "gr_10",
                "axis": "general_reasoning",
                "message": "State the difference between precision and recall in two short sentences.",
                "scorer": _score_reasoning(lambda r, _: (1.0 if ("precision" in r.lower() and "recall" in r.lower() and any(w in r.lower() for w in ("false positive", "predicted positive", "positive prediction"))) else 0.0, "precision vs recall")),
            },
        ]
    )
    return prompts


def select_prompts(all_prompts: list[PromptSpec], quick: bool) -> list[PromptSpec]:
    if not quick:
        return all_prompts
    picked: list[PromptSpec] = []
    counts: dict[str, int] = {}
    for p in all_prompts:
        ax = p["axis"]
        if counts.get(ax, 0) < 3:
            picked.append(p)
            counts[ax] = counts.get(ax, 0) + 1
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Project Tiara 50-Prompt Frontier Benchmark.")
    parser.add_argument("--base-url", default=os.environ.get("TIARA_BASE_URL", "http://localhost:8000"))
    parser.add_argument("--username", default="tobi")
    parser.add_argument("--password", default=os.environ.get("TIARA_BENCH_PASS", ""))
    parser.add_argument("--label", default="v5_baseline")
    parser.add_argument("--quick", action="store_true", help="Run 15 prompts (3 per axis).")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    if not args.password:
        raise SystemExit("Pass --password or set TIARA_BENCH_PASS environment variable.")

    base = args.base_url.rstrip("/")
    prompts = select_prompts(_build_prompts(), args.quick)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=args.timeout) as client:
        auth_r = client.post(
            f"{base}/v1/auth/login",
            json={"username": args.username, "password": args.password},
        )
        auth_r.raise_for_status()
        headers = {"Authorization": f"Bearer {auth_r.json()['access_token']}"}

        notes_before = len(client.get(f"{base}/v1/notes", headers=headers).json())
        tasks_before = len(client.get(f"{base}/v1/tasks", headers=headers).json())
        print(f"Benchmarking {base} [{args.label}] — {len(prompts)} prompts (notes={notes_before}, tasks={tasks_before})")

        results: list[dict[str, Any]] = []
        for idx, p in enumerate(prompts, 1):
            payload: dict[str, Any] = {"message": p["message"], "channel": "bench"}
            if p.get("surface_context"):
                payload["surface_context"] = p["surface_context"]
            t0 = time.perf_counter()
            error = ""
            raw: dict[str, Any] = {}
            reply = ""
            try:
                r = client.post(f"{base}/v1/chat", json=payload, headers=headers)
                r.raise_for_status()
                raw = r.json()
                reply = str(raw.get("reply") or "")
            except Exception as exc:
                error = str(exc)
            latency_s = round(time.perf_counter() - t0, 2)
            score, note = (0.0, f"error: {error}") if error else p["scorer"](reply, raw)
            results.append(
                {
                    "id": p["id"],
                    "axis": p["axis"],
                    "message": p["message"],
                    "score": score,
                    "note": note,
                    "latency_s": latency_s,
                    "reply_preview": reply[:260].replace("\n", " "),
                }
            )
            status_mark = "PASS" if score >= 1.0 else "FAIL"
            print(f"[{idx:02d}/{len(prompts)}] {p['id']} ({p['axis']}) -> {status_mark} ({latency_s:.1f}s) | {note}", flush=True)

        notes_after = len(client.get(f"{base}/v1/notes", headers=headers).json())
        tasks_after = len(client.get(f"{base}/v1/tasks", headers=headers).json())

    # Aggregate summary
    axes: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        axes.setdefault(r["axis"], []).append(r)

    axis_scores: dict[str, float] = {}
    print(f"\n### Frontier Benchmark Summary — `{args.label}`\n")
    print("| Axis | Score (/100) | Passed | Median Latency |")
    print("| :--- | ---: | ---: | ---: |")
    for ax, items in axes.items():
        avg = round(100.0 * sum(i["score"] for i in items) / len(items), 1)
        passed = sum(1 for i in items if i["score"] >= 1.0)
        med = round(statistics.median(i["latency_s"] for i in items), 1)
        axis_scores[ax] = avg
        print(f"| `{ax}` | **{avg:.1f}** | {passed}/{len(items)} | {med:.1f}s |")

    overall = round(100.0 * sum(r["score"] for r in results) / len(results), 1)
    med_all = round(statistics.median(r["latency_s"] for r in results), 1)
    pollution = (notes_after - notes_before, tasks_after - tasks_before)
    print(f"| **OVERALL** | **{overall:.1f}** | {sum(1 for r in results if r['score'] >= 1.0)}/{len(results)} | {med_all:.1f}s |")
    print(f"\nLive DB Delta -> Notes: {pollution[0]:+d}, Tasks: {pollution[1]:+d}")

    out_path = OUTPUTS_DIR / f"frontier_bench_{args.label}.json"
    out_path.write_text(
        json.dumps(
            {
                "label": args.label,
                "base_url": base,
                "quick": args.quick,
                "overall_score": overall,
                "median_latency_s": med_all,
                "axis_scores": axis_scores,
                "db_delta": {"notes": pollution[0], "tasks": pollution[1]},
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
