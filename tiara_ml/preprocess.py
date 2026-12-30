"""Relationship-aware chat preprocessing pipeline for Project Tiara.

Converts raw WhatsApp (.txt) and Instagram (.json) exports into ChatML JSONL
training and holdout evaluation datasets ready for Unsloth QLoRA fine-tuning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

from .dossier_rag import TiaraDossierRAG
from .parsers import InstagramParser, MessageEvent, WhatsAppParser
from .synthetic_diadems import (
    generate_live_override_examples,
    generate_local_assistant_seed_examples,
    generate_parametric_bio_examples,
    generate_tool_router_examples,
    load_profile_facts,
    make_proxy_system_prompt,
)

VALID_TIERS = ("inner_circle", "family", "casual", "professional")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)")
_OTP_RE = re.compile(
    r"(?i)\b(otp|code|pin|verification|passcode|token)\b([^\d]{0,15})\b(\d{4,8})\b"
)
_CARD_OR_ACCT_RE = re.compile(r"\b(?:\d[ -]?){10,19}\b")
_SENSITIVE_URL_RE = re.compile(r"https?://\S*(?:token|key|auth|secret|reset|password)\S*", re.IGNORECASE)
_BARE_URL_ONLY_RE = re.compile(r"^(?:https?://\S+|\[REDACTED_URL\])$", re.IGNORECASE)
_PIDGIN_SLANG_RE = re.compile(
    r"\b(dey|wetin|abeg|sef|wahala|omo|sha|una|sabi|nawa|make\s+we|no\s+be|comot|jare|gbam|sho\s+mad|na\s+so)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MergedTurn:
    """One logical conversational turn after merging rapid-fire message bursts."""

    start_time: datetime
    end_time: datetime
    chat_id: str
    chat_name: str
    sender: str
    is_me: bool
    text: str
    platform: str


def scrub_pii(text: str) -> str:
    """Redact common PII & secrets before uploading training data to cloud GPUs."""
    text = _SENSITIVE_URL_RE.sub("[REDACTED_URL]", text)
    text = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = _OTP_RE.sub(r"\1\2[REDACTED_CODE]", text)
    text = _PHONE_RE.sub("[REDACTED_PHONE]", text)
    text = _CARD_OR_ACCT_RE.sub("[REDACTED_NUMBER]", text)
    return text


def merge_bursts(
    events: list[MessageEvent], burst_window_seconds: int = 90
) -> list[MergedTurn]:
    """Merge consecutive messages from the same speaker within burst_window_seconds."""
    if not events:
        return []

    ordered = sorted(events, key=lambda e: (e.chat_id, e.timestamp))
    window = timedelta(seconds=burst_window_seconds)
    merged: list[MergedTurn] = []

    for ev in ordered:
        if (
            merged
            and merged[-1].chat_id == ev.chat_id
            and merged[-1].is_me == ev.is_me
            and merged[-1].sender == ev.sender
            and (ev.timestamp - merged[-1].end_time) <= window
        ):
            prev = merged[-1]
            merged[-1] = MergedTurn(
                start_time=prev.start_time,
                end_time=ev.timestamp,
                chat_id=prev.chat_id,
                chat_name=prev.chat_name,
                sender=prev.sender,
                is_me=prev.is_me,
                text=f"{prev.text}\n{ev.text}",
                platform=prev.platform,
            )
        else:
            merged.append(
                MergedTurn(
                    start_time=ev.timestamp,
                    end_time=ev.timestamp,
                    chat_id=ev.chat_id,
                    chat_name=ev.chat_name,
                    sender=ev.sender,
                    is_me=ev.is_me,
                    text=ev.text,
                    platform=ev.platform,
                )
            )
    return merged


def split_sessions(
    turns: list[MergedTurn], session_gap_hours: float = 6.0
) -> list[list[MergedTurn]]:
    """Split turns into separate conversation sessions across chat boundaries and long gaps."""
    if not turns:
        return []

    gap = timedelta(hours=session_gap_hours)
    sessions: list[list[MergedTurn]] = []
    current: list[MergedTurn] = [turns[0]]

    for turn in turns[1:]:
        prev = current[-1]
        if turn.chat_id != prev.chat_id or (turn.start_time - prev.end_time) > gap:
            sessions.append(current)
            current = [turn]
        else:
            current.append(turn)

    sessions.append(current)
    return sessions


def load_tier_map(path: Path | None) -> dict[str, str]:
    """Load chat_name -> relationship_tier mapping from JSON."""
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    normalized: dict[str, str] = {}
    for k, v in raw.items():
        tier = str(v).strip().lower()
        if tier not in VALID_TIERS:
            raise ValueError(f"Invalid relationship tier {tier!r} for {k!r}. Must be one of {VALID_TIERS}.")
        normalized[k.strip().lower()] = tier
    return normalized


def detect_group_chats(turns: list[MergedTurn]) -> set[str]:
    """Identify chat_ids that have more than one distinct non-me participant."""
    others_by_chat: dict[str, set[str]] = {}
    for turn in turns:
        if not turn.is_me:
            others_by_chat.setdefault(turn.chat_id, set()).add(turn.sender.strip().lower())
    return {cid for cid, senders in others_by_chat.items() if len(senders) > 1}


def list_senders(
    whatsapp_path: Path | None = None,
    instagram_path: Path | None = None,
) -> dict[str, int]:
    """Scan raw exports and return sender display names sorted by message count."""
    events: list[MessageEvent] = []
    if whatsapp_path and whatsapp_path.exists():
        events.extend(WhatsAppParser().parse_path(whatsapp_path, my_names=[]))
    if instagram_path and instagram_path.exists():
        events.extend(InstagramParser().parse_path(instagram_path, my_names=[]))

    counts: dict[str, int] = {}
    for ev in events:
        counts[ev.sender] = counts.get(ev.sender, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))


def build_training_examples(
    sessions: list[list[MergedTurn]],
    tier_map: dict[str, str],
    default_tier: str = "casual",
    max_context_turns: int = 6,
    enable_pii_scrub: bool = True,
    anonymize_contact_name: bool = False,
    group_chat_ids: set[str] | None = None,
    owner_name: str = "Tobi",
) -> list[dict]:
    """Build ChatML training examples conditioned on mode, relationship tier, platform, and chat type."""
    if group_chat_ids is None:
        all_turns = [t for s in sessions for t in s]
        group_chat_ids = detect_group_chats(all_turns)

    examples: list[dict] = []

    for session in sessions:
        if len(session) < 2:
            continue

        chat_id = session[0].chat_id
        chat_name = session[0].chat_name
        platform = session[0].platform
        is_group = chat_id in group_chat_ids
        chat_type = "group" if is_group else "dm"
        tier = tier_map.get(chat_name.strip().lower(), default_tier)
        contact_label = ("Group" if is_group else "Contact") if anonymize_contact_name else chat_name

        # Stable per-session anonymized speaker labels for group chats when anonymizing
        anon_speakers: dict[str, str] = {}

        system_prompt = make_proxy_system_prompt(
            owner_name=owner_name,
            tier=tier,
            platform=platform,
            chat_type=chat_type,
            contact=contact_label,
        )

        for idx, turn in enumerate(session):
            if not turn.is_me or idx == 0:
                continue

            # Require at least one preceding message from another person
            start_idx = max(0, idx - max_context_turns)
            window = session[start_idx : idx + 1]
            if not any(not t.is_me for t in window[:-1]):
                continue

            # Ensure conversation starts with a user turn for clean ChatML alternation
            first_user_pos = next((i for i, t in enumerate(window) if not t.is_me), None)
            if first_user_pos is None:
                continue
            window = window[first_user_pos:]

            messages = [{"role": "system", "content": system_prompt}]
            for w_turn in window:
                role = "assistant" if w_turn.is_me else "user"
                content = scrub_pii(w_turn.text) if enable_pii_scrub else w_turn.text
                if not content.strip():
                    continue

                # In group chats, prefix OTHER speakers so Tiara knows who said what,
                # while keeping your own (assistant) replies unprefixed.
                if is_group and not w_turn.is_me:
                    if anonymize_contact_name:
                        speaker_label = anon_speakers.setdefault(
                            w_turn.sender, f"Member_{len(anon_speakers) + 1}"
                        )
                    else:
                        speaker_label = w_turn.sender
                    content = f"{speaker_label}: {content}"

                # Merge adjacent same-role turns if any occurred after filtering
                if len(messages) > 1 and messages[-1]["role"] == role:
                    messages[-1]["content"] = f"{messages[-1]['content']}\n{content}"
                else:
                    messages.append({"role": role, "content": content})

            if len(messages) >= 3 and messages[-1]["role"] == "assistant":
                reply_text = messages[-1]["content"].strip()
                if _BARE_URL_ONLY_RE.match(reply_text):
                    continue
                examples.append(
                    {
                        "messages": messages,
                        "metadata": {
                            "mode": "proxy",
                            "chat_id": turn.chat_id,
                            "chat_type": chat_type,
                            "tier": tier,
                            "platform": platform,
                            "timestamp": turn.end_time.isoformat(),
                        },
                    }
                )

    return examples


def filter_and_dedup_targets(
    examples: list[dict], max_exact_short_repeats: int = 6
) -> list[dict]:
    """Cap repetitive 1-2 word boilerplate targets ('yes', 'okay') to prevent length collapse."""
    if max_exact_short_repeats <= 0:
        return examples

    short_counts: dict[str, int] = {}
    filtered: list[dict] = []

    for ex in examples:
        msgs = ex.get("messages", [])
        if not msgs:
            filtered.append(ex)
            continue
        target = msgs[-1]["content"].strip()
        if _BARE_URL_ONLY_RE.match(target):
            continue
        words = target.split()
        if len(words) <= 2:
            norm = re.sub(r"\s+", " ", target.lower())
            seen = short_counts.get(norm, 0)
            if seen >= max_exact_short_repeats:
                continue
            short_counts[norm] = seen + 1
        filtered.append(ex)

    return filtered


def _uniform_stride(items: list[dict], k: int) -> list[dict]:
    n = len(items)
    if k <= 0 or n == 0:
        return []
    if n <= k:
        return list(items)
    step = n / k
    return [items[int(i * step)] for i in range(k)]


def cap_per_chat(
    examples: list[dict],
    max_per_chat: int | None,
    rich_word_threshold: int = 12,
    rich_quota_ratio: float = 0.60,
) -> list[dict]:
    """Quality-stratified per-chat downsampling.

    Preserves substantive multi-word / multi-line explanations up to rich_quota_ratio
    of a dominant chat's budget so short 1-2 word texts do not drown out rich voice turns.
    """
    if not max_per_chat or max_per_chat <= 0:
        return examples

    by_chat: dict[str, list[tuple[int, dict]]] = {}
    for idx, ex in enumerate(examples):
        cid = ex["metadata"]["chat_id"]
        by_chat.setdefault(cid, []).append((idx, ex))

    balanced_with_idx: list[tuple[int, dict]] = []
    for cid, indexed_items in by_chat.items():
        if len(indexed_items) <= max_per_chat:
            balanced_with_idx.extend(indexed_items)
            continue

        rich: list[tuple[int, dict]] = []
        concise: list[tuple[int, dict]] = []
        for pair in indexed_items:
            msgs = pair[1].get("messages", [])
            reply = msgs[-1]["content"] if msgs else ""
            wc = len(reply.split())
            # Prioritize substantive turns (>=12 words), multi-bubble turns, AND multi-word Pidgin/Nigerian slang!
            is_pidgin = wc >= 4 and bool(_PIDGIN_SLANG_RE.search(reply))
            if wc >= rich_word_threshold or reply.count("\n") >= 2 or is_pidgin:
                rich.append(pair)
            else:
                concise.append(pair)

        # If neither bucket has message content (e.g. unit test stubs), fall back to uniform stride
        if not rich:
            step = len(indexed_items) / max_per_chat
            selected = [indexed_items[int(i * step)] for i in range(max_per_chat)]
            balanced_with_idx.extend(selected)
            continue

        rich_target = min(len(rich), int(max_per_chat * rich_quota_ratio))
        concise_target = min(len(concise), max_per_chat - rich_target)
        # Backfill if concise had fewer than remaining quota
        if rich_target + concise_target < max_per_chat and len(rich) > rich_target:
            rich_target = min(len(rich), max_per_chat - concise_target)

        sel_rich = [rich[int(i * (len(rich) / rich_target))] for i in range(rich_target)] if rich_target else []
        sel_concise = (
            [concise[int(i * (len(concise) / concise_target))] for i in range(concise_target)]
            if concise_target
            else []
        )
        merged_chat = sorted(sel_rich + sel_concise, key=lambda p: p[0])
        balanced_with_idx.extend(merged_chat)

    balanced_with_idx.sort(key=lambda p: p[0])
    return [ex for _, ex in balanced_with_idx]


def upsample_scarce_tiers(
    train_examples: list[dict],
    target_min_per_tier: int = 300,
    max_repeat_factor: int = 3,
) -> list[dict]:
    """Upsample scarce relationship tiers (e.g. family) strictly inside train_set (post-eval-split)."""
    by_tier: dict[str, list[dict]] = {}
    for ex in train_examples:
        t = ex.get("metadata", {}).get("tier", "casual")
        by_tier.setdefault(t, []).append(ex)

    extra: list[dict] = []
    for tier in VALID_TIERS:
        items = by_tier.get(tier, [])
        if not items or len(items) >= target_min_per_tier:
            continue
        needed = min(target_min_per_tier - len(items), len(items) * (max_repeat_factor - 1))
        for i in range(needed):
            extra.append(items[i % len(items)])

    return train_examples + extra


def split_train_eval(
    examples: list[dict], eval_ratio: float = 0.05
) -> tuple[list[dict], list[dict]]:
    """Deterministic hash-based train/eval split so holdout stays stable across runs."""
    train: list[dict] = []
    eval_set: list[dict] = []
    threshold = int(eval_ratio * 1000)

    for ex in examples:
        key = json.dumps(ex["messages"][-1]["content"], ensure_ascii=False) + ex["metadata"]["timestamp"]
        bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 1000
        if bucket < threshold:
            eval_set.append(ex)
        else:
            train.append(ex)

    return train, eval_set


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def run_pipeline(
    my_names: list[str],
    output_dir: Path,
    whatsapp_path: Path | None = None,
    instagram_path: Path | None = None,
    tiers_path: Path | None = None,
    facts_path: Path | None = None,
    burst_window_seconds: int = 90,
    session_gap_hours: float = 6.0,
    max_context_turns: int = 6,
    eval_ratio: float = 0.05,
    max_per_chat: int | None = None,
    max_exact_short_repeats: int = 6,
    include_multimode: bool = True,
    enable_pii_scrub: bool = True,
    anonymize_contact_name: bool = False,
) -> dict:
    """Execute end-to-end parsing, merging, quality filtering, multi-mode mixing, and JSONL export."""
    owner_name, facts = load_profile_facts(facts_path)
    events: list[MessageEvent] = []

    if whatsapp_path and whatsapp_path.exists():
        events.extend(WhatsAppParser().parse_path(whatsapp_path, my_names))
    if instagram_path and instagram_path.exists():
        events.extend(InstagramParser().parse_path(instagram_path, my_names))

    turns = merge_bursts(events, burst_window_seconds=burst_window_seconds)
    group_chat_ids = detect_group_chats(turns)
    sessions = split_sessions(turns, session_gap_hours=session_gap_hours)
    tier_map = load_tier_map(tiers_path)

    raw_examples = build_training_examples(
        sessions=sessions,
        tier_map=tier_map,
        max_context_turns=max_context_turns,
        enable_pii_scrub=enable_pii_scrub,
        anonymize_contact_name=anonymize_contact_name,
        group_chat_ids=group_chat_ids,
        owner_name=owner_name,
    )
    deduped_examples = filter_and_dedup_targets(
        raw_examples, max_exact_short_repeats=max_exact_short_repeats
    )
    voice_examples = cap_per_chat(deduped_examples, max_per_chat=max_per_chat)

    # Split holdout eval BEFORE upsampling or synthetic injection so eval.jsonl stays 100% pure real chat
    voice_train, eval_set = split_train_eval(voice_examples, eval_ratio=eval_ratio)
    train_set = upsample_scarce_tiers(voice_train) if max_per_chat else list(voice_train)

    multimode_counts = {
        "parametric_baked_bio": 0,
        "live_memory_overrides": 0,
        "tool_router": 0,
        "assistant_seed": 0,
    }
    if include_multimode:
        baked_bio = generate_parametric_bio_examples(owner_name=owner_name, structured_facts=facts)
        overrides = generate_live_override_examples(owner_name=owner_name)
        tools = generate_tool_router_examples()
        asst = generate_local_assistant_seed_examples(owner_name=owner_name)
        multimode_counts = {
            "parametric_baked_bio": len(baked_bio),
            "live_memory_overrides": len(overrides),
            "tool_router": len(tools),
            "assistant_seed": len(asst),
        }
        train_set.extend(baked_bio)
        train_set.extend(overrides)
        train_set.extend(tools)
        train_set.extend(asst)

    train_count = write_jsonl(output_dir / "train.jsonl", train_set)
    eval_count = write_jsonl(output_dir / "eval.jsonl", eval_set)

    # Export portable Core Dossier + BM25 Hybrid RAG bundle (`tiara_memory_bundle.json`)
    bundle_path = output_dir / "tiara_memory_bundle.json"
    rag = TiaraDossierRAG.build_and_export_bundle(
        owner_name=owner_name,
        structured_facts=facts,
        voice_examples=deduped_examples,
        out_bundle_path=bundle_path,
    )

    tier_counts: dict[str, int] = {}
    for ex in voice_examples:
        t = ex["metadata"]["tier"]
        tier_counts[t] = tier_counts.get(t, 0) + 1

    voice_words = [len(ex["messages"][-1]["content"].split()) for ex in voice_train] or [0]
    sorted_vw = sorted(voice_words)

    stats = {
        "raw_messages": len(events),
        "merged_turns": len(turns),
        "sessions": len(sessions),
        "examples_before_filter": len(raw_examples),
        "examples_after_dedup": len(deduped_examples),
        "voice_examples_capped": len(voice_examples),
        "train_examples": train_count,
        "eval_examples": eval_count,
        "voice_avg_words": round(sum(voice_words) / len(voice_words), 1),
        "voice_median_words": sorted_vw[len(sorted_vw) // 2],
        "by_tier": tier_counts,
        "multimode_added": multimode_counts,
        "memory_bundle_docs": len(rag.documents),
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess WhatsApp & Instagram exports for Project Tiara QLoRA.")
    parser.add_argument("--my-names", nargs="+", default=None, help="Your display name(s) in WhatsApp/Instagram exports.")
    parser.add_argument("--list-senders", action="store_true", help="List all sender names found in your exports and exit.")
    parser.add_argument("--whatsapp", type=Path, default=None, help="Path to WhatsApp .txt file or folder.")
    parser.add_argument("--instagram", type=Path, default=None, help="Path to Instagram inbox JSON file or folder.")
    parser.add_argument("--tiers", type=Path, default=None, help="Path to contacts_tiers.json mapping.")
    parser.add_argument("--facts", type=Path, default=None, help="Path to profile_facts.json for grounded proxy examples.")
    parser.add_argument("--out", type=Path, default=Path("data/processed"), help="Output directory for JSONL files.")
    parser.add_argument("--burst-window", type=int, default=90, help="Seconds within which consecutive messages merge.")
    parser.add_argument("--session-gap", type=float, default=6.0, help="Hours of silence that start a new session.")
    parser.add_argument("--max-context", type=int, default=6, help="Max preceding turns per training example.")
    parser.add_argument("--eval-ratio", type=float, default=0.05, help="Fraction of examples held out for eval.")
    parser.add_argument("--max-per-chat", type=int, default=2500, help="Max training examples per chat (0 disables capping).")
    parser.add_argument("--pure-voice-only", action="store_true", help="Disable grounded/tool/assistant multi-mode supervision.")
    parser.add_argument("--no-pii-scrub", action="store_true", help="Disable regex PII scrubbing.")
    parser.add_argument("--anonymize-contacts", action="store_true", help="Replace contact names with generic labels.")

    args = parser.parse_args()
    if args.list_senders:
        senders = list_senders(whatsapp_path=args.whatsapp, instagram_path=args.instagram)
        print(json.dumps(senders, indent=2, ensure_ascii=False))
        return

    if not args.my_names:
        parser.error("--my-names is required unless --list-senders is used.")

    stats = run_pipeline(
        my_names=args.my_names,
        output_dir=args.out,
        whatsapp_path=args.whatsapp,
        instagram_path=args.instagram,
        tiers_path=args.tiers,
        facts_path=args.facts,
        burst_window_seconds=args.burst_window,
        session_gap_hours=args.session_gap,
        max_context_turns=args.max_context,
        eval_ratio=args.eval_ratio,
        max_per_chat=args.max_per_chat if args.max_per_chat > 0 else None,
        include_multimode=not args.pure_voice_only,
        enable_pii_scrub=not args.no_pii_scrub,
        anonymize_contact_name=args.anonymize_contacts,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
