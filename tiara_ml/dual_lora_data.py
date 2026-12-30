"""Dual-LoRA Dataset Builder for Project Tiara v4 (Zero Compromise Architecture).

Produces cleanly separated training sets for two specialized adapters sharing
one base `Qwen2.5-3B-Instruct` model:
1. `tobi-voice` (SFT + DPO):
   - `voice_train.jsonl`: 100% pure Tobi WhatsApp/IG turns (ZERO SmolTalk!).
   - `voice_eval.jsonl`: Pure unseen holdout chats for blind Turing-style eval.
   - `voice_dpo_seeds.jsonl`: Stratified real Tobi turns (chosen) whose prompts
     receive base-Qwen replies (rejected) on-GPU for contrastive DPO alignment.
2. `tiara-agent` (SFT):
   - `agent_train.jsonl`: Dedicated `[CORE_DOSSIER]` grounding, `[LIVE_MEMORY_UPDATES]`
     override priority, strict JSON Diadem `tool_router` (6 tools including
     `memory.upsert_fact` + negative owner questions), and Tobi's real SOP prose.
3. `tiara_memory_bundle.json`: Portable Core Dossier + 500-episode BM25 RAG store.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dossier_rag import TiaraDossierRAG
from .parsers import InstagramParser, MessageEvent, WhatsAppParser
from .preprocess import (
    _PIDGIN_SLANG_RE,
    build_training_examples,
    cap_per_chat,
    detect_group_chats,
    filter_and_dedup_targets,
    load_tier_map,
    merge_bursts,
    split_sessions,
    split_train_eval,
    upsample_scarce_tiers,
    write_jsonl,
)
from .synthetic_diadems import (
    generate_live_override_examples,
    generate_local_assistant_seed_examples,
    generate_parametric_bio_examples,
    generate_tool_router_examples,
    load_profile_facts,
)


def select_dpo_seeds(
    voice_train: list[dict], max_seeds: int = 800
) -> list[dict]:
    """Select high-signal, voice-distinctive real Tobi turns for contrastive SFT->DPO.

    Prioritizes turns where Tobi's natural brevity, multi-bubble rhythm, Pidgin,
    or respectful Nigerian register contrasts most strongly against base Qwen.
    """
    scored: list[tuple[float, int, dict]] = []
    seen_targets: set[str] = set()

    for idx, ex in enumerate(voice_train):
        msgs = ex.get("messages", [])
        if len(msgs) < 3:
            continue
        reply = msgs[-1]["content"].strip()
        norm = reply.lower()
        if norm in seen_targets:
            continue
        seen_targets.add(norm)

        wc = len(reply.split())
        if wc < 3 or wc > 65:
            continue

        score = 1.0
        tier = ex.get("metadata", {}).get("tier", "casual")
        if tier in ("professional", "family"):
            score += 2.5  # Boost scarce registers in DPO
        if _PIDGIN_SLANG_RE.search(reply):
            score += 2.0  # Strongly preserve Pidgin/slang against Qwen formalization
        if "\n" in reply:
            score += 1.2  # Preserve multi-bubble WhatsApp cadence
        if 5 <= wc <= 25:
            score += 1.0  # Classic conversational sweet spot

        scored.append((score, idx, ex))

    scored.sort(key=lambda t: (-t[0], t[1]))
    chosen_rows = scored[:max_seeds]
    seeds: list[dict] = []
    for _, _, ex in chosen_rows:
        msgs = ex["messages"]
        seeds.append(
            {
                "prompt_messages": msgs[:-1],
                "chosen": msgs[-1]["content"],
                "metadata": ex.get("metadata", {}),
            }
        )
    return seeds


def build_dual_lora_datasets(
    my_names: list[str],
    output_dir: Path,
    whatsapp_path: Path | None = None,
    instagram_path: Path | None = None,
    tiers_path: Path | None = None,
    facts_path: Path | None = None,
    max_per_chat: int = 1800,
    eval_ratio: float = 0.05,
    dpo_seed_count: int = 800,
) -> dict:
    """Build separated `tobi-voice` (SFT+DPO) and `tiara-agent` datasets + RAG bundle."""
    owner_name, facts = load_profile_facts(facts_path)
    events: list[MessageEvent] = []
    if whatsapp_path and whatsapp_path.exists():
        events.extend(WhatsAppParser().parse_path(whatsapp_path, my_names))
    if instagram_path and instagram_path.exists():
        events.extend(InstagramParser().parse_path(instagram_path, my_names))

    turns = merge_bursts(events, burst_window_seconds=90)
    group_chat_ids = detect_group_chats(turns)
    sessions = split_sessions(turns, session_gap_hours=6.0)
    tier_map = load_tier_map(tiers_path)

    raw_voice = build_training_examples(
        sessions=sessions,
        tier_map=tier_map,
        max_context_turns=6,
        enable_pii_scrub=True,
        group_chat_ids=group_chat_ids,
        owner_name=owner_name,
    )
    deduped_voice = filter_and_dedup_targets(raw_voice, max_exact_short_repeats=6)
    capped_voice = cap_per_chat(deduped_voice, max_per_chat=max_per_chat)

    # Pure holdout split BEFORE upsampling (zero train-eval leakage!)
    voice_train_base, voice_eval = split_train_eval(capped_voice, eval_ratio=eval_ratio)
    dpo_seeds = select_dpo_seeds(voice_train_base, max_seeds=dpo_seed_count)
    voice_train = upsample_scarce_tiers(voice_train_base, target_min_per_tier=350, max_repeat_factor=3)

    # Dedicated Agent & Diadem dataset (zero casual WhatsApp noise!)
    baked_bio = generate_parametric_bio_examples(owner_name=owner_name, structured_facts=facts)
    overrides = generate_live_override_examples(owner_name=owner_name)
    tools = generate_tool_router_examples()
    asst_seeds = generate_local_assistant_seed_examples(owner_name=owner_name)
    agent_train = baked_bio + overrides + tools + asst_seeds

    output_dir.mkdir(parents=True, exist_ok=True)
    n_vtrain = write_jsonl(output_dir / "voice_train.jsonl", voice_train)
    n_veval = write_jsonl(output_dir / "voice_eval.jsonl", voice_eval)
    n_dpo = write_jsonl(output_dir / "voice_dpo_seeds.jsonl", dpo_seeds)
    n_agent = write_jsonl(output_dir / "agent_train.jsonl", agent_train)

    rag = TiaraDossierRAG.build_and_export_bundle(
        owner_name=owner_name,
        structured_facts=facts,
        voice_examples=deduped_voice,
        out_bundle_path=output_dir / "tiara_memory_bundle.json",
        max_chat_episodes=500,
    )

    tier_counts: dict[str, int] = {}
    for ex in capped_voice:
        t = ex["metadata"]["tier"]
        tier_counts[t] = tier_counts.get(t, 0) + 1

    stats = {
        "raw_messages": len(events),
        "deduped_voice_pool": len(deduped_voice),
        "voice_train_rows": n_vtrain,
        "voice_eval_rows": n_veval,
        "voice_dpo_seeds": n_dpo,
        "agent_train_rows": n_agent,
        "memory_bundle_docs": len(rag.documents),
        "voice_by_tier": tier_counts,
    }
    (output_dir / "dual_lora_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Dual-LoRA v4 datasets for Project Tiara.")
    parser.add_argument("--my-names", nargs="+", required=True)
    parser.add_argument("--whatsapp", type=Path, default=None)
    parser.add_argument("--instagram", type=Path, default=None)
    parser.add_argument("--tiers", type=Path, default=None)
    parser.add_argument("--facts", type=Path, default=None)
    parser.add_argument("--max-per-chat", type=int, default=1800)
    parser.add_argument("--dpo-seeds", type=int, default=800)
    parser.add_argument("--out", type=Path, default=Path("data/processed_v4"))
    args = parser.parse_args()

    stats = build_dual_lora_datasets(
        my_names=args.my_names,
        output_dir=args.out,
        whatsapp_path=args.whatsapp,
        instagram_path=args.instagram,
        tiers_path=args.tiers,
        facts_path=args.facts,
        max_per_chat=args.max_per_chat,
        dpo_seed_count=args.dpo_seeds,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
