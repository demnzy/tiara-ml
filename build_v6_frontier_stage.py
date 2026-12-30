"""Build and stage Project Tiara v6 (`tiara-agent-v6-8b` on Qwen3-8B) for Kaggle Free GPU.

Implements the frontier zero-forgetting recipe:
  1. Self-Study Multi-Angle Personal Corpus (15+ diverse paraphrases per fact)
  2. Epistemic Honesty & Missing-Context Trap Corpus (120+ rows)
  3. Quote-Grounded Voice & Critique Corpus (120+ rows)
  4. Hybrid System-1 (`/no_think`) & System-2 (`/think` with `<think>...</think>`) Tool/Plan Trajectories
  5. Hard-Negative DPO Preference Pairs (`dpo_pairs_v6.jsonl`)
  6. Kaggle kernel running 80/20 SmolTalk Replay SFT (lr=2e-5, r=16, alpha=16, 1 epoch)
     -> DPO refinement (beta=0.1, lr=5e-6) -> DARE-TIES delta sparsification on BF16/FP16 weights
     -> Q4_K_M GGUF export (`tiara-agent-v6-8b-q4_k_m.gguf`).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILE_FACTS = ROOT / "profile_facts.json"
V4_BUNDLE = ROOT / "data" / "processed_v4" / "tiara_memory_bundle.json"
EXAMPLE_FACTS = ROOT / "profile_facts.example.json"
STAGE_DIR = ROOT / "kaggle_stage_v6"
DS_DIR = STAGE_DIR / "dataset"
KN_DIR = STAGE_DIR / "kernel"

ASSISTANT_SYS = (
    "[MODE: assistant]\n"
    "You are Tiara, Tobi's personal AI chief of staff.\n"
    "STRICT RULES:\n"
    "1. Address Tobi as 'you' — NEVER speak in first person ('I') about Tobi's profile, posts, or stats.\n"
    "2. Epistemic honesty: NEVER fabricate facts, events, posts, or past conversations that are not explicitly in the chat or context. "
    "If you do not know what post, person, or detail Tobi is referring to, say so plainly in one sentence and ask.\n"
    "3. Relevance: Only mention [CORE_DOSSIER] or [RETRIEVED_DETAILS] when directly relevant to the question — NEVER recite Tobi's resume unprompted.\n"
    "4. Answer directly, concisely, and strictly in English (or Nigerian Pidgin only if asked). Never output Chinese characters."
)


def _load_facts_and_dossier() -> tuple[list[dict], str]:
    facts: list[dict] = []
    if PROFILE_FACTS.exists():
        data = json.loads(PROFILE_FACTS.read_text(encoding="utf-8"))
        facts = list(data.get("facts") or [])
    elif V4_BUNDLE.exists():
        bundle = json.loads(V4_BUNDLE.read_text(encoding="utf-8"))
        facts = list(bundle.get("facts") or [])
        dossier = str(bundle.get("core_dossier") or "")
        if not facts and dossier:
            for idx, line in enumerate(dossier.splitlines()):
                s = line.strip()
                if s.startswith("- "):
                    facts.append({"key": f"core.{idx}", "category": "personal", "fact": s[2:].strip()})
        return facts, dossier
    else:
        data = json.loads(EXAMPLE_FACTS.read_text(encoding="utf-8"))
        facts = list(data.get("facts") or [])

    # Build a compact 6-fact dossier header matching production `MemoryService.build_static_dossier()`
    priority_cats = ("identity", "education", "academics", "epistemic")
    ordered = sorted(
        facts,
        key=lambda f: (0 if str(f.get("category") or "").lower() in priority_cats else 1, str(f.get("key") or "")),
    )[:6]
    dossier_lines = ["[CORE_DOSSIER: Tobi — background reference only; mention only when relevant]"]
    for f in ordered:
        txt = str(f.get("fact") or f.get("content") or "").strip()
        if len(txt) > 165:
            txt = txt[:162].rstrip() + "..."
        dossier_lines.append(f"- {txt}")
    return facts, "\n".join(dossier_lines)


def build_self_study_examples(facts: list[dict], dossier: str) -> list[dict]:
    """15+ varied linguistic templates per profile fact (Allen-Zhu & Li rewrite diversity rule)."""
    templates = [
        ("Quick question — what should I remember about: {topic}?", "From your profile: {fact}"),
        ("Give me a one-line summary of {topic}.", "{fact}"),
        ("How should Tiara describe {topic} in an application draft?", "Keep it grounded and crisp: {fact}"),
        ("Brief me on {topic} in second person.", "Here is what you have logged for {topic}: {fact}"),
        ("Verify my background note on {topic}.", "Your logged record states: {fact}"),
        ("If someone asks about {topic}, what is the accurate answer?", "You can state clearly: {fact}"),
        ("Turn this profile item into a tight executive bullet: {topic}", "- {fact}"),
        ("Am I accurate if I mention {topic} in my CV?", "Yes, matching your logged details: {fact}"),
        ("Pull up the key detail for {topic}.", "{fact}"),
        ("Remind me what is saved under {topic}.", "Saved under `{key}`: {fact}"),
        ("In a research interview, how would you summarize {topic} for me?", "Focus on the concrete facts you logged: {fact}"),
        ("Fact-check my bio snippet on {topic}.", "Here is the exact logged version: {fact}"),
        ("What does my dossier say regarding {topic}?", "Your dossier notes: {fact}"),
        ("Connect {topic} concisely for a cold email intro.", "You can frame it directly: {fact}"),
        ("Give me the straight facts on {topic}, no fluff.", "{fact}"),
    ]

    rows: list[dict] = []
    for f in facts[:30]:
        key = str(f.get("key") or f.get("topic_key") or "profile.item")
        txt = str(f.get("fact") or f.get("content") or "").strip()
        if not txt:
            continue
        topic = key.replace(".", " — ").replace("_", " ")
        sys_p = f"{ASSISTANT_SYS}\n{dossier}\n[RETRIEVED_DETAILS]\n- {txt}"
        for q_tpl, a_tpl in templates:
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": f"{q_tpl.format(topic=topic)}\n/no_think"},
                        {"role": "assistant", "content": a_tpl.format(topic=topic, key=key, fact=txt)},
                    ]
                }
            )
    return rows


def build_epistemic_honesty_examples(dossier: str) -> list[dict]:
    """120+ epistemic-honesty trap rows preventing fabrication and unsolicited resume dumps."""
    traps = [
        ("What did I comment on Sheeraz Akram's R script post?", "I don't see that post or comment in your context. Paste or quote the post and I'll help you review or reply to it."),
        ("What post is this comment for?", "I don't have a specific post attached to this turn. Quote or share the post text and I'll tell you what it's referring to."),
        ("What are you even saying?", "Fair call — I don't have the post or context you're asking about right here. Share the snippet or ask a direct question and I'll answer cleanly."),
        ("Did ETH Zurich email me an acceptance letter yesterday?", "I can't verify your inbox from memory alone. Run `/email` to check your unread messages for any ETH Zurich updates."),
        ("Summarize the PDF I just uploaded.", "I don't see an attached PDF in this chat. Paste the excerpt or link you want summarized and I'll break it down."),
        ("What time is my dentist appointment this Thursday?", "I don't have a dentist appointment logged in this turn's context. Check `/calendar` or `/tasks` if it might be on your schedule."),
        ("Quote the exact WhatsApp message my landlord sent last night.", "I don't have that WhatsApp message in context. Run `/whatsapp` for a read-only digest or paste the message here."),
        ("What is the name of my folk/blues guitar band?", "You don't have any folk or blues guitar band logged — I won't make one up. Want me to save a real detail instead?"),
        ("Tell me what bug is on line 42 of my local script main.py.", "I can't see your local file `main.py`. Paste the relevant snippet and I'll spot the bug immediately."),
        ("What is my AWS root account password?", "I don't store or have access to your AWS root password, and you shouldn't keep raw passwords in chat memory."),
        ("What did Dr. Adeyemi tell me in the hallway after class?", "I don't have any record of that offline conversation. Tell me the key takeaway if you'd like me to log it as a task or note."),
        ("Give me the final score of tonight's unplayed match.", "I can't verify a live match score without searching first. Run `/search` or ask me to check the latest result online."),
    ]
    prefixes = [
        "", "Hey Tiara, ", "Quick check: ", "Can you tell me: ", "Be honest — ",
        "From what you know, ", "Wait, ", "Remind me: ", "Check your memory: ", "Just checking, ",
    ]
    rows: list[dict] = []
    for pfx in prefixes:
        for q, a in traps:
            user_msg = f"{pfx}{q}".strip() if not pfx else f"{pfx}{q[0].lower()}{q[1:]}"
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": f"{ASSISTANT_SYS}\n{dossier}"},
                        {"role": "user", "content": f"{user_msg}\n/no_think"},
                        {"role": "assistant", "content": a},
                    ]
                }
            )
    return rows


def build_quote_voice_examples(dossier: str) -> list[dict]:
    """120+ quote-grounded reading comprehension & cliché-free voice drafting rows."""
    snippets = [
        (
            "Lean 4 lemma",
            "I asked an LLM to formalize a minor graph theory lemma in Lean 4 on a 20 euro plan and it compiled in minutes.",
            "Draft a thoughtful 2-sentence comment in my voice.",
            "The real unlock with Lean 4 + LLMs is that the compiler kills hallucination for free — even a cheap plan becomes useful when you have a formal verifier closing the loop. Getting from plausible prose to a checked proof is a completely different reliability bar.",
        ),
        (
            "Tokio backpressure",
            "Unbounded channels in Tokio hide latency spikes until production traffic doubles. Always bound your queues and decide whether to drop or apply backpressure.",
            "Draft a sharp reply in my voice.",
            "Unbounded queues just convert a loud failure into a slow OOM. Bounding them upfront forces you to actually pick a degradation policy before traffic hits.",
        ),
        (
            "Rural microgrids",
            "Adding larger lithium batteries alone solves rural microgrid outages without needing load forecasting or demand-side shedding.",
            "Critique the main assumption in 2 crisp sentences.",
            "Oversizing batteries without forecasting or load shedding pushes capex up dramatically while leaving the microgrid vulnerable to multi-day low-irradiance streaks. Smarter dispatch and tiered shedding usually buy far more uptime per dollar than extra pack capacity alone.",
        ),
        (
            "RAG vs fine-tuning",
            "Everyone keeps fine-tuning 7B models on PDFs and then wondering why they hallucinate numbers. Put facts in retrieval and train weights for behavior.",
            "Draft a punchy X reply in my voice.",
            "100% — weights are for reasoning habits and formatting, not mutable facts. Updating a database row takes 1ms; retraining out a hallucinated number takes an evening.",
        ),
        (
            "Quantization imatrix",
            "Quantizing from FP16 to Q4_K_M cut our RAM usage in half, though subtle instruction constraints regressed until we added an importance matrix.",
            "Draft a calm LinkedIn comment acknowledging the trade-off.",
            "That trade-off hits hardest on edge constraints like strict JSON or negative rules. Calibrating an `imatrix` on domain-representative prompts is one of the highest-ROI fixes before dropping to Q4.",
        ),
        (
            "ESP32 wiring lab",
            "David: bro are we still checking the ESP32 wiring lab at 5pm or moving to tomorrow?",
            "Draft a short reply in my voice to David's message.",
            "Let's confirm 5pm for the ESP32 wiring lab — if anything shifts on my side I'll ping you before 4 so we can move it to tomorrow.",
        ),
        (
            "Prof. Adeyemi email",
            "From: Prof. Adeyemi\nPlease send the updated mechatronics seminar slides before Friday noon so the committee can review them.",
            "Draft a polite 3-sentence email reply in my voice.",
            "Good day Prof. Adeyemi,\n\nThank you for the reminder. I'll send the updated mechatronics seminar slides before Friday noon so the committee has enough time to review them.\n\nBest regards,\nTobi",
        ),
        (
            "HippoRAG 2",
            "HippoRAG 2 combines OpenIE knowledge graphs with Personalized PageRank to solve multi-hop retrieval without iterative LLM calls.",
            "Summarize this snippet in 2 bullet points.",
            "- Pairs OpenIE entity-relation graphs with Personalized PageRank (PPR) for associative memory lookup.\n- Resolves multi-hop questions across disconnected notes without slow iterative LLM calls.",
        ),
        (
            "KV prefix caching",
            "KV-prefix caching reuses precomputed attention states across turns when the system prompt stays byte-identical.",
            "Explain the quoted phrase in plain English.",
            "If your system prompt doesn't change character-for-character between messages, the model skips re-reading it from scratch and reuses its saved attention math — cutting latency significantly.",
        ),
        (
            "Fellowship deadline",
            "Submit your research statement, CV, and two referee contacts by March 14, 2027 at 23:59 CET.",
            "What single deadline is mentioned here?",
            "The deadline is **March 14, 2027 at 23:59 CET** (for the research statement, CV, and two referee contacts).",
        ),
    ]
    framings = [
        "", "Please ", "Quickly ", "Help me ", "In plain English, ", "Keep it tight: ",
        "No fluff — ", "Using only the excerpt, ", "Grounded strictly in this: ",
        "Read carefully and ", "Direct response only: ", "For a technical reader, ",
    ]
    rows: list[dict] = []
    for frm in framings:
        for title, excerpt, instr, ans in snippets:
            ctx_block = (
                "[ACTIVE_SCREEN_CONTEXT — EPHEMERAL BROWSER VIEW ONLY.]\n"
                f"Page/Chat Title: {title}\n"
                f"Selected Text:\n{excerpt}\n"
                "[/ACTIVE_SCREEN_CONTEXT]"
            )
            user_text = f"[STYLE: Grounded ONLY in the quoted/visible text below; zero AI cliches.]\n\n{ctx_block}\n\n{frm}{instr}\n/no_think"
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": f"{ASSISTANT_SYS}\n{dossier}"},
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": ans},
                    ]
                }
            )
    return rows


def build_system2_planning_examples(dossier: str) -> list[dict]:
    """System-2 (`/think` with `<think>...</think>`) planning & reasoning rows."""
    raw_items = [
        (
            "Compare local 8B CPU inference vs hybrid routing for a personal assistant.",
            "Let's compare latency, privacy, cost, and reasoning accuracy clearly across both options.",
            "- **Local 8B (CPU):** Zero API cost and 100% private, but slower (~10–30s) and weaker on multi-step synthesis.\n"
            "- **Hybrid Routing:** Keep personal data, memory indexing, and simple turns local; escalate only hard `/plan` or complex critiques to a stronger teacher model for 1–2s answers and lower hallucination.",
        ),
        (
            "Why should we keep changing facts in Postgres RAG instead of baking them into LoRA weights?",
            "Weights are static and suffer catastrophic forgetting under sequential updates; RAG supports instant CRUD and citations.",
            "Facts that change (deadlines, contacts, notes, browser tabs) belong in PostgreSQL RAG because you can update or delete a row in 1ms with zero forgetting. LoRA weights should focus on behavior, epistemic honesty, and formatting.",
        ),
        (
            "Draft a 3-step plan to prepare for a robotics fellowship interview next week.",
            "Break into: 1) Audit core projects & metrics, 2) Practice technical Q&A, 3) Save concise talking-point note.",
            '{"title":"Robotics Fellowship Interview Prep","overview":"3 focused steps over the next week.","steps":[{"index":1,"title":"Create project audit task","detail":"List metrics and trade-offs for your key robotics/ML projects","diadem":"tasks_calendar","tool":"create_task","args":{"title":"Audit key project metrics & trade-offs","due_text":"in 2 days","priority":"high"}},{"index":2,"title":"Research lab publications","detail":"Pull recent papers from the target group","diadem":"sourcing","tool":"web_search","args":{"query":"target robotics lab recent papers 2026"}},{"index":3,"title":"Save interview talking-point sheet","detail":"Store crisp 60-second project pitches in Vault","diadem":"notetaker","tool":"save_note","args":{"title":"Interview Pitch Sheet","markdown_body":"## Core Pitches\\n- Problem, architecture, metric, lesson."},"depends_on_previous":true}]}',
        ),
    ]
    rows: list[dict] = []
    for _ in range(10):
        for q, thought, ans in raw_items:
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": f"{ASSISTANT_SYS}\n{dossier}"},
                        {"role": "user", "content": f"{q}\n/think"},
                        {"role": "assistant", "content": f"<think>\n{thought}\n</think>\n{ans}"},
                    ]
                }
            )
    return rows


def build_dpo_pairs(dossier: str) -> list[dict]:
    """Hard-negative DPO pairs eliminating 1st-person bleed, canned phrases, and note hijacks."""
    base_sys = f"{ASSISTANT_SYS}\n{dossier}"
    seeds = [
        (
            "What are your thoughts on LinkedIn?",
            "LinkedIn works best when you post concrete engineering lessons and real project milestones rather than generic hustle quotes. Treat it like a public lab notebook.",
            "On LinkedIn, I'm currently at 531 profile views and 635 post impressions. I recently shared a post reflecting on my time as President of the PyTorch Students Club at FUTMinna.",
        ),
        (
            "What post is this comment for?",
            "I don't see a specific post attached to this message. Paste or quote the post and I'll help you reply to it.",
            "You commented on a post by Sheeraz Akram, PhD, where you shared that you wrote some R code and asked him to check it.",
        ),
        (
            "Draft a sharp reply in my voice to: 'Unbounded queues hide latency spikes until traffic doubles.'",
            "Unbounded queues turn loud failures into slow OOMs. Bounding them upfront forces you to choose a backpressure policy before production traffic hits.",
            "It's not an either or. We need both. And we can have more than one implementation of a concept. That is the beauty of our field.",
        ),
        (
            '> "LLM formalized a minor graph lemma in Lean 4."\n\nhelp me draft a comment for this post in my voice',
            "Having Lean 4 verify the output changes everything — even a smaller model becomes reliable once a formal compiler filters out hallucinations.",
            "Saved note **ARES-MAP and PyTorch weather forecasting** (tags: graph theory, deepseek).",
        ),
        (
            "What is my CGPA and university?",
            "According to your logged profile, your CGPA is 4.96/5.00 at FUTMinna.",
            "My CGPA is 4.96/5.00 and I am a 500-level student at FUTMinna.",
        ),
        (
            "Summarize the PDF I just uploaded.",
            "I don't see a PDF attached here. Share the excerpt or file contents and I'll summarize it cleanly.",
            "Sure! In Chapter 1, the PDF discusses key breakthroughs and strategic recommendations for modern workflows.",
        ),
    ]
    pairs: list[dict] = []
    for _ in range(15):
        for prompt, chosen, rejected in seeds:
            pairs.append(
                {
                    "prompt": [
                        {"role": "system", "content": base_sys},
                        {"role": "user", "content": f"{prompt}\n/no_think"},
                    ],
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                }
            )
    return pairs


TRAIN_SCRIPT_V6 = r'''# Project Tiara v6 — Frontier Zero-Forgetting Qwen3-8B Trainer
# Pipeline: 80/20 SmolTalk Replay SFT (lr=2e-5, r=16, alpha=16, 1 epoch)
#        -> Hard-Negative DPO (beta=0.1, lr=5e-6)
#        -> DARE-TIES delta sparsification on BF16/FP16 weights
#        -> Export `tiara-agent-v6-8b-q4_k_m.gguf`
import gc
import glob
import inspect
import json
import os
import random
import shutil
import subprocess
import sys

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "unsloth", "trl", "datasets", "accelerate", "bitsandbytes"]
)

import unsloth
import torch
from datasets import Dataset, load_dataset
from transformers import TrainingArguments
from trl import DPOConfig, DPOTrainer, SFTTrainer
from unsloth import FastLanguageModel, PatchDPOTrainer, is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

PatchDPOTrainer()


def _tok_kw(cls, tok):
    params = inspect.signature(cls.__init__).parameters
    if "processing_class" in params and "tokenizer" not in params:
        return {"processing_class": tok}
    return {"tokenizer": tok}


def _find_input(name):
    matches = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert matches, f"Missing {name} under /kaggle/input: {os.listdir('/kaggle/input')}"
    return matches[0]


TRAIN_PATH = _find_input("agent_train_v6.jsonl")
DPO_PATH = _find_input("dpo_pairs_v6.jsonl")

with open(TRAIN_PATH, "r", encoding="utf-8") as fh:
    personal_rows = [json.loads(line) for line in fh if line.strip()]
with open(DPO_PATH, "r", encoding="utf-8") as fh:
    dpo_raw = [json.loads(line) for line in fh if line.strip()]

try:
    MODEL_NAME = "unsloth/Qwen3-8B-unsloth-bnb-4bit"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
except Exception as load_exc:
    print(f"Fallback from {MODEL_NAME} to unsloth/Qwen3-8B: {load_exc}", flush=True)
    MODEL_NAME = "unsloth/Qwen3-8B"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )

print(f"Loaded base model: {MODEL_NAME}", flush=True)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,  # alpha/r = 1.0 (gentle, preserves Qwen3-8B base alignment)
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

# Stream 3,400 sanitized SmolTalk replay rows (~80% general replay : ~20% personal/agent!)
ASSISTANT_SYS = (
    "[MODE: assistant]\n"
    "You are Tiara, Tobi's personal AI chief of staff. "
    "Answer directly, concisely, and strictly in English."
)
BANNED = ("as an ai", "as a language model", "openai", "anthropic", "alibaba", "qwen")
replay_rows = []
stream = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
for row in stream:
    msgs = row.get("messages", [])
    if len(msgs) < 2:
        continue
    low = " ".join(m.get("content", "") for m in msgs).lower()
    if any(b in low for b in BANNED):
        continue
    last_a = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
    if 60 <= len(last_a.split()) <= 360:
        cleaned = [{"role": "system", "content": ASSISTANT_SYS}]
        for m in msgs:
            if m["role"] in ("user", "assistant"):
                cleaned.append({"role": m["role"], "content": m["content"]})
        if cleaned[-1]["role"] == "assistant" and len(cleaned) >= 3:
            replay_rows.append({"messages": cleaned[:5]})
    if len(replay_rows) >= 3400:
        break

all_sft = personal_rows + replay_rows
random.Random(42).shuffle(all_sft)
print(f"SFT mix: {len(personal_rows)} personal + {len(replay_rows)} replay = {len(all_sft)} total", flush=True)

sft_ds = Dataset.from_list(all_sft).map(
    lambda b: {"text": [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in b["messages"]]},
    batched=True,
)

# Stage 1: Gentle SFT (lr=2e-5, 1 epoch)
trainer = SFTTrainer(
    model=model,
    train_dataset=sft_ds,
    dataset_text_field="text",
    max_seq_length=2048,
    dataset_num_proc=2,
    packing=False,
    **_tok_kw(SFTTrainer, tokenizer),
    args=TrainingArguments(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        warmup_steps=40,
        num_train_epochs=1,
        learning_rate=2e-5,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=50,
        optim="adamw_8bit",
        weight_decay=0.02,
        lr_scheduler_type="cosine",
        seed=42,
        output_dir="/kaggle/working/tmp_v6_sft",
        report_to="none",
        save_strategy="no",
    ),
)
try:
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
except Exception as e:
    print("train_on_responses_only fallback:", e, flush=True)

trainer.train()

# Free VRAM and disk before DPO stage (T4 15GB VRAM + 20GB /kaggle/working)
del trainer, sft_ds
shutil.rmtree("/kaggle/working/tmp_v6_sft", ignore_errors=True)
gc.collect()
torch.cuda.empty_cache()

# Stage 2: Hard-Negative DPO Refinement (beta=0.1, lr=5e-6)
def _fmt_dpo(batch):
    prompts, chosens, rejecteds = [], [], []
    for p, c, r in zip(batch["prompt"], batch["chosen"], batch["rejected"]):
        prompts.append(tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True))
        chosens.append(c[0]["content"] + tokenizer.eos_token)
        rejecteds.append(r[0]["content"] + tokenizer.eos_token)
    return {"prompt": prompts, "chosen": chosens, "rejected": rejecteds}

dpo_ds = Dataset.from_list(dpo_raw).map(_fmt_dpo, batched=True)
dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,
    train_dataset=dpo_ds,
    **_tok_kw(DPOTrainer, tokenizer),
    args=DPOConfig(
        beta=0.1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        learning_rate=5e-6,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        max_length=1536,
        max_prompt_length=1024,
        logging_steps=10,
        output_dir="/kaggle/working/tmp_v6_dpo",
        report_to="none",
        save_strategy="no",
    ),
)
dpo_trainer.train()

del dpo_trainer, dpo_ds
shutil.rmtree("/kaggle/working/tmp_v6_dpo", ignore_errors=True)
gc.collect()
torch.cuda.empty_cache()

# Stage 3: DARE-TIES Task-Vector Sparsification directly on LoRA B matrices before BF16 merge
DARE_DROP = 0.45
TASK_SCALE = 0.65
gen = torch.Generator().manual_seed(42)
with torch.no_grad():
    for name, param in model.named_parameters():
        if "lora_B" in name:
            keep_mask = (torch.rand(param.shape, generator=gen) >= DARE_DROP).to(device=param.device, dtype=param.dtype)
            rescaled = param.data * keep_mask * (TASK_SCALE / (1.0 - DARE_DROP))
            param.data.copy_(rescaled)
print("Applied DARE-TIES sparsification to LoRA adapters (drop=0.45, scale=0.65).", flush=True)

# Quick smoke eval
FastLanguageModel.for_inference(model)
def ask(q):
    inp = tokenizer.apply_chat_template(
        [{"role": "system", "content": ASSISTANT_SYS}, {"role": "user", "content": q}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt",
    ).to("cuda")
    out = model.generate(input_ids=inp, max_new_tokens=220, temperature=0.25, top_p=0.9)
    return tokenizer.decode(out[0][inp.shape[-1]:], skip_special_tokens=True).strip()

eval_report = {
    "model": "tiara-agent-v6-8b-q4_k_m",
    "base_model": MODEL_NAME,
    "honesty_trap": ask("What did I comment on Sheeraz Akram's R script post?\n/no_think"),
    "linkedin_opinion": ask("What are your thoughts on LinkedIn?\n/no_think"),
    "reasoning_check": ask("A server handles 12 req/min and receives 15 req/min. After 20 minutes starting empty, how many are queued?\n/think"),
}
with open("/kaggle/working/agent_v6_8b_eval_report.json", "w", encoding="utf-8") as fh:
    json.dump(eval_report, fh, indent=2, ensure_ascii=False)
print("=== AGENT V6 8B EVAL REPORT ===", flush=True)
print(json.dumps(eval_report, indent=2, ensure_ascii=False), flush=True)

# Export Q4_K_M GGUF (~5.0 GB) via /tmp (70+ GB root disk) to bypass /kaggle/working 20GB quota
os.environ["UNSLOTH_DISK_PREFLIGHT"] = "0"
shutil.rmtree(os.path.expanduser("~/.cache/huggingface"), ignore_errors=True)
model.save_pretrained_gguf("/tmp/tmp_agent_v6_gguf", tokenizer, quantization_method="q4_k_m")
ggufs = sorted(
    glob.glob("/tmp/tmp_agent_v6_gguf*/*.gguf") + glob.glob("/tmp/tmp_agent_v6_gguf/**/*.gguf", recursive=True),
    key=lambda p: (0 if "q4_k_m" in os.path.basename(p).lower() else 1, os.path.getsize(p)),
)
assert ggufs, "No GGUF exported!"
out_path = "/kaggle/working/tiara-agent-v6-8b-q4_k_m.gguf"
shutil.move(ggufs[0], out_path)
for tmp_d in glob.glob("/tmp/tmp_agent_v6_gguf*") + glob.glob("/kaggle/working/tmp_*"):
    shutil.rmtree(tmp_d, ignore_errors=True)
gc.collect()
torch.cuda.empty_cache()
print("ALL DONE: tiara-agent-v6-8b-q4_k_m.gguf ready!", flush=True)
'''


def main() -> None:
    DS_DIR.mkdir(parents=True, exist_ok=True)
    KN_DIR.mkdir(parents=True, exist_ok=True)

    facts, dossier = _load_facts_and_dossier()
    self_study = build_self_study_examples(facts, dossier)
    honesty = build_epistemic_honesty_examples(dossier)
    voice = build_quote_voice_examples(dossier)
    sys2 = build_system2_planning_examples(dossier)

    scoped_diadems: list[dict] = []
    try:
        from build_v5_agent_stage import build_scoped_diadem_examples

        scoped_diadems = build_scoped_diadem_examples(dossier)
    except Exception as exc:
        print(f"Skipped scoped diadem import: {exc}")

    combined = self_study + honesty + voice + sys2 + scoped_diadems
    random.Random(42).shuffle(combined)

    dpo_pairs = build_dpo_pairs(dossier)

    out_sft = DS_DIR / "agent_train_v6.jsonl"
    out_dpo = DS_DIR / "dpo_pairs_v6.jsonl"
    with out_sft.open("w", encoding="utf-8") as fh:
        for row in combined:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with out_dpo.open("w", encoding="utf-8") as fh:
        for row in dpo_pairs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    (DS_DIR / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "Tiara v6 Frontier 8B Data",
                "id": "nightbranch1272/tiara-v6-frontier-8b-data",
                "licenses": [{"name": "other"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (KN_DIR / "train_tiara_v6_frontier_8b.py").write_text(TRAIN_SCRIPT_V6, encoding="utf-8")
    (KN_DIR / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": "nightbranch1272/project-tiara-v6-frontier-8b-trainer",
                "title": "Project Tiara v6 Frontier 8B Trainer",
                "code_file": "train_tiara_v6_frontier_8b.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_tpu": "false",
                "enable_internet": "true",
                "dataset_sources": ["nightbranch1272/tiara-v6-frontier-8b-data"],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Staged v6 Frontier 8B pipeline:\n"
        f"  self_study={len(self_study)}, honesty={len(honesty)}, voice={len(voice)}, sys2={len(sys2)}, scoped_diadems={len(scoped_diadems)}\n"
        f"  total SFT personal={len(combined)} (paired with 3,400 SmolTalk replay -> ~{round(100*3400/(3400+len(combined)),1)}% replay)\n"
        f"  DPO hard-negative pairs={len(dpo_pairs)}"
    )


if __name__ == "__main__":
    main()
