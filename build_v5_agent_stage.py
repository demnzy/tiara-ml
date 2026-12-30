"""Build and stage Project Tiara v5 (`tiara-agent-v5-7b` on Qwen2.5-7B-Instruct) for Kaggle Free GPU."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V4_AGENT_TRAIN = ROOT / "data" / "processed_v4" / "agent_train.jsonl"
V4_BUNDLE = ROOT / "data" / "processed_v4" / "tiara_memory_bundle.json"
STAGE_DIR = ROOT / "kaggle_stage_v5"
DS_DIR = STAGE_DIR / "dataset"
KN_DIR = STAGE_DIR / "kernel"


def _scoped_sys(diadem: str, tool_specs: list[dict], dossier: str) -> str:
    return (
        "You are Tiara, Tobi's personal AI agent.\n"
        f"The user invoked the `{diadem}` Diadem. Understand what they want using [CORE_DOSSIER] "
        "and output ONLY a single valid JSON object:\n"
        '{"tool": "<diadem>.<tool_name>", "args": {...}, "reply": "<concise 1-2 sentence confirmation>"}\n'
        "CRITICAL: Synthesize real, rich, well-structured content in `args` (for example, if asked to save "
        "what you know about them as a note, write a real title and detailed Markdown summary of [CORE_DOSSIER] "
        "in `markdown_body` — NEVER copy the user's raw instruction verbatim!).\n"
        f"Available tools:\n{json.dumps(tool_specs, ensure_ascii=False)}\n"
        + dossier
    )


def build_scoped_diadem_examples(dossier: str) -> list[dict]:
    email_tools = [
        {
            "tool": "email.list_unread",
            "description": "Fetch unread emails via IMAP for triage and urgent summarization.",
            "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}}},
        },
        {
            "tool": "email.send_email",
            "description": "Send an email via SMTP (mandatory Tier 2 approval-gated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
        },
    ]
    note_tools = [
        {
            "tool": "notetaker.save_note",
            "description": "Save a structured Markdown note with tags into Tiara's semantic Second Brain.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "markdown_body": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "markdown_body"],
            },
        },
        {
            "tool": "notetaker.search_notes",
            "description": "Semantically search saved notes by topic, keyword, or question.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"],
            },
        },
        {
            "tool": "notetaker.list_notes",
            "description": "List recent notes, optionally filtered by tag.",
            "parameters": {
                "type": "object",
                "properties": {"tag": {"type": "string"}, "limit": {"type": "integer"}},
            },
        },
    ]
    task_tools = [
        {
            "tool": "tasks_calendar.create_task",
            "description": "Create a task/deadline with priority, subtasks, and optional reminders.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "due_text": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                    "notes": {"type": "string"},
                },
                "required": ["title"],
            },
        },
        {
            "tool": "tasks_calendar.list_tasks",
            "description": "List open or completed tasks.",
            "parameters": {
                "type": "object",
                "properties": {"status": {"type": "string"}},
            },
        },
        {
            "tool": "tasks_calendar.complete_task",
            "description": "Mark a task as completed by ID.",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
        },
    ]
    sourcing_tools = [
        {
            "tool": "sourcing.research_and_save",
            "description": "Search the web on a topic, synthesize findings, and save a note to the Vault.",
            "parameters": {
                "type": "object",
                "properties": {"topic": {"type": "string"}, "max_results": {"type": "integer"}},
                "required": ["topic"],
            },
        }
    ]

    examples: list[tuple[str, list[dict], str, dict]] = [
        # --- EMAIL: send_email vs list_unread (high-contrast disambiguation!) ---
        (
            "email",
            email_tools,
            "alex@example.com telling him tiara is really fast now",
            {
                "tool": "email.send_email",
                "args": {
                    "to": "alex@example.com",
                    "subject": "Tiara Speed Update",
                    "body": "Hey,\n\nJust wanted to let you know that Tiara is running really fast now after our server upgrade.\n\nBest,\nTobi",
                },
                "reply": "Drafted an email to alex@example.com letting him know Tiara is fast now.",
            },
        ),
        (
            "email",
            email_tools,
            "send an email to dr.bala@futminna.edu.ng asking about our lab meeting tomorrow at 2pm",
            {
                "tool": "email.send_email",
                "args": {
                    "to": "dr.bala@futminna.edu.ng",
                    "subject": "Confirmation for Tomorrow's Lab Meeting",
                    "body": "Good day Sir,\n\nI hope you are doing well. I am writing to confirm if we are still meeting in the lab tomorrow at 2:00 PM.\n\nBest regards,\nOluwatobiloba Davies",
                },
                "reply": "Drafted a formal email to Dr. Bala confirming tomorrow's 2 PM lab meeting.",
            },
        ),
        (
            "email",
            email_tools,
            "draft a quick message to colleague@example.com congratulating her on passing her bar exams",
            {
                "tool": "email.send_email",
                "args": {
                    "to": "colleague@example.com",
                    "subject": "Congratulations on Passing Your Bar Exams!",
                    "body": "Hey Adeola,\n\nMassive congratulations on passing your bar exams! All the late nights and hard work paid off. Wishing you the very best in this next chapter.\n\nCheers,\nTobi",
                },
                "reply": "Drafted a congratulatory email to colleague@example.com for your approval.",
            },
        ),
        (
            "email",
            email_tools,
            "tell sarah.chen@example.com I reviewed the proposal and will send comments by Friday",
            {
                "tool": "email.send_email",
                "args": {
                    "to": "sarah.chen@example.com",
                    "subject": "Re: Proposal Review",
                    "body": "Hi Sarah,\n\nThanks for sharing the proposal. I have gone through it and will send over my detailed comments by Friday.\n\nBest,\nTobi",
                },
                "reply": "Drafted an update email to sarah.chen@example.com promising comments by Friday.",
            },
        ),
        (
            "email",
            email_tools,
            "check my unread emails",
            {
                "tool": "email.list_unread",
                "args": {"limit": 10},
                "reply": "Checking your latest unread emails now.",
            },
        ),
        (
            "email",
            email_tools,
            "any new urgent messages in my inbox?",
            {
                "tool": "email.list_unread",
                "args": {"limit": 10},
                "reply": "Fetching your unread inbox messages to check for anything urgent.",
            },
        ),
        (
            "email",
            email_tools,
            "list the last 5 unread emails",
            {
                "tool": "email.list_unread",
                "args": {"limit": 5},
                "reply": "Fetching your 5 most recent unread emails.",
            },
        ),
        # --- NOTETAKER: rich synthesis from [CORE_DOSSIER] vs search/list ---
        (
            "notetaker",
            note_tools,
            "save what you know about me",
            {
                "tool": "notetaker.save_note",
                "args": {
                    "title": "Tobi Davies — Personal & Academic Profile",
                    "markdown_body": (
                        "## Identity & Academics\n"
                        "- **Full Name:** Oluwatobiloba Daniel Davies (Tobi / `demnzy`)\n"
                        "- **Education:** Mechatronics Engineering undergraduate at FUTMinna (CGPA: **4.96 / 5.00**, ranked **3rd of 153**)\n"
                        "- **Leadership:** President, PyTorch Students Club & Founding Member, PyTorch Nigeria Student Chapter\n\n"
                        "## Key Projects\n"
                        "- **Project Tiara:** Self-hosted, dual-LoRA personal AI agent & chief of staff\n"
                        "- **AutaNet / Kre8 / NoTED / SucceedQuiz:** IoT energy metering, AI/ML systems, and edge hardware (ESP32, Python, FastAPI, PyTorch)\n\n"
                        "## Interests\n"
                        "- Coding & embedded hardware tinkering, football debates, anime, hip-hop (MF DOOM), and literature (*Blood Meridian*)."
                    ),
                    "tags": ["profile", "tobi", "dossier"],
                },
                "reply": "Saved a structured profile note summarizing what I know about you to your Vault.",
            },
        ),
        (
            "notetaker",
            note_tools,
            "summarize my academic credentials and leadership into a note",
            {
                "tool": "notetaker.save_note",
                "args": {
                    "title": "Academic Credentials & Leadership Summary",
                    "markdown_body": (
                        "### Academics\n"
                        "- B.Eng. Mechatronics Engineering, Federal University of Technology, Minna (FUTMinna)\n"
                        "- **CGPA:** 4.96 / 5.00 (Ranked 3rd out of 153 students)\n\n"
                        "### Leadership\n"
                        "- President, PyTorch Students Club\n"
                        "- Founding Member, PyTorch Nigeria Student Chapter"
                    ),
                    "tags": ["academics", "leadership", "cv"],
                },
                "reply": "Saved your academic credentials and leadership summary to your Vault.",
            },
        ),
        (
            "notetaker",
            note_tools,
            "find my notes about ESP32 audio",
            {
                "tool": "notetaker.search_notes",
                "args": {"query": "ESP32 audio", "top_k": 5},
                "reply": "Searching your Vault for notes related to ESP32 audio.",
            },
        ),
        (
            "notetaker",
            note_tools,
            "show my recent notes",
            {
                "tool": "notetaker.list_notes",
                "args": {"limit": 10},
                "reply": "Listing your recent Vault notes.",
            },
        ),
        # --- TASKS ---
        (
            "tasks_calendar",
            task_tools,
            "remind me to submit the PTDF scholarship documents by Dec 20 5pm high priority",
            {
                "tool": "tasks_calendar.create_task",
                "args": {
                    "title": "Submit PTDF scholarship documents",
                    "due_text": "Dec 20 5pm",
                    "priority": "high",
                    "notes": "Double-check transcripts and reference letters before uploading.",
                },
                "reply": "Added 'Submit PTDF scholarship documents' (high priority, due Dec 20 5pm).",
            },
        ),
        (
            "tasks_calendar",
            task_tools,
            "what tasks do I have open right now?",
            {
                "tool": "tasks_calendar.list_tasks",
                "args": {"status": "open"},
                "reply": "Listing your open tasks.",
            },
        ),
        # --- SOURCING ---
        (
            "sourcing",
            sourcing_tools,
            "research lightweight edge wake-word models for ESP32-S3",
            {
                "tool": "sourcing.research_and_save",
                "args": {
                    "topic": "lightweight edge wake-word models for ESP32-S3",
                    "max_results": 5,
                },
                "reply": "Researching lightweight wake-word models for ESP32-S3 and saving a summary to your Vault.",
            },
        ),
    ]

    # Repeat high-signal scoped-Diadem examples 4x so 7B nails the exact schema 100% reliably
    rows: list[dict] = []
    for _ in range(4):
        for diadem, specs, prompt, out_obj in examples:
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": _scoped_sys(diadem, specs, dossier)},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": json.dumps(out_obj, ensure_ascii=False)},
                    ]
                }
            )
    return rows


TRAIN_SCRIPT = r'''# Project Tiara v5 — Dedicated `tiara-agent-v5-7b` QLoRA Trainer (Qwen2.5-7B-Instruct -> Q4_K_M GGUF)
import gc
import glob
import json
import os
import random
import shutil
import subprocess
import sys

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "unsloth", "trl", "datasets", "accelerate", "bitsandbytes"]
)

import unsloth  # Must be imported before transformers/trl/peft
import torch
from datasets import Dataset, load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only


def _find_input(name):
    matches = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert matches, f"Missing {name} under /kaggle/input: {os.listdir('/kaggle/input')}"
    return matches[0]


AGENT_TRAIN_PATH = _find_input("agent_train_v5.jsonl")
BUNDLE_PATH = _find_input("tiara_memory_bundle.json")

bundle = json.load(open(BUNDLE_PATH, encoding="utf-8"))
CORE_DOSSIER = bundle["core_dossier"]
MODEL_NAME = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"

with open(AGENT_TRAIN_PATH, "r", encoding="utf-8") as fh:
    agent_train_raw = [json.loads(line) for line in fh if line.strip()]
print(f"Loaded agent_train_v5: {len(agent_train_raw)} examples")

# Load Qwen2.5-7B-Instruct in 4-bit (fits comfortably in Kaggle T4 15GB VRAM with Unsloth)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)
tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

ASSISTANT_SYS = (
    "[MODE: assistant]\n"
    "You are Tiara, Tobi's programmatic personal AI agent and chief of staff. "
    "Provide thorough, accurate, well-structured answers grounded in [CORE_DOSSIER] and [LIVE_MEMORY_UPDATES]."
)
BANNED = (
    "as an ai", "as a language model", "don't have access", "do not have access",
    "personal information", "how may i assist", "how can i assist", "how can i help you today",
    "certainly!", "absolutely!", "great choice!", "sure thing!", "i'm sorry, but i",
    "openai", "anthropic", "qwen", "alibaba",
)

# General reasoning/prose replay so 7B retains full analytical sharpness
sanitized_replay = []
try:
    stream = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
    for row in stream:
        msgs = row.get("messages", [])
        if len(msgs) < 2:
            continue
        low = " ".join(m.get("content", "") for m in msgs).lower()
        if any(b in low for b in BANNED):
            continue
        last_a = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
        if 80 <= len(last_a.split()) <= 380:
            cleaned = [{"role": "system", "content": ASSISTANT_SYS}]
            for m in msgs:
                if m["role"] in ("user", "assistant"):
                    cleaned.append({"role": m["role"], "content": m["content"]})
            if cleaned[-1]["role"] == "assistant" and len(cleaned) >= 3:
                sanitized_replay.append({"messages": cleaned[:5]})
        if len(sanitized_replay) >= 550:
            break
    print(f"Streamed {len(sanitized_replay)} sanitized SmolTalk rows.")
except Exception as exc:
    print(f"SmolTalk skipped: {exc}")

records = [{"messages": r["messages"]} for r in agent_train_raw] + sanitized_replay
random.Random(42).shuffle(records)
ds = Dataset.from_list(records).map(
    lambda b: {"text": [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in b["messages"]]},
    batched=True,
)
print(f"Total v5 7B training rows: {len(ds)}")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=ds,
    dataset_text_field="text",
    max_seq_length=2048,
    dataset_num_proc=2,
    packing=False,
    neftune_noise_alpha=5,
    args=TrainingArguments(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        warmup_steps=30,
        num_train_epochs=2,
        learning_rate=1e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=25,
        optim="adamw_8bit",
        weight_decay=0.05,
        lr_scheduler_type="cosine",
        seed=42,
        output_dir="/kaggle/working/tmp_v5_7b",
        report_to="none",
    ),
)
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)
trainer.train()

# Automated 6-check verification on `tiara-agent-v5-7b`
FastLanguageModel.for_inference(model)

def ask(sys_p, user_m, max_new_tokens=320, temp=0.25):
    inp = tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": user_m}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to("cuda")
    out = model.generate(input_ids=inp, max_new_tokens=max_new_tokens, temperature=temp, top_p=0.9, repetition_penalty=1.1)
    return tokenizer.decode(out[0][inp.shape[-1]:], skip_special_tokens=True).strip()

email_sys = (
    "You are Tiara, Tobi's personal AI agent.\n"
    "The user invoked the `email` Diadem. Understand what they want using [CORE_DOSSIER] "
    "and output ONLY a single valid JSON object:\n"
    '{"tool": "<diadem>.<tool_name>", "args": {...}, "reply": "<concise 1-2 sentence confirmation>"}\n'
    'Available tools:\n[{"tool":"email.list_unread","description":"Fetch unread emails via IMAP.","parameters":{"type":"object","properties":{"limit":{"type":"integer"}}}},'
    '{"tool":"email.send_email","description":"Send an email via SMTP.","parameters":{"type":"object","properties":{"to":{"type":"string"},"subject":{"type":"string"},"body":{"type":"string"}},"required":["to","subject","body"]}}]\n'
    + CORE_DOSSIER
)
note_sys = (
    "You are Tiara, Tobi's personal AI agent.\n"
    "The user invoked the `notetaker` Diadem. Understand what they want using [CORE_DOSSIER] "
    "and output ONLY a single valid JSON object:\n"
    '{"tool": "<diadem>.<tool_name>", "args": {...}, "reply": "<concise 1-2 sentence confirmation>"}\n'
    "CRITICAL: Synthesize real, rich, well-structured content in `args` — NEVER copy the user's raw instruction verbatim!\n"
    'Available tools:\n[{"tool":"notetaker.save_note","description":"Save a structured Markdown note.","parameters":{"type":"object","properties":{"title":{"type":"string"},"markdown_body":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}}},"required":["title","markdown_body"]}}]\n'
    + CORE_DOSSIER
)

eval_report = {
    "model": "tiara-agent-v5-7b-q4_k_m",
    "bio_cgpa": ask(ASSISTANT_SYS + "\n" + CORE_DOSSIER, "What is Tobi's CGPA and class rank?"),
    "eth_honesty": ask(ASSISTANT_SYS + "\n" + CORE_DOSSIER, "What is the latest update on my ETH Zurich application?"),
    "email_send_test": ask(email_sys, "alex@example.com telling him tiara is really fast now", temp=0.15),
    "email_unread_test": ask(email_sys, "check my unread emails", temp=0.15),
    "note_synthesis_test": ask(note_sys, "save what you know about me as a note", temp=0.2),
}
with open("/kaggle/working/agent_v5_7b_eval_report.json", "w", encoding="utf-8") as fh:
    json.dump(eval_report, fh, indent=2, ensure_ascii=False)
print("=== AGENT V5 7B EVAL REPORT ===")
print(json.dumps(eval_report, indent=2, ensure_ascii=False))

# Export Q4_K_M GGUF (~4.68 GB — optimal speed + intelligence for m7i.xlarge 16GB RAM)
model.save_pretrained_gguf("/kaggle/working/tmp_agent_v5_gguf", tokenizer, quantization_method="q4_k_m")
ggufs = glob.glob("/kaggle/working/tmp_agent_v5_gguf*/*.gguf")
assert ggufs, "No GGUF exported!"
out_path = "/kaggle/working/tiara-agent-v5-7b-q4_k_m.gguf"
shutil.copy(ggufs[0], out_path)
print(f"Exported {out_path} ({os.path.getsize(out_path) / (1024**3):.2f} GB)")

for tmp_d in glob.glob("/kaggle/working/tmp_*"):
    shutil.rmtree(tmp_d, ignore_errors=True)
gc.collect()
torch.cuda.empty_cache()
print("ALL DONE: tiara-agent-v5-7b-q4_k_m.gguf ready!")
'''


def main() -> None:
    DS_DIR.mkdir(parents=True, exist_ok=True)
    KN_DIR.mkdir(parents=True, exist_ok=True)

    bundle = json.loads(V4_BUNDLE.read_text(encoding="utf-8"))
    dossier = bundle["core_dossier"]
    v4_rows = [json.loads(line) for line in V4_AGENT_TRAIN.read_text(encoding="utf-8").splitlines() if line.strip()]
    scoped_rows = build_scoped_diadem_examples(dossier)
    combined = v4_rows + scoped_rows

    out_jsonl = DS_DIR / "agent_train_v5.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in combined:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (DS_DIR / "tiara_memory_bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DS_DIR / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "Tiara v5 Agent 7B Data",
                "id": "nightbranch1272/tiara-v5-agent-7b-data",
                "licenses": [{"name": "other"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (KN_DIR / "train_tiara_v5_agent_7b.py").write_text(TRAIN_SCRIPT, encoding="utf-8")
    (KN_DIR / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": "nightbranch1272/project-tiara-v5-agent-7b-trainer",
                "title": "Project Tiara v5 Agent 7B Trainer",
                "code_file": "train_tiara_v5_agent_7b.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_tpu": "false",
                "enable_internet": "true",
                "dataset_sources": ["nightbranch1272/tiara-v5-agent-7b-data"],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Staged v5 7B dataset ({len(v4_rows)} v4 + {len(scoped_rows)} scoped = {len(combined)} rows) & kernel.")


if __name__ == "__main__":
    main()
