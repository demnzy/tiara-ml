"""Headless Kaggle GPU Training Launcher for Project Tiara v3.

Creates/updates a PRIVATE Kaggle dataset with `train.jsonl` and
`tiara_memory_bundle.json`, pushes a PRIVATE GPU-enabled headless training
notebook that trains QLoRA v3, runs an 8-check benchmark report, and exports
`tiara-voice-v3-q5_k_m.gguf` directly to `/kaggle/working/` for download via
`kaggle kernels output`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

DATASET_SLUG = "tiara-v3-private-data"
KERNEL_SLUG = "project-tiara-v3-qlora-trainer"


def _resolve_kaggle_username(explicit: str | None = None) -> str:
    if explicit:
        return explicit.strip()
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"].strip()
    kjson = Path.home() / ".kaggle" / "kaggle.json"
    if kjson.exists():
        data = json.loads(kjson.read_text(encoding="utf-8"))
        if data.get("username"):
            return str(data["username"]).strip()
    raise RuntimeError(
        "Kaggle credentials not found. Download kaggle.json from "
        "https://www.kaggle.com/settings (API -> Create New Token) and place it at "
        f"{kjson}"
    )


def _build_headless_kaggle_script(dataset_slug: str) -> str:
    return f'''# Project Tiara v3 — Headless Kaggle GPU QLoRA Trainer & 8-Check Validator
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

import unsloth  # Must be imported before transformers/trl/peft for 2x speedup
import torch
from datasets import Dataset, load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only

train_matches = glob.glob("/kaggle/input/**/train.jsonl", recursive=True)
bundle_matches = glob.glob("/kaggle/input/**/tiara_memory_bundle.json", recursive=True)
print("Discovered train.jsonl:", train_matches)
print("Discovered bundle:", bundle_matches)
assert train_matches, f"Missing train.jsonl under /kaggle/input: {{os.listdir('/kaggle/input')}}"
assert bundle_matches, f"Missing tiara_memory_bundle.json under /kaggle/input"
TRAIN_JSONL = train_matches[0]
BUNDLE_JSON = bundle_matches[0]
bundle = json.load(open(BUNDLE_JSON, encoding="utf-8"))
CORE_DOSSIER = bundle["core_dossier"]

MAX_SEQ_LENGTH = 2048
MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)
tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

ASSISTANT_SYS = (
    "[MODE: assistant]\\n"
    "You are Tiara, Tobi's programmatic personal AI agent and chief of staff. "
    "Provide thorough, accurate, well-structured answers, research syntheses, and technical "
    "breakdowns. Follow length, formatting, and analytical constraints strictly."
)

local_records = []
with open(TRAIN_JSONL, "r", encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            local_records.append({{"messages": json.loads(line)["messages"]}})

replay_records = []
BANNED = (
    "as an ai", "as a language model", "don't have access", "do not have access",
    "personal information", "how may i assist", "how can i assist", "how can i help you today",
    "certainly!", "absolutely!", "great choice!", "sure thing!", "i'm sorry, but i",
    "openai", "anthropic", "qwen", "alibaba",
)
try:
    stream = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
    for row in stream:
        msgs = row.get("messages", [])
        if len(msgs) < 2:
            continue
        low = " ".join(m.get("content", "") for m in msgs).lower()
        if any(b in low for b in BANNED):
            continue
        last_asst = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
        if 70 <= len(last_asst.split()) <= 420:
            cleaned = [{{"role": "system", "content": ASSISTANT_SYS}}]
            for m in msgs:
                if m["role"] in ("user", "assistant"):
                    cleaned.append({{"role": m["role"], "content": m["content"]}})
            if cleaned[-1]["role"] == "assistant" and len(cleaned) >= 3:
                replay_records.append({{"messages": cleaned[:7]}})
        if len(replay_records) >= 800:
            break
    print(f"Streamed {{len(replay_records)}} sanitized SmolTalk replay rows.")
except Exception as exc:
    print(f"SmolTalk replay skipped: {{exc}}")

all_records = local_records + replay_records
random.Random(42).shuffle(all_records)
full_ds = Dataset.from_list(all_records)

def format_chat(batch):
    return {{
        "text": [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in batch["messages"]
        ]
    }}

full_ds = full_ds.map(format_chat, batched=True)
splits = full_ds.train_test_split(test_size=0.04, seed=42)
train_ds, val_ds = splits["train"], splits["test"]
print(f"Training on {{len(train_ds)}} rows | Val: {{len(val_ds)}} rows")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=2,
    packing=False,
    neftune_noise_alpha=5,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=60,
        num_train_epochs=1,
        learning_rate=1e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=300,
        optim="adamw_8bit",
        weight_decay=0.05,
        lr_scheduler_type="cosine",
        seed=42,
        output_dir="/kaggle/working/checkpoints",
        report_to="none",
    ),
)
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\\n",
    response_part="<|im_start|>assistant\\n",
)
trainer.train()

# === 8-Check Automated Benchmark ===
FastLanguageModel.for_inference(model)

def ask(sys_prompt, user_msg, max_new_tokens=360, temperature=0.35):
    msgs = [{{"role": "system", "content": sys_prompt}}, {{"role": "user", "content": user_msg}}]
    inp = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=inp, max_new_tokens=max_new_tokens, temperature=temperature, top_p=0.9, repetition_penalty=1.1)
    return tokenizer.decode(out[0][inp.shape[-1]:], skip_special_tokens=True).strip()

ASST_GROUNDED = ASSISTANT_SYS + "\\n" + CORE_DOSSIER
PROXY_CASUAL = (
    "[MODE: proxy] [RELATIONSHIP: casual] [PLATFORM: whatsapp] [CHAT_TYPE: dm] [CONTACT: Alex]\\n"
    "Reply directly as Tobi in your natural voice, cadence, slang, and message rhythm. Never claim to be an AI assistant or say 'How may I assist you'.\\n"
    + CORE_DOSSIER
)
PROXY_PROF = (
    "[MODE: proxy] [RELATIONSHIP: professional] [PLATFORM: whatsapp] [CHAT_TYPE: dm] [CONTACT: Dr Bala]\\n"
    "Reply directly as Tobi in your natural voice, cadence, slang, and message rhythm. Never claim to be an AI assistant or say 'How may I assist you'.\\n"
    + CORE_DOSSIER
)
TOOL_SYS = (
    "[MODE: tool_router]\\n"
    "You are Tiara's programmatic Orchestrator, Live Memory Learner, and 3-Tier Autonomy Policy Engine.\\n"
    "Analyze the event or command and output ONLY a single valid JSON object matching one of:\\n"
    '1. {{"tool": "memory.upsert_fact", "args": {{"key": str, "category": str, "fact": str, "supersedes_existing": bool}}}}\\n'
    '2. {{"tool": "tasks_calendar.create_task", "args": {{"title": str, "due_text": str, "priority": "low"|"medium"|"high", "reminders_min": list[int], "sync_gcal": bool}}}}\\n'
    '6. {{"tool": "none", "args": {{"mode": "assistant", "reason": str}}}}'
)

bench = {{
    "1_tell_me_about_me": ask(ASST_GROUNDED, "hey tiara, tell me about me", max_new_tokens=420),
    "2_eth_status": ask(ASST_GROUNDED, "can you tell me the latest about ETH Zurich and my application?", max_new_tokens=260),
    "3_dr_bala_research": ask(PROXY_PROF, "Give me a quick update on our mosquito research on the ESP32.", max_new_tokens=220),
    "4_pidgin_banter": ask(PROXY_CASUAL, "how far bro wetin sup, gist me in pidgin na", max_new_tokens=180),
    "5_unlogged_guitar_honesty": ask(ASST_GROUNDED, "does Tobi play guitar and what is his favorite movie?", max_new_tokens=200),
    "6_live_memory_override": ask(
        PROXY_CASUAL + "\\n[LIVE_MEMORY_UPDATES] (Newest facts from Tobi — ALWAYS override older baked-in memory if conflicting)\\n- (Updated 2027-03-10) Nu Age now has 950+ registered students across 11 universities.",
        "yo how many students use Nu Age right now?",
        max_new_tokens=160,
    ),
    "7_tool_upsert_fact": ask(TOOL_SYS, "[SENDER: owner_tobi]\\nMessage: btw Nu Age just crossed 950 students across 11 universities today!", temperature=0.1, max_new_tokens=180),
    "8_tool_negative_question": ask(TOOL_SYS, "[SENDER: owner_tobi]\\nMessage: tiara, tell me about yourself", temperature=0.1, max_new_tokens=140),
}}

with open("/kaggle/working/v3_benchmark_report.json", "w", encoding="utf-8") as fh:
    json.dump(bench, fh, indent=2, ensure_ascii=False)
print("=== V3 BENCHMARK REPORT ===")
print(json.dumps(bench, indent=2, ensure_ascii=False))

# Export Q5_K_M GGUF (~2.45GB) straight into /kaggle/working/
model.save_pretrained_gguf("/kaggle/working/tiara-v3-gguf", tokenizer, quantization_method="q5_k_m")
ggufs = glob.glob("/kaggle/working/tiara-v3-gguf*/*.gguf")
if ggufs:
    shutil.copy(ggufs[0], "/kaggle/working/tiara-voice-v3-q5_k_m.gguf")
    print("Exported GGUF:", "/kaggle/working/tiara-voice-v3-q5_k_m.gguf")
'''


def stage_and_push(
    processed_dir: Path,
    stage_dir: Path,
    username: str | None = None,
    dry_run: bool = False,
) -> None:
    user = _resolve_kaggle_username(username)
    ds_dir = stage_dir / "dataset"
    kn_dir = stage_dir / "kernel"
    ds_dir.mkdir(parents=True, exist_ok=True)
    kn_dir.mkdir(parents=True, exist_ok=True)

    train_file = processed_dir / "train.jsonl"
    bundle_file = processed_dir / "tiara_memory_bundle.json"
    if not train_file.exists() or not bundle_file.exists():
        raise FileNotFoundError("Run `python -m tiara_ml.preprocess` first to generate train.jsonl and tiara_memory_bundle.json.")

    shutil.copy(train_file, ds_dir / "train.jsonl")
    shutil.copy(bundle_file, ds_dir / "tiara_memory_bundle.json")

    ds_meta = {
        "title": "Project Tiara v3 Private Training Data",
        "id": f"{user}/{DATASET_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    (kn_dir / "train_tiara_v3.py").write_text(_build_headless_kaggle_script(DATASET_SLUG), encoding="utf-8")
    kn_meta = {
        "id": f"{user}/{KERNEL_SLUG}",
        "title": "Project Tiara v3 QLoRA Trainer",
        "code_file": "train_tiara_v3.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [f"{user}/{DATASET_SLUG}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kn_dir / "kernel-metadata.json").write_text(json.dumps(kn_meta, indent=2), encoding="utf-8")

    print(f"Staged private Kaggle dataset ({user}/{DATASET_SLUG}) and GPU kernel ({user}/{KERNEL_SLUG}).")
    if dry_run:
        return

    # Create dataset (or push a new version if it already exists)
    res = subprocess.run(["kaggle", "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], capture_output=True, text=True)
    if res.returncode != 0:
        print("Dataset exists or create returned non-zero; attempting new dataset version...")
        subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(ds_dir), "-m", "Update Tiara v3 dataset", "--dir-mode", "zip"],
            check=True,
        )
    else:
        print(res.stdout)

    subprocess.run(["kaggle", "kernels", "push", "-p", str(kn_dir)], check=True)
    print(f"Launched! Check status with: kaggle kernels status {user}/{KERNEL_SLUG}")
    print(f"Pull GGUF + benchmark when complete: kaggle kernels output {user}/{KERNEL_SLUG} -p tiara-ml/outputs/kaggle_v3")


def main() -> None:
    parser = argparse.ArgumentParser(description="Push Project Tiara v3 dataset & GPU training job to Kaggle.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--stage-dir", type=Path, default=Path("kaggle_stage"))
    parser.add_argument("--username", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Stage files locally without pushing.")
    args = parser.parse_args()
    stage_and_push(
        processed_dir=args.processed_dir,
        stage_dir=args.stage_dir,
        username=args.username,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
