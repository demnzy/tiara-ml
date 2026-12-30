"""Headless Kaggle GPU Launcher for Project Tiara v4 — Dual-LoRA (SFT+DPO) + Blind Eval.

Trains two cleanly separated specialists from `Qwen2.5-3B-Instruct`:
1. `tobi-voice-v4-q5_k_m.gguf`:
   - 2-epoch SFT on 100% pure Tobi chats across 22 WhatsApp contacts (ZERO SmolTalk!)
   - Followed by Contrastive DPO (chosen=real Tobi, rejected=base Qwen2.5-3B)
   - Evaluated quantitatively against prompted Base Qwen on 60 unseen real holdout chats.
2. `tiara-agent-v4-q5_k_m.gguf`:
   - 2-epoch SFT on `[CORE_DOSSIER]`, `[LIVE_MEMORY_UPDATES]` overrides, 6 Diadem
     JSON tools, Tobi's real SOP prose, and 800 sanitized SmolTalk rows.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from .kaggle_push import _resolve_kaggle_username

DATASET_SLUG = "tiara-v4-dual-lora-data"
KERNEL_SLUG = "project-tiara-v4-dual-lora-trainer"


def _build_dual_lora_kaggle_script() -> str:
    return '''# Project Tiara v4 — Dual-LoRA (tobi-voice SFT+DPO + tiara-agent SFT) & Blind Turing Eval
import gc
import glob
import inspect
import json
import os
import random
import re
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
from trl import DPOConfig, DPOTrainer, SFTTrainer
from unsloth import FastLanguageModel, PatchDPOTrainer, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only

PatchDPOTrainer()

def _find_input(name):
    matches = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert matches, f"Missing {name} under /kaggle/input: {os.listdir('/kaggle/input')}"
    return matches[0]

VOICE_TRAIN_PATH = _find_input("voice_train.jsonl")
VOICE_EVAL_PATH = _find_input("voice_eval.jsonl")
DPO_SEEDS_PATH = _find_input("voice_dpo_seeds.jsonl")
AGENT_TRAIN_PATH = _find_input("agent_train.jsonl")
BUNDLE_PATH = _find_input("tiara_memory_bundle.json")

bundle = json.load(open(BUNDLE_PATH, encoding="utf-8"))
CORE_DOSSIER = bundle["core_dossier"]
MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]

voice_train_raw = load_jsonl(VOICE_TRAIN_PATH)
voice_eval_raw = load_jsonl(VOICE_EVAL_PATH)
dpo_seeds_raw = load_jsonl(DPO_SEEDS_PATH)[:500]  # 500 high-contrast real Tobi turns
agent_train_raw = load_jsonl(AGENT_TRAIN_PATH)
print(f"Loaded -> voice_train: {len(voice_train_raw)}, voice_eval: {len(voice_eval_raw)}, dpo_seeds: {len(dpo_seeds_raw)}, agent_train: {len(agent_train_raw)}")

# Select 60 balanced unseen holdout samples for Quantitative Blind Turing Eval
eval_by_tier = {}
for row in voice_eval_raw:
    t = row.get("metadata", {}).get("tier", "casual")
    eval_by_tier.setdefault(t, []).append(row)
eval_sample = []
for tier_name in ("professional", "family", "casual", "inner_circle"):
    pool = eval_by_tier.get(tier_name, [])
    random.Random(42).shuffle(pool)
    eval_sample.extend(pool[:20])
eval_sample = eval_sample[:60]

def generate_batched(mdl, tok, prompt_msg_lists, max_new_tokens=96, batch_size=12, temperature=0.6):
    FastLanguageModel.for_inference(mdl)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outputs_all = []
    for i in range(0, len(prompt_msg_lists), batch_size):
        batch_msgs = prompt_msg_lists[i : i + batch_size]
        texts = [
            tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in batch_msgs
        ]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=896).to("cuda")
        with torch.no_grad():
            gen = mdl.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.9,
                do_sample=True,
                repetition_penalty=1.1,
                pad_token_id=tok.pad_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        for row_ids in gen:
            outputs_all.append(tok.decode(row_ids[prompt_len:], skip_special_tokens=True).strip())
    tok.padding_side = "right"
    return outputs_all

# ==============================================================================
# STAGE 1: Load Base Qwen2.5-3B -> Capture Base-Qwen `rejected` DPO pairs + Eval Baseline
# ==============================================================================
print("=== STAGE 1: Generating Base-Qwen contrastive `rejected` pairs & eval baseline ===")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=1024,
    dtype=None,
    load_in_4bit=True,
)
tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

dpo_prompts = [row["prompt_messages"] for row in dpo_seeds_raw]
base_dpo_rejected = generate_batched(model, tokenizer, dpo_prompts, max_new_tokens=96, batch_size=12, temperature=0.7)

dpo_pairs = []
for seed, rej in zip(dpo_seeds_raw, base_dpo_rejected):
    chosen = seed["chosen"].strip()
    if not rej or rej.lower() == chosen.lower():
        continue
    prompt_str = tokenizer.apply_chat_template(seed["prompt_messages"], tokenize=False, add_generation_prompt=True)
    dpo_pairs.append({"prompt": prompt_str, "chosen": chosen, "rejected": rej})
print(f"Built {len(dpo_pairs)} contrastive DPO preference pairs (chosen=real Tobi, rejected=base Qwen).")

eval_prompts = [row["messages"][:-1] for row in eval_sample]
base_eval_replies = generate_batched(model, tokenizer, eval_prompts, max_new_tokens=110, batch_size=12, temperature=0.5)

# ==============================================================================
# STAGE 2: Train `tobi-voice` SFT (2 epochs, 100% pure Tobi WhatsApp, ZERO SmolTalk!)
# ==============================================================================
print("=== STAGE 2: Training `tobi-voice` SFT (100% pure Tobi, 2 epochs) ===")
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

voice_ds = Dataset.from_list([{"messages": r["messages"]} for r in voice_train_raw])
voice_ds = voice_ds.map(
    lambda b: {"text": [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in b["messages"]]},
    batched=True,
)

sft_trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=voice_ds,
    dataset_text_field="text",
    max_seq_length=1024,
    dataset_num_proc=2,
    packing=False,
    neftune_noise_alpha=5,
    args=TrainingArguments(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        warmup_steps=60,
        num_train_epochs=2,
        learning_rate=1.5e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=100,
        optim="adamw_8bit",
        weight_decay=0.03,
        lr_scheduler_type="cosine",
        seed=42,
        output_dir="/kaggle/working/tmp_voice_sft",
        report_to="none",
    ),
)
sft_trainer = train_on_responses_only(
    sft_trainer,
    instruction_part="<|im_start|>user\\n",
    response_part="<|im_start|>assistant\\n",
)
sft_trainer.train()

# ==============================================================================
# STAGE 3: Contrastive DPO Alignment (`chosen=real Tobi` vs `rejected=base Qwen`)
# ==============================================================================
print("=== STAGE 3: Running Contrastive DPO on `tobi-voice` ===")
dpo_ds = Dataset.from_list(dpo_pairs)
dpo_kwargs = {
    "model": model,
    "ref_model": None,
    "train_dataset": dpo_ds,
    "args": DPOConfig(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=15,
        num_train_epochs=1,
        learning_rate=5e-6,
        beta=0.1,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=10,
        optim="adamw_8bit",
        output_dir="/kaggle/working/tmp_voice_dpo",
        report_to="none",
        max_length=1024,
        max_prompt_length=768,
    ),
}
dpo_sig = inspect.signature(DPOTrainer.__init__).parameters
if "processing_class" in dpo_sig:
    dpo_kwargs["processing_class"] = tokenizer
else:
    dpo_kwargs["tokenizer"] = tokenizer

dpo_trainer = DPOTrainer(**dpo_kwargs)
dpo_trainer.train()

# ==============================================================================
# STAGE 4: Blind Quantitative "Tobi Turing Eval" (Base Qwen vs `tobi-voice` SFT+DPO)
# ==============================================================================
print("=== STAGE 4: Running Blind Quantitative Eval on 60 Unseen Real Chats ===")
voice_eval_replies = generate_batched(model, tokenizer, eval_prompts, max_new_tokens=110, batch_size=12, temperature=0.5)

AI_ISM_RE = re.compile(
    r"(?i)\\b(as an ai|language model|certainly|absolutely|how may i assist|how can i help|"
    r"i'd be happy to|feel free to|great question|let me know if you need)\\b"
)
SLANG_RE = re.compile(
    r"(?i)\\b(na|dey|abeg|omo|sha|sir|bro|rn|lol|nah|yeah|bet|gbam|wetin|wahala|sabi|sharp)\\b"
)

def summarize_style(replies, real_replies):
    n = max(len(replies), 1)
    wcs = [len(r.split()) for r in replies]
    real_wcs = [len(r.split()) for r in real_replies]
    avg_w = sum(wcs) / n
    real_avg = sum(real_wcs) / max(len(real_wcs), 1)
    return {
        "avg_words": round(avg_w, 1),
        "median_words": sorted(wcs)[len(wcs) // 2],
        "length_ratio_vs_tobi": round(avg_w / max(real_avg, 0.1), 2),
        "multiline_rate": round(sum(1 for r in replies if "\\n" in r) / n, 2),
        "ai_ism_rate": round(sum(1 for r in replies if AI_ISM_RE.search(r)) / n, 3),
        "slang_register_rate": round(sum(1 for r in replies if SLANG_RE.search(r)) / n, 2),
    }

real_eval_replies = [row["messages"][-1]["content"].strip() for row in eval_sample]
blind_samples = [
    {
        "tier": eval_sample[i].get("metadata", {}).get("tier", "casual"),
        "prompt": eval_sample[i]["messages"][-2]["content"],
        "real_tobi": real_eval_replies[i],
        "base_qwen": base_eval_replies[i],
        "tobi_voice_sft_dpo": voice_eval_replies[i],
    }
    for i in range(min(20, len(eval_sample)))
]

voice_report = {
    "samples_evaluated": len(eval_sample),
    "real_tobi_ground_truth": summarize_style(real_eval_replies, real_eval_replies),
    "base_qwen_prompted": summarize_style(base_eval_replies, real_eval_replies),
    "tobi_voice_sft_dpo": summarize_style(voice_eval_replies, real_eval_replies),
    "side_by_side_samples": blind_samples,
}
print("=== VOICE QUANTITATIVE SCORECARD ===")
print(json.dumps({k: v for k, v in voice_report.items() if k != "side_by_side_samples"}, indent=2))

# Export `tobi-voice-v4-q5_k_m.gguf` and free disk/VRAM
model.save_pretrained_gguf("/kaggle/working/tmp_voice_gguf", tokenizer, quantization_method="q5_k_m")
v_ggufs = glob.glob("/kaggle/working/tmp_voice_gguf*/*.gguf")
if v_ggufs:
    shutil.copy(v_ggufs[0], "/kaggle/working/tobi-voice-v4-q5_k_m.gguf")
    print("Exported:", "/kaggle/working/tobi-voice-v4-q5_k_m.gguf")

for tmp_d in glob.glob("/kaggle/working/tmp_voice*"):
    shutil.rmtree(tmp_d, ignore_errors=True)
del sft_trainer, dpo_trainer, model
gc.collect()
torch.cuda.empty_cache()

# ==============================================================================
# STAGE 5: Train Dedicated `tiara-agent` Specialist (Tools + Dossier + SOP Prose)
# ==============================================================================
print("=== STAGE 5: Training Dedicated `tiara-agent` Specialist ===")
agent_model, agent_tok = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
agent_model = FastLanguageModel.get_peft_model(
    agent_model,
    r=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)
agent_tok = get_chat_template(agent_tok, chat_template="qwen-2.5")

ASSISTANT_SYS = (
    "[MODE: assistant]\\n"
    "You are Tiara, Tobi's programmatic personal AI agent and chief of staff. "
    "Provide thorough, accurate, well-structured answers, research syntheses, and technical "
    "breakdowns. Follow length, formatting, and analytical constraints strictly."
)
BANNED = (
    "as an ai", "as a language model", "don't have access", "do not have access",
    "personal information", "how may i assist", "how can i assist", "how can i help you today",
    "certainly!", "absolutely!", "great choice!", "sure thing!", "i'm sorry, but i",
    "openai", "anthropic", "qwen", "alibaba",
)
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
        if 75 <= len(last_a.split()) <= 420:
            cleaned = [{"role": "system", "content": ASSISTANT_SYS}]
            for m in msgs:
                if m["role"] in ("user", "assistant"):
                    cleaned.append({"role": m["role"], "content": m["content"]})
            if cleaned[-1]["role"] == "assistant" and len(cleaned) >= 3:
                sanitized_replay.append({"messages": cleaned[:7]})
        if len(sanitized_replay) >= 800:
            break
    print(f"Streamed {len(sanitized_replay)} sanitized SmolTalk rows for `tiara-agent`.")
except Exception as exc:
    print(f"SmolTalk skipped: {exc}")

agent_records = [{"messages": r["messages"]} for r in agent_train_raw] + sanitized_replay
random.Random(42).shuffle(agent_records)
agent_ds = Dataset.from_list(agent_records).map(
    lambda b: {"text": [agent_tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in b["messages"]]},
    batched=True,
)

agent_trainer = SFTTrainer(
    model=agent_model,
    tokenizer=agent_tok,
    train_dataset=agent_ds,
    dataset_text_field="text",
    max_seq_length=2048,
    dataset_num_proc=2,
    packing=False,
    neftune_noise_alpha=5,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=40,
        num_train_epochs=2,
        learning_rate=1e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=50,
        optim="adamw_8bit",
        weight_decay=0.05,
        lr_scheduler_type="cosine",
        seed=42,
        output_dir="/kaggle/working/tmp_agent_sft",
        report_to="none",
    ),
)
agent_trainer = train_on_responses_only(
    agent_trainer,
    instruction_part="<|im_start|>user\\n",
    response_part="<|im_start|>assistant\\n",
)
agent_trainer.train()

# Quick 5-check benchmark on `tiara-agent`
FastLanguageModel.for_inference(agent_model)
def ask_agent(sys_p, user_m, max_new_tokens=360, temp=0.3):
    inp = agent_tok.apply_chat_template(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": user_m}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to("cuda")
    out = agent_model.generate(input_ids=inp, max_new_tokens=max_new_tokens, temperature=temp, top_p=0.9, repetition_penalty=1.1)
    return agent_tok.decode(out[0][inp.shape[-1]:], skip_special_tokens=True).strip()

TOOL_SYS = (
    "[MODE: tool_router]\\n"
    "You are Tiara's programmatic Orchestrator, Live Memory Learner, and 3-Tier Autonomy Policy Engine.\\n"
    "Analyze the event or command and output ONLY a single valid JSON object matching one of:\\n"
    '1. {"tool": "memory.upsert_fact", "args": {"key": str, "category": str, "fact": str, "supersedes_existing": bool}}\\n'
    '2. {"tool": "tasks_calendar.create_task", "args": {"title": str, "due_text": str, "priority": "low"|"medium"|"high", "reminders_min": list[int], "sync_gcal": bool}}\\n'
    '6. {"tool": "none", "args": {"mode": "assistant", "reason": str}}'
)

agent_report = {
    "tell_me_about_me": ask_agent(ASSISTANT_SYS + "\\n" + CORE_DOSSIER, "hey tiara, tell me about me", 420),
    "eth_status": ask_agent(ASSISTANT_SYS + "\\n" + CORE_DOSSIER, "what is the latest on my ETH Zurich SSRF application?", 240),
    "tool_upsert_fact": ask_agent(TOOL_SYS, "[SENDER: owner_tobi]\\nMessage: btw Nu Age crossed 1,000 users across 12 unis today!", 180, 0.1),
    "tool_create_task": ask_agent(TOOL_SYS, "Remind me to submit MCE 300L lab report Friday at 4pm and sync to calendar", 180, 0.1),
    "tool_negative_question": ask_agent(TOOL_SYS, "[SENDER: owner_tobi]\\nMessage: tiara, tell me about yourself", 140, 0.1),
}

full_report = {"voice_sft_dpo_eval": voice_report, "agent_specialist_eval": agent_report}
with open("/kaggle/working/dual_lora_eval_report.json", "w", encoding="utf-8") as fh:
    json.dump(full_report, fh, indent=2, ensure_ascii=False)
print("=== SAVED dual_lora_eval_report.json ===")

agent_model.save_pretrained_gguf("/kaggle/working/tmp_agent_gguf", agent_tok, quantization_method="q5_k_m")
a_ggufs = glob.glob("/kaggle/working/tmp_agent_gguf*/*.gguf")
if a_ggufs:
    shutil.copy(a_ggufs[0], "/kaggle/working/tiara-agent-v4-q5_k_m.gguf")
    print("Exported:", "/kaggle/working/tiara-agent-v4-q5_k_m.gguf")

for tmp_d in glob.glob("/kaggle/working/tmp_agent*"):
    shutil.rmtree(tmp_d, ignore_errors=True)
print("ALL DONE! Dual-LoRA v4 exports complete.")
'''


def stage_and_push_v4(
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

    required = [
        "voice_train.jsonl",
        "voice_eval.jsonl",
        "voice_dpo_seeds.jsonl",
        "agent_train.jsonl",
        "tiara_memory_bundle.json",
    ]
    for fname in required:
        src = processed_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}. Run `python -m tiara_ml.dual_lora_data` first.")
        shutil.copy(src, ds_dir / fname)

    ds_meta = {
        "title": "Project Tiara v4 Dual-LoRA Private Data",
        "id": f"{user}/{DATASET_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    (kn_dir / "train_tiara_v4_dual_lora.py").write_text(_build_dual_lora_kaggle_script(), encoding="utf-8")
    kn_meta = {
        "id": f"{user}/{KERNEL_SLUG}",
        "title": "Project Tiara v4 Dual LoRA Trainer",
        "code_file": "train_tiara_v4_dual_lora.py",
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
    print(f"Staged v4 Dual-LoRA dataset ({user}/{DATASET_SLUG}) and GPU kernel ({user}/{KERNEL_SLUG}).")

    if dry_run:
        return

    res = subprocess.run(["kaggle", "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], capture_output=True, text=True)
    if res.returncode != 0:
        print("Dataset exists or create returned non-zero; pushing new version...")
        subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(ds_dir), "-m", "Update Tiara v4 Dual-LoRA dataset", "--dir-mode", "zip"],
            check=True,
        )
    else:
        print(res.stdout)

    # Wait briefly for Kaggle dataset indexing before launching kernel
    import time
    time.sleep(12)
    subprocess.run(["kaggle", "kernels", "push", "-p", str(kn_dir)], check=True)
    print(f"Launched v4 Dual-LoRA! Status: kaggle kernels status {user}/{KERNEL_SLUG}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Push Project Tiara v4 Dual-LoRA SFT+DPO job to Kaggle.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed_v4"))
    parser.add_argument("--stage-dir", type=Path, default=Path("kaggle_stage_v4"))
    parser.add_argument("--username", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stage_and_push_v4(
        processed_dir=args.processed_dir,
        stage_dir=args.stage_dir,
        username=args.username,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
