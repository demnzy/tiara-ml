# Project Tiara — ML Post-Training, Quantization & Evaluation Pipeline (`tiara-ml`)

Post-training alignment (QLoRA SFT + DPO), catastrophic-forgetting mitigation, 4/5-bit GGUF quantization, and 5-axis automated evaluation for **Project Tiara** (paired with [`tiara-backend`](https://github.com/demnzy/tiara-backend)), engineered for **100% self-hosted inference on an 8 GB RAM CPU-only server**.

---

## Research Motivation & Architecture Decisions

Fine-tuning compact open-weight language models (3B–8B) on personal conversational corpora under strict edge/VPS memory limits (`<= 8 GB RAM`, zero GPU) exposes two coupled failure modes:
1. **Length Collapse & Catastrophic Forgetting:** Training a single QLoRA adapter exclusively on short conversational turns eliminates generic chatbot clichés (`5.0% -> 0.0%`) and 3.1x over-verbosity (`35.8 -> 5.6` avg words), but degrades multi-turn instruction following and strict JSON tool-calling schemas.
2. **Epistemic Hallucination Under Missing Context:** Small quantized models frequently fabricate plausible biographical details or unlogged events rather than abstaining when queried with false-premise traps.

### Iterative Mitigations Evaluated (`v2` → `v6`)
- **Quality-Stratified Corpus Curation (`tiara_ml/preprocess.py`, `dual_lora_data.py`):** Filtered `158,490` raw multi-platform chat messages down to `34,775` deduplicated candidates, producing `8,130` register-stratified SFT examples, `432` held-out validation examples, `800` hard-negative DPO preference pairs, and `1,252` structured tool-calling trajectories.
- **Dual-LoRA Role Decoupling & Instruction Replay (`tiara_ml/kaggle_dual_lora.py`, `build_v5_agent_stage.py`):** Separated short-form register modeling from long-form reasoning/tool routing and mixed an **80/20 `SmolTalk` instruction-replay split** (`NEFTune alpha=5`, cosine schedule) followed by **DPO** (`beta=0.1`) to preserve general reasoning and JSON schema fidelity.
- **DARE-TIES Sparsification & GGUF Quantization (`build_v6_frontier_stage.py`):** Evaluated DARE-TIES LoRA delta sparsification prior to `Q4_K_M` / `Q5_K_M` GGUF export for CPU-only serving via Ollama.

---

## Experimental Results & Ablations

Full sanitized summary metrics are archived in [`benchmarks/ablation_summary.json`](benchmarks/ablation_summary.json) and generated via [`tiara_frontier_bench.py`](tiara_frontier_bench.py).

### 1. Single-Adapter Length & Register Ablation ($N = 60$ held-out turns)

| Model Variant | Mean Words | Median Words | Length Ratio vs. Human | Chatbot Cliché Rate |
|---|---:|---:|---:|---:|
| Human Ground Truth | 11.4 | 8.0 | 1.00× | 0.0% |
| Prompted Base Model | 35.8 | 29.0 | 3.13× | 5.0% |
| Single QLoRA SFT + DPO | 5.6 | 5.0 | 0.49× | 0.0% |

*Finding:* Single-adapter QLoRA removed chatbot boilerplate completely (`0.0%`), but over-compressed output length (`0.49×`), motivating Dual-LoRA routing and 80/20 instruction replay for `[MODE: assistant]` and `[MODE: tool_router]`.

### 2. 5-Axis Frontier Benchmark on 8 GB CPU-Only Runtime (`Q4_K_M` GGUF)

Evaluated across five axes: **Multi-Hop Recall**, **Epistemic Honesty** (abstaining on false-premise / missing-context traps), **Context Reading & Voice**, **Tool-Routing Precision** (with live DB side-effect verification), and **General Reasoning**:

| Quantized Checkpoint (`Q4_K_M`) | Recall | Epistemic Honesty | Context & Voice | Tool Precision | General Reasoning | Overall | Median CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-8B` (Prompted + RAG) | 100.0% | 33.3% | 100.0% | 100.0% | 100.0% | **86.7%** | 21.0 s |
| `Tiara v5` (Replay SFT + DPO) | 100.0% | **66.7%** | 66.7% | 100.0% | 100.0% | **86.7%** | **16.6 s** |
| `Tiara v5` (+ Context Grounding) | 100.0% | **66.7%** | **100.0%** | 66.7% | 100.0% | **86.7%** | 18.9 s |
| `Tiara v6` (DARE-TIES Sparsified) | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 80.0% | 30.1 s |

*Key Takeaways:*
- **Epistemic Honesty vs. Sparsification Trade-Off:** Replay SFT + hard-negative DPO (`v5`) **doubled missing-context trap refusal (`33.3% -> 66.7%`)** and cut median CPU latency by **21%** (`21.0 s -> 16.6 s`), whereas post-hoc DARE-TIES delta pruning (`v6`) recovered 100% tool and voice scores at the cost of erasing subtle DPO abstention boundaries.
- **Zero Destructive Side Effects:** All evaluated checkpoints recorded `0` unintended Vault note or Task database writes on non-action queries.

---

## Repository Structure

```text
tiara-ml/
├── benchmarks/
│   └── ablation_summary.json      # Sanitized ablation & 5-axis CPU benchmark results
├── tiara_ml/
│   ├── parsers/                   # Multi-platform chat & export parsers
│   ├── preprocess.py              # Quality-stratified deduplication & split builder
│   ├── dual_lora_data.py          # Dual-LoRA SFT + hard-negative DPO dataset generator
│   ├── dossier_rag.py             # Compact static dossier & retrieval builder
│   ├── live_memory.py             # Online memory delta & anti-poisoning utilities
│   ├── validate_model.py          # Offline dataset & schema validator
│   └── eval_voice.py              # Register, length-ratio & cliché evaluator
├── build_v5_agent_stage.py        # Replay SFT + DPO staging script
├── build_v6_frontier_stage.py     # Self-study + DPO + DARE-TIES staging script
├── tiara_frontier_bench.py        # 5-axis live endpoint evaluation harness
├── train_lora.ipynb               # Reproducible Colab/Kaggle QLoRA -> GGUF notebook
└── tests/                         # Unit tests for parsers, splits, and validation
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q

# Build stratified splits from local exports (git-ignored under data/)
python -m tiara_ml.preprocess \
  --my-names "Your Name" \
  --whatsapp data/raw/imported \
  --tiers contacts_tiers.json \
  --facts profile_facts.json \
  --out data/processed

# Run the 5-axis evaluation benchmark against a running Tiara / Ollama endpoint
python tiara_frontier_bench.py --base-url http://localhost:8000 --quick
```
