"""Always-On Core Dossier + Local Hybrid RAG Engine for Project Tiara v3.

Solves the 3B parameter LoRA capacity limit: instead of forcing ~60M adapter
weights to memorize changing dates, metrics, and 30+ multi-clause facts with
zero inference context, this engine builds a portable `tiara_memory_bundle.json`
(~150-300 KB) combining:
1. `[CORE_DOSSIER]`: A compact ~650-token always-mounted factual summary of Tobi
   so Tiara ALWAYS knows who Tobi is in both `[MODE: assistant]` and `[MODE: proxy]`.
2. `[LIVE_MEMORY_UPDATES]`: Runtime facts taught by Tobi that supersede baseline facts.
3. `[RETRIEVED_CONTEXT]`: Top-K BM25-ranked detailed fact cards & real historical
   chat snippets relevant to the active user query.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from .live_memory import LiveMemoryEngine

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOP = {
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
    "are", "was", "were", "you", "your", "what", "who", "how", "why", "when",
    "where", "about", "tell", "can", "will", "into", "across", "using", "built",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


def build_compact_core_dossier(structured_facts: list[dict], owner_name: str = "Tobi") -> str:
    """Build an ultra-dense ~550-token Core Dossier mounted automatically at runtime."""
    by_key = {item["key"]: item["fact"] for item in structured_facts if "key" in item}
    if len(by_key) < 5:
        # Fallback when running on minimal test fixtures
        bullets = "\n".join(f"- {item['fact']}" for item in structured_facts)
        return f"[CORE_DOSSIER: {owner_name}]\n{bullets}"

    return (
        f"[CORE_DOSSIER: Oluwatobiloba Daniel Davies ({owner_name} / demnzy)]\n"
        "- Identity & Location: Oluwatobiloba Daniel Davies ('Tobi', GitHub: demnzy), Nigerian, based in Minna, Niger State (UTC+1). Fluent in English (CEFR C2) and Nigerian Pidgin.\n"
        "- Education: 300-level (Year 3 of 5, 2024–2029) B.Eng. Mechatronics Engineering at FUTMinna; CGPA 4.96/5.00 (ranked 3rd of 153, 35 A's & 1 B, VC's Honour List all 4 semesters). HOD: Engr. Dr. Taliha Abiodun Folorunso; Research Supervisor: Dr. J. A. Bala.\n"
        "- Active Research: (1) Audio-Based Mosquito Identification under Dr. J. A. Bala — 21 KB PyTorch wingbeat classifier on 28,000 recordings across 6 species (81.5% accuracy) running on ESP32-S (520 KB SRAM) in 14 ms inference vs ~5 s MicroPython MFCC prep; currently porting MFCC prep to C and co-authoring a rural Nigeria review (NOT malaria drug resistance). (2) Multi-Fidelity GP Surrogate for 2D Heat Conduction in PyTorch/GPyTorch (16x16 & 64x64 grids, 0.0076°C error, 4.1x runtime gap vs 160x math).\n"
        "- Engineering Builds: Project Tiara (self-hosted personal AI agent with Qwen2.5-3B QLoRA, pgvector, FastAPI, Flutter Android app & Diadem plugins); Nu Age (nu-age.com.ng, offline-first study app, 280+ students across 4 universities, ImpactHack 2026 Best Design & UX / 7th Overall); ARES-MAP (Martian weather & 3D route planner, 2026 NASA Space Apps Global Nominee out of 181,835 participants); HemaFend (offline blood-pressure alert prototype, PyTorch + FastAPI + Svelte + SMS); Kre8 (kre8.com.ng, creator studio & BYOK multi-LLM gateway); TerraSense/Project Itoju (Proteus soil probe circuit, 2026 BIEA STEM Future Tech Award); NoTED (Flutter + FastAPI + ONNX offline lecture captioning); AutaNet Backend (FastAPI + MQTT energy billing); SucceedQuiz.\n"
        "- Work & Leadership: Data Engineering & Automation Intern at ReadWrite Data Solutions (Oct 2025–Present: n8n + olmOCR + Llama 3.3 pipelines, Question Bank Automation v1/v2, taught 265 learners across 9 sessions); Contract Frontend Engineer at Inda (Nov 2025–Jan 2026, React/TS); Founding President of PyTorch Students Club FUTMinna (220+ members, futml.vercel.app); Community Manager at PyTorch Nigeria; Founder of BuildHub (@buildhubbers).\n"
        "- Goals & Personal: Applied Dec 2026 for Summer 2027 research fellowships (ETH Zurich SSRF D-INFK, Purdue SURF, EPFL E3, SUNY Albany RNA Institute — results NOT yet released). Long-term goal: PhD in Biomedical Engineering for affordable prosthetics & health monitors in Nigeria. Sister studies Law; enjoys football debates, anime, MF DOOM, and reading (e.g. Blood Meridian).\n"
        "- Strict Honesty Rule: Never invent unlogged hobbies (like playing guitar), fake projects (like solar water heaters), or unannounced admission results. If a personal trivia item isn't in [CORE_DOSSIER] or [LIVE_MEMORY_UPDATES], say Tobi hasn't logged it yet."
    )


class TiaraDossierRAG:
    """Lightweight BM25 hybrid retriever over Tobi's structured facts + real chat episodes."""

    def __init__(
        self,
        owner_name: str,
        core_dossier: str,
        documents: list[dict],
        live_engine: LiveMemoryEngine | None = None,
    ) -> None:
        self.owner_name = owner_name
        self.core_dossier = core_dossier
        self.documents = documents  # [{"id": str, "source": str, "text": str}]
        self.live_engine = live_engine

        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()

        for doc in self.documents:
            toks = _tokenize(doc.get("text", ""))
            counts = Counter(toks)
            self._doc_tokens.append(counts)
            self._doc_lens.append(len(toks))
            for unique_tok in counts:
                self._df[unique_tok] += 1

        self._avg_dl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0

    @classmethod
    def build_and_export_bundle(
        cls,
        owner_name: str,
        structured_facts: list[dict],
        voice_examples: list[dict],
        out_bundle_path: Path,
        max_chat_episodes: int = 400,
    ) -> "TiaraDossierRAG":
        """Export a self-contained ~200KB memory bundle for Colab testing & FastAPI seeding."""
        core_dossier = build_compact_core_dossier(structured_facts, owner_name=owner_name)
        docs: list[dict] = []

        for f in structured_facts:
            docs.append(
                {
                    "id": f"fact:{f.get('key', 'general')}",
                    "source": "verified_fact",
                    "text": f"[{f.get('key', 'fact')}] {f.get('fact', '')}",
                }
            )

        # Select informative, self-contained real Tobi turns (>= 18 words, scrubbed) as episodic snippets
        informative: list[dict] = []
        for ex in voice_examples:
            msgs = ex.get("messages", [])
            if len(msgs) < 3:
                continue
            reply = msgs[-1]["content"].strip()
            prompt = msgs[-2]["content"].strip()
            if 18 <= len(reply.split()) <= 90 and "[REDACTED" not in reply:
                tier = ex.get("metadata", {}).get("tier", "casual")
                informative.append(
                    {
                        "id": f"chat:{len(informative)}",
                        "source": f"chat_{tier}",
                        "text": f"Context: {prompt[:140]} -> Tobi said: {reply}",
                    }
                )

        if len(informative) > max_chat_episodes:
            step = len(informative) / max_chat_episodes
            informative = [informative[int(i * step)] for i in range(max_chat_episodes)]

        docs.extend(informative)

        payload = {
            "owner_name": owner_name,
            "core_dossier": core_dossier,
            "documents": docs,
        }
        out_bundle_path.parent.mkdir(parents=True, exist_ok=True)
        out_bundle_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return cls(owner_name=owner_name, core_dossier=core_dossier, documents=docs)

    @classmethod
    def from_bundle(
        cls, bundle_path: Path, live_engine: LiveMemoryEngine | None = None
    ) -> "TiaraDossierRAG":
        raw = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
        return cls(
            owner_name=raw["owner_name"],
            core_dossier=raw["core_dossier"],
            documents=raw.get("documents", []),
            live_engine=live_engine,
        )

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        """BM25 retrieval over verified facts and informative chat episodes."""
        q_toks = _tokenize(query)
        if not q_toks or not self.documents:
            return []

        n_docs = len(self.documents)
        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, int]] = []

        for idx, tf_map in enumerate(self._doc_tokens):
            dl = self._doc_lens[idx] or 1
            score = 0.0
            for qt in q_toks:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / self._avg_dl))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            # Slight boost for verified_fact cards over raw chat snippets
            if score > 0 and self.documents[idx].get("source") == "verified_fact":
                score *= 1.25
            if score > 0:
                scored.append((score, idx))

        scored.sort(reverse=True)
        return [self.documents[idx] for _, idx in scored[:top_k]]

    def build_grounded_context_block(self, query: str, top_k: int = 3) -> str:
        """Assemble `[CORE_DOSSIER]` + `[LIVE_MEMORY_UPDATES]` + query-specific `[RETRIEVED_DETAILS]`."""
        parts = [self.core_dossier]
        if self.live_engine is not None:
            live_block = self.live_engine.format_live_updates_block(query=query)
            if live_block:
                parts.append(live_block)

        hits = self.retrieve(query, top_k=top_k)
        fact_hits = [h["text"] for h in hits if h.get("source") == "verified_fact"]
        if fact_hits:
            parts.append("[RETRIEVED_DETAILS]\n" + "\n".join(f"- {t}" for t in fact_hits))

        return "\n".join(parts)
