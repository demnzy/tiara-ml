"""Unit tests for v2 multi-mode generation, artifact stripping, and 5-axis dataset validator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tiara_ml.authoring_corpus import get_authentic_assistant_examples
from tiara_ml.dossier_rag import TiaraDossierRAG, build_compact_core_dossier
from tiara_ml.live_memory import LiveMemoryEngine
from tiara_ml.parsers import WhatsAppParser
from tiara_ml.preprocess import filter_and_dedup_targets, run_pipeline
from tiara_ml.validate_model import VALID_TOOLS, validate_dataset


class TestModelUpgradeV2(unittest.TestCase):
    def test_edited_and_view_once_artifacts_stripped(self) -> None:
        sample = (
            "12/19/25, 11:11 AM - Alex: check this <This message was edited>\n"
            "12/19/25, 11:12 AM - Tobi the human: looks clean <This message was edited>\n"
            "12/19/25, 11:13 AM - Alex: <View once voice message omitted>\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "WhatsApp Chat with Alex.txt"
            p.write_text(sample, encoding="utf-8")
            events = WhatsAppParser().parse_path(p, my_names=["Tobi the human"])
            self.assertEqual(len(events), 2)
            self.assertNotIn("<This message was edited>", events[0].text)
            self.assertEqual(events[1].text, "looks clean")

    def test_short_boilerplate_dedup_and_url_drop(self) -> None:
        recs = [
            {
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": f"q{i}"},
                    {"role": "assistant", "content": "Yes"},
                ],
                "metadata": {"mode": "proxy", "chat_id": "wa:a", "tier": "casual"},
            }
            for i in range(15)
        ] + [
            {
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "link?"},
                    {"role": "assistant", "content": "https://example.com/some/page"},
                ],
                "metadata": {"mode": "proxy", "chat_id": "wa:a", "tier": "casual"},
            }
        ]
        filtered = filter_and_dedup_targets(recs, max_exact_short_repeats=4)
        self.assertEqual(len(filtered), 4)

    def test_multimode_pipeline_and_dataset_validator(self) -> None:
        wa_sample = (
            "12/19/25, 11:11 AM - Alex: bro how is your project going?\n"
            "12/19/25, 11:12 AM - Tobi the human: working on the FastAPI backend and Flutter mobile UI right now <This message was edited>\n"
            "12/20/25, 9:00 AM - Alex: nice are we meeting later?\n"
            "12/20/25, 9:01 AM - Tobi the human: yeah let's link after 5pm\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wa_file = root / "WhatsApp Chat with Alex.txt"
            wa_file.write_text(wa_sample, encoding="utf-8")
            out_dir = root / "out"

            stats = run_pipeline(
                my_names=["Tobi the human"],
                output_dir=out_dir,
                whatsapp_path=wa_file,
                eval_ratio=0.5,
                max_per_chat=100,
                include_multimode=True,
            )
            self.assertGreater(stats["multimode_added"]["tool_router"], 50)
            self.assertGreater(stats["multimode_added"]["parametric_baked_bio"], 50)
            self.assertGreater(stats["multimode_added"]["live_memory_overrides"], 50)

            report = validate_dataset(out_dir / "train.jsonl", out_dir / "eval.jsonl")
            self.assertTrue(report["passed"], msg=f"Validator failed: {report['errors']}")
            self.assertEqual(report["edited_artifact_leaks"], 0)
            self.assertEqual(report["identity_prompt_leaks"], 0)
            self.assertEqual(report["tool_json_schema_errors"], 0)
            self.assertEqual(report["train_eval_leak_count"], 0)
            self.assertIn("tool_router", report["modes"])
            self.assertEqual(len(VALID_TOOLS), 6)

    def test_live_memory_learns_from_tobi_and_supersedes_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_facts = root / "profile_facts.json"
            base_facts.write_text(
                json.dumps(
                    {
                        "owner_name": "Tobi",
                        "facts": [
                            {
                                "key": "projects.nu_age",
                                "category": "projects",
                                "fact": "Nu Age has 280+ users.",
                                "updated_at": "2026-12-13",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            live_file = root / "live_facts.json"
            engine = LiveMemoryEngine(live_facts_path=live_file, baseline_facts_path=base_facts)

            # 1. Test LLM tool-router driven fact learning
            def fake_router_llm(_prompt: str) -> str:
                return json.dumps(
                    {
                        "tool": "memory.upsert_fact",
                        "args": {
                            "key": "projects.nu_age",
                            "category": "projects",
                            "fact": "Nu Age now has 620+ registered students across 7 universities.",
                            "supersedes_existing": True,
                        },
                    }
                )

            learned = engine.learn_from_owner_message(
                "btw Nu Age just hit 620 students across 7 unis!", router_llm_fn=fake_router_llm
            )
            self.assertIsNotNone(learned)
            assert learned is not None
            self.assertEqual(learned.key, "projects.nu_age")
            self.assertTrue(learned.supersedes_existing)
            # Baseline history preserved!
            self.assertEqual(len(learned.previous_versions), 1)
            self.assertIn("280+ users", learned.previous_versions[0])

            # 2. Test deterministic fallback without LLM
            learned2 = engine.learn_from_owner_message(
                "Hey Tiara, remember that I moved to 400 level today"
            )
            self.assertIsNotNone(learned2)
            assert learned2 is not None
            self.assertEqual(learned2.key, "education.level")

            # 3. Verify reload persistence & key-free `[LIVE_MEMORY_UPDATES]` block generation
            reloaded = LiveMemoryEngine(live_facts_path=live_file, baseline_facts_path=base_facts)
            block = reloaded.format_live_updates_block(query="Nu Age users")
            self.assertIn("[LIVE_MEMORY_UPDATES]", block)
            self.assertIn("620+ registered students", block)
            self.assertIn("400 level", block)
            # Internal key slug must NOT appear in rendered prompt block
            self.assertNotIn("[projects.nu_age]", block)

            # 4. Anti-self-poisoning checks: Questions & hallucinated entities ('omoji') MUST be rejected!
            def hallucinating_router(_prompt: str) -> str:
                return json.dumps(
                    {
                        "tool": "memory.upsert_fact",
                        "args": {
                            "key": "identity.omoji",
                            "category": "identity",
                            "fact": "Created by omoji (Peleko), an Indigenous scholar.",
                            "supersedes_existing": True,
                        },
                    }
                )

            self.assertIsNone(
                reloaded.learn_from_owner_message("tiara, tell me about yourself", router_llm_fn=hallucinating_router)
            )
            self.assertIsNone(
                reloaded.learn_from_owner_message("who is omoji?", router_llm_fn=hallucinating_router)
            )
            self.assertIsNone(
                reloaded.learn_from_owner_message("I had rice for lunch", router_llm_fn=hallucinating_router)
            )
            self.assertNotIn("identity.omoji", reloaded.live_by_key)

    def test_dossier_rag_bundle_and_authoring_corpus_clean(self) -> None:
        facts = [
            {"key": f"k{i}", "category": "c", "fact": txt}
            for i, txt in enumerate(
                [
                    "Oluwatobiloba Daniel Davies, 300L MCE at FUTMinna, 4.96 CGPA.",
                    "Audio-Based Mosquito Identification on ESP32-S under Dr. J. A. Bala (21 KB, 14 ms).",
                    "ETH Zurich SSRF D-INFK application submitted Dec 2026; results not yet released.",
                    "Nu Age offline-first study app with 280+ students across 4 universities.",
                    "ARES-MAP 2026 NASA Space Apps Global Nominee.",
                ]
            )
        ]
        dossier = build_compact_core_dossier(facts, owner_name="Tobi")
        self.assertIn("CORE_DOSSIER", dossier)

        # Ensure zero corporate AI refusal boilerplate in authentic assistant authoring corpus
        for _, ans, _ in get_authentic_assistant_examples(dossier):
            low = ans.lower()
            self.assertNotIn("as a language model", low)
            self.assertNotIn("how may i assist", low)
            self.assertNotIn("don't have access", low)

        with tempfile.TemporaryDirectory() as tmp:
            bundle_file = Path(tmp) / "tiara_memory_bundle.json"
            rag = TiaraDossierRAG.build_and_export_bundle(
                owner_name="Tobi",
                structured_facts=facts,
                voice_examples=[],
                out_bundle_path=bundle_file,
            )
            self.assertTrue(bundle_file.exists())
            reloaded_rag = TiaraDossierRAG.from_bundle(bundle_file)
            eth_hits = reloaded_rag.retrieve("ETH Zurich application status", top_k=2)
            self.assertTrue(any("ETH Zurich" in h["text"] for h in eth_hits))
            ctx = reloaded_rag.build_grounded_context_block("ESP32 mosquito Dr Bala")
            self.assertIn("[CORE_DOSSIER", ctx)
            self.assertIn("[RETRIEVED_DETAILS]", ctx)


if __name__ == "__main__":
    unittest.main()
