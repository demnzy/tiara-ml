"""Unit tests for burst merging, session splitting, PII scrubbing, and JSONL export."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from tiara_ml.parsers.base import MessageEvent
from tiara_ml.preprocess import (
    build_training_examples,
    cap_per_chat,
    list_senders,
    merge_bursts,
    run_pipeline,
    scrub_pii,
    split_sessions,
)


class TestPreprocess(unittest.TestCase):
    def test_scrub_pii(self) -> None:
        text = (
            "email me at john.doe@example.com or call +1 555-234-5678. "
            "Your OTP code is 482910. Link: https://app.test/reset?token=abc123"
        )
        cleaned = scrub_pii(text)
        self.assertIn("[REDACTED_EMAIL]", cleaned)
        self.assertIn("[REDACTED_PHONE]", cleaned)
        self.assertIn("[REDACTED_CODE]", cleaned)
        self.assertIn("[REDACTED_URL]", cleaned)
        self.assertNotIn("482910", cleaned)
        self.assertNotIn("john.doe@example.com", cleaned)

    def test_merge_bursts_and_split_sessions(self) -> None:
        t0 = datetime(2025, 5, 12, 20, 0, 0)
        events = [
            MessageEvent(t0, "wa:alex", "Alex", "Alex", False, "yo", "whatsapp"),
            MessageEvent(t0 + timedelta(seconds=20), "wa:alex", "Alex", "Alex", False, "u up?", "whatsapp"),
            MessageEvent(t0 + timedelta(seconds=40), "wa:alex", "Alex", "Me", True, "yeah", "whatsapp"),
            MessageEvent(t0 + timedelta(seconds=55), "wa:alex", "Alex", "Me", True, "whats good", "whatsapp"),
            # Next day -> new session
            MessageEvent(t0 + timedelta(hours=10), "wa:alex", "Alex", "Alex", False, "morning", "whatsapp"),
            MessageEvent(t0 + timedelta(hours=10, minutes=1), "wa:alex", "Alex", "Me", True, "gm bro", "whatsapp"),
        ]
        turns = merge_bursts(events, burst_window_seconds=90)
        self.assertEqual(len(turns), 4)
        self.assertEqual(turns[0].text, "yo\nu up?")
        self.assertEqual(turns[1].text, "yeah\nwhats good")

        sessions = split_sessions(turns, session_gap_hours=6.0)
        self.assertEqual(len(sessions), 2)

        examples = build_training_examples(sessions, tier_map={"alex": "inner_circle"})
        self.assertEqual(len(examples), 2)
        self.assertIn("[RELATIONSHIP: inner_circle]", examples[0]["messages"][0]["content"])
        self.assertEqual(examples[0]["messages"][-1]["role"], "assistant")
        self.assertEqual(examples[0]["messages"][-1]["content"], "yeah\nwhats good")

    def test_end_to_end_pipeline(self) -> None:
        wa_sample = (
            "12/05/2025, 21:14 - Alex: yo are we still on?\n"
            "12/05/2025, 21:15 - Me: yeah 100%\n"
            "12/05/2025, 21:15 - Me: see u at 8\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wa_dir = root / "wa"
            wa_dir.mkdir()
            (wa_dir / "WhatsApp Chat with Alex.txt").write_text(wa_sample, encoding="utf-8")

            tiers = root / "tiers.json"
            tiers.write_text(json.dumps({"Alex": "inner_circle"}), encoding="utf-8")

            out_dir = root / "out"
            stats = run_pipeline(
                my_names=["Me"],
                output_dir=out_dir,
                whatsapp_path=wa_dir,
                tiers_path=tiers,
                eval_ratio=0.0,
                include_multimode=False,
            )
            self.assertEqual(stats["raw_messages"], 3)
            self.assertEqual(stats["merged_turns"], 2)
            self.assertEqual(stats["train_examples"], 1)

            train_lines = (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(train_lines), 1)
            rec = json.loads(train_lines[0])
            self.assertEqual(rec["messages"][-1]["content"], "yeah 100%\nsee u at 8")
            self.assertEqual(rec["metadata"]["chat_type"], "dm")

    def test_group_chat_speaker_prefixes_and_list_senders(self) -> None:
        group_sample = (
            "12/05/2025, 21:14 - Alex: who is bringing snacks?\n"
            "12/05/2025, 21:14 - Ben: I got drinks covered\n"
            "12/05/2025, 21:15 - Me: bet I'll grab pizza on my way\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "WhatsApp Chat with Friday Squad.txt"
            p.write_text(group_sample, encoding="utf-8")

            senders = list_senders(whatsapp_path=p)
            self.assertEqual(set(senders.keys()), {"Alex", "Ben", "Me"})

            out_dir = root / "out"
            run_pipeline(
                my_names=["Me"],
                output_dir=out_dir,
                whatsapp_path=p,
                eval_ratio=0.0,
                include_multimode=False,
            )
            rec = json.loads((out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(rec["metadata"]["chat_type"], "group")
            self.assertIn("[CHAT_TYPE: group]", rec["messages"][0]["content"])
            self.assertEqual(
                rec["messages"][1]["content"],
                "Alex: who is bringing snacks?\nBen: I got drinks covered",
            )
            # Your own assistant reply must NOT have a speaker prefix
            self.assertEqual(rec["messages"][2]["content"], "bet I'll grab pizza on my way")

    def test_cap_per_chat_balances_dominant_chat(self) -> None:
        examples = [
            {"messages": [], "metadata": {"chat_id": "wa:dominant", "tier": "inner_circle"}}
            for _ in range(100)
        ] + [
            {"messages": [], "metadata": {"chat_id": "wa:small", "tier": "professional"}}
            for _ in range(10)
        ]
        capped = cap_per_chat(examples, max_per_chat=25)
        self.assertEqual(len(capped), 35)
        dominant_count = sum(1 for e in capped if e["metadata"]["chat_id"] == "wa:dominant")
        small_count = sum(1 for e in capped if e["metadata"]["chat_id"] == "wa:small")
        self.assertEqual(dominant_count, 25)
        self.assertEqual(small_count, 10)


if __name__ == "__main__":
    unittest.main()
