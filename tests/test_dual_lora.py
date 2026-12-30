"""Unit tests for v4 Dual-LoRA dataset builder, DPO seed selection, and Kaggle trainer syntax."""

from __future__ import annotations

import json
import py_compile
import tempfile
import unittest
from pathlib import Path

from tiara_ml.dual_lora_data import build_dual_lora_datasets
from tiara_ml.kaggle_dual_lora import stage_and_push_v4


class TestDualLoRAv4(unittest.TestCase):
    def test_dual_lora_datasets_zero_leakage_and_script_compiles(self) -> None:
        wa_sample = (
            "12/19/25, 11:11 AM - Alex: yo wetin dey happen bro?\n"
            "12/19/25, 11:12 AM - Tobi the human: omo things just dey move sha\n"
            "12/19/25, 11:12 AM - Tobi the human: coding and school full ground\n"
            "12/20/25, 9:00 AM - Alex: are we linking up later?\n"
            "12/20/25, 9:01 AM - Tobi the human: yeah after 5pm no wahala\n"
            "12/21/25, 10:00 AM - Alex: did you finish the ESP32 code?\n"
            "12/21/25, 10:02 AM - Tobi the human: almost done bro just porting the MFCC part to C\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wa_file = root / "WhatsApp Chat with Alex.txt"
            wa_file.write_text(wa_sample, encoding="utf-8")
            out_dir = root / "processed_v4"

            stats = build_dual_lora_datasets(
                my_names=["Tobi the human"],
                output_dir=out_dir,
                whatsapp_path=wa_file,
                max_per_chat=100,
                eval_ratio=0.34,
                dpo_seed_count=10,
            )
            self.assertGreaterEqual(stats["voice_train_rows"], 1)
            self.assertGreaterEqual(stats["agent_train_rows"], 100)
            self.assertTrue((out_dir / "voice_dpo_seeds.jsonl").exists())
            self.assertTrue((out_dir / "tiara_memory_bundle.json").exists())

            # Verify zero overlap between voice_train and voice_eval
            train_keys = {
                (json.loads(l)["metadata"]["timestamp"], json.loads(l)["messages"][-1]["content"])
                for l in (out_dir / "voice_train.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            }
            eval_keys = {
                (json.loads(l)["metadata"]["timestamp"], json.loads(l)["messages"][-1]["content"])
                for l in (out_dir / "voice_eval.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            }
            self.assertEqual(len(train_keys & eval_keys), 0)

            # Verify Kaggle v4 Dual-LoRA script stages and compiles with zero syntax errors
            stage_dir = root / "kaggle_stage_v4"
            stage_and_push_v4(out_dir, stage_dir, username="testuser", dry_run=True)
            script_path = stage_dir / "kernel" / "train_tiara_v4_dual_lora.py"
            self.assertTrue(script_path.exists())
            py_compile.compile(str(script_path), doraise=True)


if __name__ == "__main__":
    unittest.main()
