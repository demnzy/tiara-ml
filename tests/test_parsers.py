"""Unit tests for WhatsApp and Instagram chat parsers."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from tiara_ml.parsers import InstagramParser, WhatsAppParser
from tiara_ml.parsers.instagram import fix_meta_mojibake


class TestWhatsAppParser(unittest.TestCase):
    def test_android_and_multiline_and_filters(self) -> None:
        sample = (
            "12/05/2025, 21:10 - Messages and calls are end-to-end encrypted.\n"
            "12/05/2025, 21:14 - Alex: yo you free tonight?\n"
            "12/05/2025, 21:14 - Me: yeahhh\n"
            "pulling up in 20\n"
            "12/05/2025, 21:15 - Alex: <Media omitted>\n"
            "12/05/2025, 21:16 - Me: This message was deleted\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "WhatsApp Chat with Alex.txt"
            p.write_text(sample, encoding="utf-8")

            events = WhatsAppParser().parse_path(p, my_names=["Me"])
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0].chat_name, "Alex")
            self.assertFalse(events[0].is_me)
            self.assertEqual(events[0].text, "yo you free tonight?")
            self.assertTrue(events[1].is_me)
            self.assertEqual(events[1].text, "yeahhh\npulling up in 20")

    def test_ios_with_invisible_chars_and_12h_clock(self) -> None:
        sample = (
            "\u200e[12/5/25, 9:14:03\u202fPM] Mom: Did you eat?\n"
            "\u200e[12/5/25, 9:15:10\u202fPM] My Name: Yes mom just finished\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "WhatsApp Chat with Mom.txt"
            p.write_text(sample, encoding="utf-8")

            events = WhatsAppParser().parse_path(p, my_names=["my name"])
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0].timestamp.hour, 21)
            self.assertTrue(events[1].is_me)
            self.assertEqual(events[1].text, "Yes mom just finished")

    def test_zip_export_and_mdy_autodetect(self) -> None:
        sample = (
            "12/19/25, 11:11\u202fAM - C3: welcome\n"
            "1/11/26, 6:33\u202fPM - Tobi the human: thanks!\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            zp = Path(tmp) / "WhatsApp Chat with Squad.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("WhatsApp Chat with Squad.txt", sample)

            events = WhatsAppParser().parse_path(zp, my_names=["Tobi the human"])
            self.assertEqual(len(events), 2)
            # Must parse 1/11/26 as Jan 11 (month=1, day=11), not Nov 1
            self.assertEqual((events[0].timestamp.month, events[0].timestamp.day), (12, 19))
            self.assertEqual((events[1].timestamp.month, events[1].timestamp.day), (1, 11))
            self.assertTrue(events[1].is_me)


class TestInstagramParser(unittest.TestCase):
    def test_mojibake_repair(self) -> None:
        # "🔥" UTF-8 bytes (\xf0\x9f\x94\xa5) encoded as latin-1 string
        garbled = "fire \xf0\x9f\x94\xa5"
        self.assertEqual(fix_meta_mojibake(garbled), "fire 🔥")

    def test_instagram_export_parsing_and_sorting(self) -> None:
        payload = {
            "title": "Alex",
            "thread_path": "inbox/alex_123",
            "messages": [
                {
                    "sender_name": "Me",
                    "timestamp_ms": 1747084500000,
                    "content": "bet \xf0\x9f\x94\xa5",
                },
                {
                    "sender_name": "Alex",
                    "timestamp_ms": 1747084480000,
                    "content": "Liked a message",
                },
                {
                    "sender_name": "Alex",
                    "timestamp_ms": 1747084440000,
                    "content": "link up later?",
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            thread_dir = Path(tmp) / "inbox" / "alex_123"
            thread_dir.mkdir(parents=True)
            (thread_dir / "message_1.json").write_text(json.dumps(payload), encoding="utf-8")

            events = InstagramParser().parse_path(Path(tmp), my_names=["Me"])
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0].text, "link up later?")
            self.assertFalse(events[0].is_me)
            self.assertEqual(events[1].text, "bet 🔥")
            self.assertTrue(events[1].is_me)


if __name__ == "__main__":
    unittest.main()
