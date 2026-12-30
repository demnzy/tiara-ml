"""Instagram Meta JSON export parser with mojibake UTF-8 repair."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .base import BaseParser, MessageEvent

_SYSTEM_PATTERNS = (
    re.compile(r"^liked a message$", re.IGNORECASE),
    re.compile(r"^reacted .+ to your message", re.IGNORECASE),
    re.compile(r"^you sent an attachment\.?$", re.IGNORECASE),
    re.compile(r"^.+ sent an attachment\.?$", re.IGNORECASE),
    re.compile(r"^you started an audio call$", re.IGNORECASE),
    re.compile(r"^you started a video chat$", re.IGNORECASE),
)


def fix_meta_mojibake(text: str) -> str:
    """Repair Meta's JSON export quirk where UTF-8 bytes are stored as Latin-1."""
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _is_system_message(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return any(pattern.match(stripped) for pattern in _SYSTEM_PATTERNS)


class InstagramParser(BaseParser):
    """Parses Meta Instagram inbox JSON exports (single file or inbox directory)."""

    platform = "instagram"

    def parse_path(self, path: Path, my_names: Iterable[str]) -> list[MessageEvent]:
        path = Path(path)
        if path.is_file():
            return self.parse_files([path], my_names)

        # Group message_*.json files by parent thread directory
        threads: dict[Path, list[Path]] = {}
        for json_file in sorted(path.rglob("message_*.json")):
            threads.setdefault(json_file.parent, []).append(json_file)

        # Fallback: if user pointed at a folder with arbitrary *.json files
        if not threads:
            for json_file in sorted(path.rglob("*.json")):
                threads.setdefault(json_file.parent, []).append(json_file)

        all_events: list[MessageEvent] = []
        for files in threads.values():
            all_events.extend(self.parse_files(files, my_names))

        all_events.sort(key=lambda e: (e.chat_id, e.timestamp))
        return all_events

    def parse_files(
        self, files: list[Path], my_names: Iterable[str]
    ) -> list[MessageEvent]:
        my_name_set = self.normalize_my_names(my_names)
        events: list[MessageEvent] = []

        for file_path in files:
            with file_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)

            title = fix_meta_mojibake(str(data.get("title") or file_path.parent.name))
            thread_path = str(data.get("thread_path") or file_path.parent.name)
            chat_id = f"instagram:{thread_path.lower()}"

            for msg in data.get("messages", []):
                content = msg.get("content")
                if not isinstance(content, str):
                    continue
                fixed_text = fix_meta_mojibake(content).strip()
                if _is_system_message(fixed_text):
                    continue

                sender = fix_meta_mojibake(str(msg.get("sender_name") or "Unknown")).strip()
                ts_ms = msg.get("timestamp_ms")
                if ts_ms is None:
                    continue
                ts = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).replace(
                    tzinfo=None
                )

                events.append(
                    MessageEvent(
                        timestamp=ts,
                        chat_id=chat_id,
                        chat_name=title,
                        sender=sender,
                        is_me=sender.lower() in my_name_set,
                        text=fixed_text,
                        platform=self.platform,
                    )
                )

        events.sort(key=lambda e: e.timestamp)
        return events
