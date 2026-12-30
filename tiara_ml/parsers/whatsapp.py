"""WhatsApp .txt chat export parser (supports Android & iOS formats)."""

from __future__ import annotations

import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Iterable

from .base import BaseParser, MessageEvent

# Invisible directional / whitespace control characters WhatsApp injects
_INVISIBLE_CHARS = re.compile(r"[\u200e\u200f\u202a-\u202e\ufeff]")
_NARROW_SPACE = "\u202f"
_EDITED_TAG_RE = re.compile(r"\s*<This message was edited>\s*", re.IGNORECASE)
_OMITTED_ANGLE_RE = re.compile(r"^<[^>]*omitted>$", re.IGNORECASE)

# Android: "12/05/2025, 21:14 - Sender: text" or "12/5/25, 9:14 PM - Sender: text"
_ANDROID_LINE_RE = re.compile(
    r"^(?P<date>\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}),?\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APMapm]{2})?)\s+-\s+"
    r"(?P<body>.*)$"
)

# iOS: "[12/05/2025, 21:14:03] Sender: text"
_IOS_LINE_RE = re.compile(
    r"^\[(?P<date>\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}),?\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APMapm]{2})?)\]\s+"
    r"(?P<body>.*)$"
)

_IGNORED_TEXTS = {
    "<media omitted>",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "gif omitted",
    "document omitted",
    "contact card omitted",
    "this message was deleted",
    "this message was deleted.",
    "you deleted this message",
    "you deleted this message.",
    "null",
    "missed voice call",
    "missed video call",
}

_DMY_FORMATS = (
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%y %H:%M:%S",
    "%d/%m/%y %H:%M",
    "%d/%m/%Y %I:%M:%S %p",
    "%d/%m/%Y %I:%M %p",
    "%d/%m/%y %I:%M:%S %p",
    "%d/%m/%y %I:%M %p",
)

_MDY_FORMATS = (
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%y %H:%M:%S",
    "%m/%d/%y %H:%M",
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%Y %I:%M %p",
    "%m/%d/%y %I:%M:%S %p",
    "%m/%d/%y %I:%M %p",
)


def _clean_line(line: str) -> str:
    return _INVISIBLE_CHARS.sub("", line).replace(_NARROW_SPACE, " ").rstrip("\r\n")


def _detect_date_order(date_strings: list[str], has_ampm: bool) -> str:
    """Auto-detect whether a WhatsApp export uses 'mdy' or 'dmy' dates."""
    for d in date_strings:
        parts = d.replace("-", "/").replace(".", "/").split("/")
        if len(parts) != 3:
            continue
        try:
            first, second = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if first > 12:
            return "dmy"
        if second > 12:
            return "mdy"
    return "mdy" if has_ampm else "dmy"


def _parse_timestamp(date_str: str, time_str: str, date_order: str = "dmy") -> datetime:
    norm_date = date_str.replace("-", "/").replace(".", "/")
    norm_time = re.sub(r"\s+", " ", time_str.strip()).upper()
    # Ensure space before AM/PM if omitted (e.g. "9:14PM")
    norm_time = re.sub(r"(\d)(AM|PM)$", r"\1 \2", norm_time)
    combined = f"{norm_date} {norm_time}"
    formats = (_MDY_FORMATS + _DMY_FORMATS) if date_order == "mdy" else (_DMY_FORMATS + _MDY_FORMATS)
    for fmt in formats:
        try:
            return datetime.strptime(combined, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized WhatsApp timestamp format: {combined!r}")


def _extract_chat_name(file_path: Path) -> str:
    stem = file_path.stem
    prefix = "WhatsApp Chat with "
    if stem.startswith(prefix):
        return stem[len(prefix) :].strip()
    return stem.strip()


def _is_ignored_text(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return True
    if lowered in _IGNORED_TEXTS:
        return True
    if _OMITTED_ANGLE_RE.match(lowered):
        return True
    if lowered.endswith("omitted") and len(lowered.split()) <= 5:
        return True
    if "messages and calls are end-to-end encrypted" in lowered:
        return True
    if lowered == "waiting for this message. this may take a while.":
        return True
    return False


class WhatsAppParser(BaseParser):
    """Parses exported WhatsApp .txt or .zip files (single file or directory)."""

    platform = "whatsapp"

    def parse_path(self, path: Path, my_names: Iterable[str]) -> list[MessageEvent]:
        path = Path(path)
        if path.is_dir():
            events: list[MessageEvent] = []
            for txt_file in sorted(path.rglob("*.txt")):
                events.extend(self.parse_file(txt_file, my_names))
            for zip_file in sorted(path.rglob("*.zip")):
                events.extend(self.parse_zip(zip_file, my_names))
            return sorted(events, key=lambda e: (e.chat_id, e.timestamp))
        if path.suffix.lower() == ".zip":
            return self.parse_zip(path, my_names)
        return self.parse_file(path, my_names)

    def parse_zip(self, zip_path: Path, my_names: Iterable[str]) -> list[MessageEvent]:
        """Parse any WhatsApp .txt export(s) inside a .zip archive."""
        events: list[MessageEvent] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in sorted(zf.namelist()):
                if not member.lower().endswith(".txt"):
                    continue
                chat_name = _extract_chat_name(Path(member))
                if chat_name.lower() == "_chat":
                    chat_name = _extract_chat_name(zip_path)
                raw_text = zf.read(member).decode("utf-8", errors="replace")
                events.extend(self.parse_lines(raw_text.splitlines(), chat_name, my_names))
        return events

    def parse_file(self, file_path: Path, my_names: Iterable[str]) -> list[MessageEvent]:
        chat_name = _extract_chat_name(file_path)
        with file_path.open("r", encoding="utf-8", errors="replace") as fh:
            return self.parse_lines(fh, chat_name, my_names)

    def parse_lines(
        self, lines: Iterable[str], chat_name: str, my_names: Iterable[str]
    ) -> list[MessageEvent]:
        my_name_set = self.normalize_my_names(my_names)
        chat_id = f"whatsapp:{chat_name.lower()}"

        # First pass: collect raw matches so we can auto-detect MDY vs DMY date order
        matched_rows: list[tuple[str, str, str, str]] = []
        sample_dates: list[str] = []
        has_ampm = False

        for raw_line in lines:
            line = _clean_line(raw_line)
            match = _ANDROID_LINE_RE.match(line) or _IOS_LINE_RE.match(line)
            if match:
                date_str = match.group("date")
                time_str = match.group("time")
                sample_dates.append(date_str)
                if "AM" in time_str.upper() or "PM" in time_str.upper():
                    has_ampm = True
                body = match.group("body")
                if ": " not in body:
                    continue
                sender, text = body.split(": ", 1)
                matched_rows.append((date_str, time_str, sender.strip(), text))
            elif matched_rows and line:
                prev_d, prev_t, prev_sender, prev_text = matched_rows[-1]
                matched_rows[-1] = (prev_d, prev_t, prev_sender, f"{prev_text}\n{line}")

        date_order = _detect_date_order(sample_dates, has_ampm=has_ampm)

        events: list[MessageEvent] = []
        for date_str, time_str, sender, text in matched_rows:
            # Strip inline WhatsApp '<This message was edited>' markers and omitted media lines
            cleaned_lines = [
                _EDITED_TAG_RE.sub("", subline).strip()
                for subline in text.splitlines()
            ]
            cleaned_lines = [sl for sl in cleaned_lines if sl and not _is_ignored_text(sl)]
            cleaned = "\n".join(cleaned_lines).strip()
            if _is_ignored_text(cleaned):
                continue
            try:
                ts = _parse_timestamp(date_str, time_str, date_order=date_order)
            except ValueError:
                continue
            events.append(
                MessageEvent(
                    timestamp=ts,
                    chat_id=chat_id,
                    chat_name=chat_name,
                    sender=sender,
                    is_me=sender.strip().lower() in my_name_set,
                    text=cleaned,
                    platform=self.platform,
                )
            )

        events.sort(key=lambda e: e.timestamp)
        return events
