"""Common normalized schema and abstract base class for chat parsers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class MessageEvent:
    """A single normalized chat message across any messaging platform."""

    timestamp: datetime
    chat_id: str
    chat_name: str
    sender: str
    is_me: bool
    text: str
    platform: str


class BaseParser(ABC):
    """Abstract base class for platform-specific chat export parsers."""

    platform: str = "unknown"

    @abstractmethod
    def parse_path(self, path: Path, my_names: Iterable[str]) -> list[MessageEvent]:
        """Parse a single export file or directory into sorted MessageEvents."""

    @staticmethod
    def normalize_my_names(my_names: Iterable[str]) -> set[str]:
        return {name.strip().lower() for name in my_names if name and name.strip()}
