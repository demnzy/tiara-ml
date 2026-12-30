"""Live Fact Learning & Dynamic Memory Override Engine for Project Tiara.

Allows Tiara to learn new or updated facts directly from Tobi's messages at
runtime, supersede older baked-in weights via topic keys, persist updates to
disk (and PostgreSQL/pgvector in Phase 2), and inject `[LIVE_MEMORY_UPDATES]`
into subsequent `[MODE: proxy]` and `[MODE: assistant]` prompts.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

# Fast-path deterministic patterns when Tobi explicitly states a fact update
_EXPLICIT_UPDATE_PATTERNS = (
    re.compile(
        r"(?i)^(?:hey\s+tiara[,:\s]+)?(?:remember\s+that|update\s+(?:my\s+)?(?:fact|facts|profile|memory)\s*[:,-]?|new\s+fact\s*[:,-]?|note\s+that)\s+(.+)$"
    ),
    re.compile(
        r"(?i)^(?:btw|by\s+the\s+way|heads\s+up|fyi)[,:\s]+(i(?:'m|\s+am)\s+now\s+.+|my\s+new\s+.+|we\s+just\s+(?:hit|crossed|launched|finished)\s+.+|i\s+just\s+(?:finished|moved|started|got|completed)\s+.+)$"
    ),
)

# Questions & commands that must NEVER be treated as declarative personal fact updates
_QUESTION_OR_COMMAND_RE = re.compile(
    r"(?i)^(?:tiara[,:\s]+)?(?:who|what|when|where|why|how|which|can\s+you|could\s+you|would\s+you|"
    r"tell\s+me|explain|describe|summarize|list|write|draft|help\s+me|search|source|find|do\s+you)\b"
)

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had", "not",
    "are", "was", "were", "been", "being", "currently", "now", "today", "just", "into",
    "about", "tobi", "tiara", "user", "owner", "updated", "new", "fact", "profile",
    "does", "will", "across", "over", "more", "than",
}


def is_question_or_assistant_query(message: str) -> bool:
    """Return True if the owner's message is a question or command rather than a fact statement."""
    stripped = message.strip()
    if not stripped:
        return True
    # Explicit teaching prefix overrides question heuristic
    if any(p.match(stripped) for p in _EXPLICIT_UPDATE_PATTERNS):
        return False
    if stripped.endswith("?"):
        return True
    return bool(_QUESTION_OR_COMMAND_RE.match(stripped))


def is_fact_grounded_in_message(fact: str, source_message: str) -> bool:
    """Anti-self-poisoning check: extracted fact MUST share content tokens/numbers with Tobi's message."""
    src_lower = source_message.lower()
    fact_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", fact.lower())
        if tok not in _STOPWORDS
    ]
    # Also check digits (e.g., "400", "4.98", "500", "2pm")
    fact_numbers = re.findall(r"\d+(?:\.\d+)?", fact)
    for num in fact_numbers:
        if num not in src_lower:
            return False

    if not fact_tokens:
        return False

    matched = sum(1 for tok in fact_tokens if tok in src_lower)
    # Require at least 1 substantive token AND >= 30% overlap so invented entities ('omoji') are rejected
    return matched >= 1 and (matched / len(fact_tokens)) >= 0.30

_TOPIC_HINTS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("cgpa", "gpa"), "education.cgpa", "education"),
    (("400 level", "400l", "500 level", "500l", "year 4", "year 5", "300 level", "300l"), "education.level", "education"),
    (("nu age", "nu-age"), "projects.nu_age", "projects"),
    (("kre8",), "projects.kre8", "projects"),
    (("hemafend", "blood pressure"), "projects.hemafend", "projects"),
    (("ares-map", "space apps"), "projects.ares_map", "projects"),
    (("mosquito", "esp32", "mfcc", "dr bala", "dr. bala"), "research.mosquito_esp32", "research"),
    (("tiara", "diadem"), "projects.project_tiara", "projects"),
    (("pytorch students club", "futml"), "leadership.pytorch_futminna", "leadership"),
    (("pytorch nigeria",), "leadership.pytorch_nigeria", "leadership"),
    (("buildhub",), "leadership.buildhub", "leadership"),
    (("readwrite", "intern", "job", "working at"), "work.current", "work"),
    (("in abuja", "in lagos", "in zurich", "moved to", "currently in", "travelling"), "identity.current_location", "identity"),
    (("don't schedule", "no calls", "available", "free after", "busy", "meeting"), "schedule.preference", "schedule"),
)


def _infer_key_and_category(fact_text: str) -> tuple[str, str]:
    lowered = fact_text.lower()
    for keywords, key, category in _TOPIC_HINTS:
        if any(kw in lowered for kw in keywords):
            return key, category
    slug = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")[:28] or "note"
    return f"custom.{slug}", "personal"


@dataclass
class FactEntry:
    key: str
    category: str
    fact: str
    updated_at: str
    supersedes_existing: bool = True
    source: str = "owner_message"
    previous_versions: list[str] = field(default_factory=list)


class LiveMemoryEngine:
    """Manages baseline baked facts + dynamic runtime fact updates learned from Tobi."""

    def __init__(
        self,
        live_facts_path: Path,
        baseline_facts_path: Path | None = None,
    ) -> None:
        self.live_facts_path = Path(live_facts_path)
        self.baseline_facts_path = Path(baseline_facts_path) if baseline_facts_path else None
        self.baseline_by_key: dict[str, dict] = {}
        self.live_by_key: dict[str, FactEntry] = {}
        self._load()

    def _load(self) -> None:
        if self.baseline_facts_path and self.baseline_facts_path.exists():
            raw = json.loads(self.baseline_facts_path.read_text(encoding="utf-8"))
            for item in raw.get("facts", []):
                if isinstance(item, dict) and "key" in item:
                    self.baseline_by_key[item["key"]] = item

        if self.live_facts_path.exists():
            raw_live = json.loads(self.live_facts_path.read_text(encoding="utf-8"))
            for item in raw_live.get("updates", []):
                entry = FactEntry(**item)
                self.live_by_key[entry.key] = entry

    def save(self) -> None:
        self.live_facts_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "updates": [asdict(entry) for entry in self.live_by_key.values()],
        }
        self.live_facts_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def upsert_fact(
        self,
        key: str,
        category: str,
        fact: str,
        supersedes_existing: bool = True,
        source: str = "owner_message",
    ) -> FactEntry:
        """Insert or supersede a fact by key, preserving previous values in history."""
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        prev_history: list[str] = []

        if key in self.live_by_key:
            old = self.live_by_key[key]
            prev_history = list(old.previous_versions)
            if old.fact.strip() != fact.strip():
                prev_history.append(f"{old.updated_at}: {old.fact}")
        elif key in self.baseline_by_key:
            base_old = self.baseline_by_key[key]
            prev_history.append(f"{base_old.get('updated_at', 'baseline')}: {base_old['fact']}")

        did_supersede = supersedes_existing or (key in self.live_by_key) or (key in self.baseline_by_key)
        entry = FactEntry(
            key=key,
            category=category,
            fact=fact.strip(),
            updated_at=now_str,
            supersedes_existing=did_supersede,
            source=source,
            previous_versions=prev_history[-5:],
        )
        self.live_by_key[key] = entry
        self.save()
        return entry

    def learn_from_owner_message(
        self,
        message: str,
        router_llm_fn: Callable[[str], str] | None = None,
    ) -> FactEntry | None:
        """Extract & persist a new/updated fact from Tobi's message with anti-poisoning guardrails."""
        stripped = message.strip()
        if not stripped:
            return None

        # Guardrail 1: Never extract personal facts from questions or assistant commands
        if is_question_or_assistant_query(stripped):
            return None

        # 1. If a `[MODE: tool_router]` model callable is provided, ask it first
        if router_llm_fn is not None:
            router_input = f"[SENDER: owner_tobi]\nMessage: {stripped}"
            try:
                raw_json = router_llm_fn(router_input)
                parsed = json.loads(raw_json)
                if parsed.get("tool") == "memory.upsert_fact":
                    args = parsed.get("args", {})
                    fact_val = str(args.get("fact", "")).strip()
                    # Guardrail 2: Extractive grounding check — reject hallucinated entities/numbers!
                    if fact_val and is_fact_grounded_in_message(fact_val, stripped):
                        inferred_k, inferred_c = _infer_key_and_category(fact_val)
                        key = str(args.get("key") or inferred_k).strip()
                        cat = str(args.get("category") or inferred_c).strip()
                        sup = bool(args.get("supersedes_existing", True))
                        return self.upsert_fact(key=key, category=cat, fact=fact_val, supersedes_existing=sup)
            except Exception:
                pass

        # 2. Deterministic fast-path for explicit fact-teaching statements
        for pattern in _EXPLICIT_UPDATE_PATTERNS:
            m = pattern.match(stripped)
            if m:
                extracted = m.group(1).strip().rstrip(".") + "."
                key, cat = _infer_key_and_category(extracted)
                return self.upsert_fact(key=key, category=cat, fact=extracted)

        return None

    def format_live_updates_block(self, query: str = "", max_items: int = 12) -> str:
        """Render key-free `[LIVE_MEMORY_UPDATES]` bullets so internal key slugs never leak into replies."""
        if not self.live_by_key:
            return ""

        q_tokens = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
        entries = list(self.live_by_key.values())

        def _score(e: FactEntry) -> tuple[int, str]:
            hay = f"{e.key} {e.category} {e.fact}".lower()
            overlap = sum(1 for tok in q_tokens if tok in hay)
            return (overlap, e.updated_at)

        ranked = sorted(entries, key=_score, reverse=True)[:max_items]
        lines = [
            "[LIVE_MEMORY_UPDATES] (Newest facts from Tobi — ALWAYS override older baked-in memory if conflicting)"
        ]
        for e in ranked:
            lines.append(f"- (Updated {e.updated_at}) {e.fact}")
        return "\n".join(lines)
