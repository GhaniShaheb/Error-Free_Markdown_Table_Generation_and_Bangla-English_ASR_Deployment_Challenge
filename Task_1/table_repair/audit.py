"""Audit log: a record of EVERY change (or warning) the repair made, so nothing happens silently."""
from dataclasses import asdict, dataclass
from typing import List


@dataclass
class AuditEntry:
    rule: str            # name of the rule, e.g. "short_row_padded"
    tier: str            # "A" = safe formatting; later "B" / "C" for heuristic rules
    action: str          # "removed" | "added" | "modified" | "warning" (warning = noticed, NOT changed)
    location: str        # where, e.g. "row 3 (line 7)" or "line 1"
    before: str = ""     # text before the change (shortened if long)
    after: str = ""      # text after the change
    note: str = ""       # free-text explanation

    def to_dict(self) -> dict:
        return asdict(self)


class AuditLog:
    """Collects AuditEntry objects in the order the changes were made."""

    def __init__(self, text_limit: int = 200):
        self._entries: List[AuditEntry] = []
        self._text_limit = text_limit

    def _shorten(self, text: str) -> str:
        if len(text) <= self._text_limit:
            return text
        return text[: self._text_limit] + f"... [{len(text) - self._text_limit} more characters]"

    def add(self, rule, tier, action, location, before="", after="", note="") -> None:
        self._entries.append(AuditEntry(rule, tier, action, location,
                                        self._shorten(before), self._shorten(after), note))

    def to_list(self) -> List[dict]:
        return [entry.to_dict() for entry in self._entries]

    def __len__(self) -> int:
        return len(self._entries)
