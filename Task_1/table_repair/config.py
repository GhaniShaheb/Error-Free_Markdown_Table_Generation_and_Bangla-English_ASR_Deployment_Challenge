"""Switches for formatting and structural repairs."""
from dataclasses import dataclass, fields, replace
from typing import List


@dataclass(frozen=True)
class RepairConfig:
    # ---------------- Tier A: safe formatting rules ----------------
    # Remove only truly invisible characters: U+200B (zero-width space), U+FEFF (BOM), U+2060 (word joiner).
    # U+200C / U+200D (zero-width non-joiner / joiner) are NEVER removed: they matter in Bangla and other scripts.
    remove_invisible_chars: bool = True
    # Non-breaking space, thin space, ideographic space ... -> a normal space.
    convert_unicode_spaces: bool = True
    # Trim cells and collapse runs of spaces/tabs into one space. (Does not remove spaces BETWEEN characters.)
    collapse_whitespace: bool = True
    # Make the table rectangular by appending EMPTY cells to short rows (never invents a value).
    pad_short_rows: bool = True
    # Keep alignment markers from the source delimiter row (:---, ---:, :---:). Colons are valid Markdown, not errors.
    keep_delimiter_alignment: bool = True

    promote_header: bool = True
    consolidate_header: bool = True
    merge_columns: bool = True
    collapse_rows: bool = False

    # ---------------- Audit settings (do not change the output table) ----------------
    audit_cell_edits: bool = False   # True: one audit entry per edited cell (large); False: one summary entry
    audit_text_limit: int = 200      # long texts in the audit log are shortened to this many characters

    def with_changes(self, **changes) -> "RepairConfig":
        """Return a copy with some switches changed, e.g. DEFAULT_CONFIG.with_changes(pad_short_rows=False)."""
        return replace(self, **changes)

    @classmethod
    def switch_names(cls) -> List[str]:
        """Names of all on/off switches (used by the command-line --disable option)."""
        return [f.name for f in fields(cls) if isinstance(f.default, bool)]


DEFAULT_CONFIG = RepairConfig()
