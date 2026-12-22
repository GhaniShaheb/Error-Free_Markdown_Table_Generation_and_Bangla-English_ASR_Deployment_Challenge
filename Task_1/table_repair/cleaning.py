"""
SAFE cell-text cleaning (Tier A). Only whitespace and invisible characters are touched.
Digits, signs, brackets, commas, periods, '%' and letters are never changed.
"""
import re
from typing import List, Tuple

from .config import RepairConfig

# Invisible characters that are safe to delete. NOT included: U+200C / U+200D (they change Bangla/Indic text).
INVISIBLE_CHARS = {"\u200b", "\ufeff", "\u2060"}
_DELETE_INVISIBLE = {ord(ch): None for ch in INVISIBLE_CHARS}
_ASCII_WHITESPACE_RUN = re.compile(r"[ \t\r\n\f\v]+")
_FINANCIAL_CHARS = set("+-\u2212\u2013\u2014()[]%.,")      # + - − – — ( ) [ ] % . ,


def financial_signature(text: str) -> str:
    """Only the characters that carry financial meaning (digits, signs, brackets, separators), in order.
    Used to PROVE that cleaning and rendering did not alter any financial value."""
    return "".join(ch for ch in text if ch.isdigit() or ch in _FINANCIAL_CHARS)


def clean_cell(text: str, config: RepairConfig) -> Tuple[str, List[str]]:
    """Return (cleaned_text, names_of_rules_that_changed_it). Each rule is independently switchable."""
    cleaned = text
    applied: List[str] = []

    if config.remove_invisible_chars:
        after = cleaned.translate(_DELETE_INVISIBLE)
        if after != cleaned:
            applied.append("invisible_chars_removed")
            cleaned = after

    if config.convert_unicode_spaces:
        # Only NON-ASCII whitespace (NBSP, thin space, ideographic space ...). ASCII whitespace is handled below.
        after = "".join(" " if (ord(ch) > 127 and ch.isspace()) else ch for ch in cleaned)
        if after != cleaned:
            applied.append("unicode_spaces_converted")
            cleaned = after

    if config.collapse_whitespace:
        after = _ASCII_WHITESPACE_RUN.sub(" ", cleaned).strip(" \t\r\n\f\v")
        if after != cleaned:
            applied.append("whitespace_collapsed")
            cleaned = after

    return cleaned, applied
