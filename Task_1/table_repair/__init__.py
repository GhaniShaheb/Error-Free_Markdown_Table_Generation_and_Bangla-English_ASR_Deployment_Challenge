"""Rule-based Markdown table repair (Task 1). Phase 1 = parser + safe cleaning + canonical rendering."""
from .config import DEFAULT_CONFIG, RepairConfig
from .pipeline import RepairResult, correct_table, repair_with_audit

__all__ = ["correct_table", "repair_with_audit", "RepairConfig", "DEFAULT_CONFIG", "RepairResult"]
