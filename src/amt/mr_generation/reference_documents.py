"""Loads the user-selected MR references as read-only generation context."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MRReferences:
    structure: str
    predefined: str
    domain_knowledge: str


def load_references(root: Path) -> MRReferences:
    kb = root / "knowledge_base"
    paths = {
        "structure": kb / "mr_structure_based_upon_type.md",
        "predefined": kb / "predefinedmrsstatements.txt",
        "domain_knowledge": kb / "MR_GENERATION_KNOWLEDGE_BASE.md",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing MR reference document(s): " + ", ".join(missing))
    return MRReferences(**{
        key: path.read_text(encoding="utf-8-sig") for key, path in paths.items()
    })

