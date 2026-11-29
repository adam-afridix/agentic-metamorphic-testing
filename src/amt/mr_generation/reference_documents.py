"""Loads the user-selected MR references as read-only generation context."""

from dataclasses import dataclass
from pathlib import Path

from .predefined_retrieval import PredefinedCatalog


@dataclass(frozen=True)
class MRReferences:
    structure: str
    predefined: PredefinedCatalog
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
    return MRReferences(
        structure=paths["structure"].read_text(encoding="utf-8-sig"),
        predefined=PredefinedCatalog.from_text(paths["predefined"].read_text(encoding="utf-8-sig")),
        domain_knowledge=paths["domain_knowledge"].read_text(encoding="utf-8-sig"),
    )

