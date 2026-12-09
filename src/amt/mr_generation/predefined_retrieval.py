"""Parse the MR catalog and resolve entries selected by the model."""

import re
from dataclasses import dataclass

CATALOG_HEADING = re.compile(
    r"^(?:(MR-\d+): [^\n]+|PART ([A-Z]) - [^\n]+|PAPER SOURCES)$", re.MULTILINE
)


@dataclass(frozen=True)
class PredefinedCatalog:
    rules: str
    entries: dict[str, str]

    @classmethod
    def from_text(cls, text: str) -> "PredefinedCatalog":
        headings = list(CATALOG_HEADING.finditer(text))
        if not headings or headings[0].group(2) != "A":
            raise ValueError("Predefined MR catalog must start its relations with PART A")

        entries = {}
        prepared_edit_rules = ""
        generation_rules = ""
        for index, heading in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            section = text[heading.start():end].strip()
            mr_id, part = heading.groups()
            if mr_id:
                if mr_id in entries:
                    raise ValueError(f"Duplicate predefined MR catalog entry: {mr_id}")
                entries[mr_id] = section
            if part == "D":
                prepared_edit_rules = section
            if part == "E":
                generation_rules = section

        if len(entries) < 4:
            raise ValueError("Predefined MR catalog must contain at least four entries")
        if not generation_rules:
            raise ValueError("Missing generation rules (PART E) in predefined MR catalog")
        oracle_rules = text[:headings[0].start()].strip()
        rules = "\n\n".join(filter(None, (oracle_rules, prepared_edit_rules, generation_rules)))
        return cls(rules=rules, entries=entries)

    def index_text(self) -> str:
        """Show every title, statement, and any explicit applicability section."""
        summaries = []
        for entry in self.entries.values():
            title = entry.splitlines()[0]
            statement = entry.partition("\nStatement:\n")[2].split("\n\n", 1)[0]
            applicability = entry.partition("\nApplicability:\n")[2].split("\n\n", 1)[0]
            summary = f"{title}\n{' '.join(statement.split())}"
            if applicability:
                summary += f"\nApplicability: {' '.join(applicability.split())}"
            summaries.append(summary)
        return "\n\n".join(summaries)

    def selection_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "mr_ids": {
                    "type": "array", "minItems": 4, "maxItems": 4, "uniqueItems": True,
                    "items": {"type": "string", "enum": list(self.entries)},
                },
            },
            "required": ["mr_ids"],
            "additionalProperties": False,
        }

    def resolve_selection(self, selection: object) -> dict[str, str]:
        if not isinstance(selection, dict) or selection.keys() != {"mr_ids"}:
            raise ValueError("MR retrieval must return an object containing only mr_ids")
        selected = selection["mr_ids"]
        if not isinstance(selected, list) or len(selected) != 4 or not all(isinstance(item, str) for item in selected):
            raise ValueError("MR retrieval must return four catalog IDs as strings")
        if len(set(selected)) != len(selected):
            raise ValueError("MR retrieval returned duplicate catalog IDs")
        missing = [mr_id for mr_id in selected if mr_id not in self.entries]
        if missing:
            raise ValueError(f"MR retrieval returned unknown catalog IDs: {', '.join(missing)}")
        return {mr_id: self.entries[mr_id] for mr_id in selected}


