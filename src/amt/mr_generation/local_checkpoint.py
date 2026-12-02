"""Check a local Diffusers snapshot before allocating inference memory."""

import json
from pathlib import Path


def require_diffusers_snapshot(directory: Path, name: str, *, components: dict[str, str],
                               variant: str | None = None) -> None:
    if not (directory / "model_index.json").is_file():
        raise RuntimeError(f"{name} requires a local Diffusers checkpoint in {directory}")

    missing = []
    for component, stem in components.items():
        folder = directory / component
        if not (folder / "config.json").is_file():
            missing.append(f"{component}/config.json")
        weight_name = f"{stem}.{variant}.safetensors" if variant else f"{stem}.safetensors"
        single = folder / weight_name
        if single.is_file() and single.stat().st_size:
            continue
        index_name = f"{stem}.safetensors.index.{variant}.json" if variant else f"{stem}.safetensors.index.json"
        index = folder / index_name
        if not index.is_file():
            missing.append(f"{component}/{weight_name} (or its shard index)")
            continue
        metadata = json.loads(index.read_text(encoding="utf-8"))
        weight_map = metadata.get("weight_map") if isinstance(metadata, dict) else None
        if (not isinstance(weight_map, dict) or not weight_map
                or any(not isinstance(shard, str) or Path(shard).name != shard for shard in weight_map.values())):
            raise ValueError(f"Invalid weight map in {index}")
        for shard in sorted(set(weight_map.values())):
            file = folder / shard
            if not file.is_file() or not file.stat().st_size:
                missing.append(f"{component}/{shard}")
    if missing:
        raise RuntimeError(f"Incomplete {name} checkpoint in {directory}. Missing: {', '.join(missing)}")
