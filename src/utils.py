from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def clean_text(text: str) -> str:
    """Normalize whitespace while keeping the text readable."""
    replacements = {
        "\x00": " ",
        "\uf06e": " - ",
        "\uf0b7": " - ",
        "\u2022": " - ",
        "\u2013": "-",
        "\u2014": "-",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return " ".join(text.split())


def file_hash(path: Path) -> str:
    """Return a short hash for a file so duplicate names stay unique."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:12]


def stable_id(parts: Iterable[object]) -> str:
    raw = "|".join(str(part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def format_citation(metadata: dict) -> str:
    file_name = metadata.get("file_name", "Unknown document")
    page_number = metadata.get("page_number", "?")
    return f"{file_name}, page {page_number}"


def _upload_index_path(upload_dir: Path) -> Path:
    return upload_dir / ".upload_names.json"


def _read_upload_index(upload_dir: Path) -> dict:
    index_path = _upload_index_path(upload_dir)
    if not index_path.exists():
        return {}
    try:
        return json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _write_upload_index(upload_dir: Path, index: dict) -> None:
    _upload_index_path(upload_dir).write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )


def get_recorded_upload_name(path: Path) -> str:
    index = _read_upload_index(path.parent)
    return index.get(path.name, path.name)


def save_uploaded_file(uploaded_file, destination_dir: Path) -> Path:
    """Save a Streamlit upload without silently overwriting an existing file."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    original_name = Path(uploaded_file.name).name
    target = destination_dir / original_name

    if target.exists():
        stem = target.stem
        suffix = target.suffix
        counter = 2
        while target.exists():
            target = destination_dir / f"{stem}_{counter}{suffix}"
            counter += 1

    target.write_bytes(uploaded_file.getbuffer())
    index = _read_upload_index(destination_dir)
    index[target.name] = original_name
    _write_upload_index(destination_dir, index)
    return target
