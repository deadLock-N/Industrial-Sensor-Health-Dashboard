"""Filesystem helpers for generated reports."""

import re
from pathlib import Path
from tempfile import NamedTemporaryFile


def dataset_slug(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name).strip("._") or "dataset"


def write_text(path: Path, content: str) -> None:
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
