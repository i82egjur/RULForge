"""Descriptions for unannotated model-facade constructor options."""
from pathlib import Path


def _parameter_docs():
    source = Path(__file__).resolve().parents[1] / "docs" / "_science" / "model_parameters.txt"
    entries = {}
    for line in source.read_text(encoding="utf8").splitlines():
        if line and not line.startswith("#"):
            name, type_, description = line.split("|", 2)
            key = tuple(name.split(".")) if "." in name else name
            entries[key] = (type_, description)
    return entries


PARAMETER_DOCS = _parameter_docs()
