"""CHIME_DERIVED.md names every entry of the record folders, and the records it keeps out are nowhere in the tree."""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ("docs/evidence", "data", "data/provenance", "tests/data")


def _paths(text):
    return {p.rstrip("/") for p in re.findall(r"`([\w.-]+(?:/[\w.-]+)*/?)`", text)}


def _page():
    """Return the paths under "Kept out of this repository" and those on the rest of the page."""
    text = (ROOT / "CHIME_DERIVED.md").read_text(encoding="utf-8")
    before, section = text.split("## Kept out of this repository\n")
    section, after = section.split("\n## ", 1)
    rows = [line.split("|")[1] for line in section.splitlines() if line.startswith("| `")]
    return _paths("\n".join(rows)), _paths(before + after)


def test_the_records_kept_out_are_not_in_the_tree():
    kept_out, _ = _page()
    assert kept_out, "no table under Kept out of this repository"
    names = {Path(p).name for p in kept_out}
    found = []
    for folder, folders, files in os.walk(ROOT):
        folders[:] = [f for f in folders if not f.startswith(".")]
        found += [str((Path(folder) / n).relative_to(ROOT)) for n in folders + files if n in names]
    assert not found, f"CHIME has not cleared these records (CHIME_DERIVED.md): {sorted(found)}"


def test_the_page_names_every_entry_of_the_record_folders():
    _, named = _page()
    entries = {f"{folder}/{p.name}" for folder in RECORDS for p in (ROOT / folder).iterdir()
               if p.name not in ("README.md", "__pycache__") and not p.name.startswith(".")} - set(RECORDS)
    unnamed = sorted(entries - named)
    assert not unnamed, f"name these in CHIME_DERIVED.md, or keep them out if CHIME has not cleared them: {unnamed}"
    gone = [p for p in sorted(named) if "/" in p and not (ROOT / p).exists()]
    assert not gone, f"CHIME_DERIVED.md names paths that do not exist: {gone}"
