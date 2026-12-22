"""UI-independent helpers for safe resume re-import."""
import re
import tempfile
from pathlib import Path


def parse_uploaded_resume(filename, content, parser):
    """Keep uploaded bytes in a temporary directory that is removed even on errors."""
    with tempfile.TemporaryDirectory(prefix="talentsync-resume-") as directory:
        path = Path(directory) / ("resume" + Path(filename).suffix.lower())
        path.write_bytes(content)
        return parser(str(path))


def _name_key(project):
    name = str(project.get("name") or project.get("title") or "").strip()
    return re.sub(r"\s+", " ", re.sub(r"\s*[-–—]\s*", " - ", name)).casefold()


def merge_projects(existing, extracted, replace=False):
    """Preserve curated descriptions/technologies on merge; replace only by choice."""
    if replace and extracted:
        existing = []
    merged = {}
    for project in existing or []:
        if isinstance(project, dict) and _name_key(project):
            merged[_name_key(project)] = dict(project)
    for project in extracted or []:
        key = _name_key(project)
        if not key:
            continue
        if key not in merged:
            merged[key] = dict(project)
            continue
        original = merged[key]
        if not original.get("description") and project.get("description"):
            original["description"] = project["description"]
        if not original.get("technologies") and project.get("technologies"):
            original["technologies"] = project["technologies"]
    return list(merged.values())
