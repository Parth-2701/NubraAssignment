from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DOCUMENT_SUFFIXES = (".pdf", ".docx")
STATUS_VALUES = ("in_force", "superseded", "amended", "uncertain")
FILENAME_PATTERN = re.compile(r"^(\d{2})_([A-Za-z]+)_(?:(\d{4}-\d{2}(?:-\d{2})?)_)?(.+)$")
DATE_PATTERN = re.compile(r"\d{4}-\d{2}(?:-\d{2})?")
LIST_FIELDS = ("supersedes", "superseded_by", "amends", "amended_by")
AUTHORITY_ORDER = ("sebi_regulation", "sebi_circular", "nse_circular", "nse_faq")


def compute_authority_tier(issuer: str, kind: str) -> int:
    iss = issuer.upper()
    k = kind.lower()
    if iss == "SEBI" and k == "regulations":
        return 1
    if iss == "SEBI":
        return 2
    if iss == "NSE" and k == "faq":
        return 4
    return 3


@dataclass
class DocMeta:
    file: str
    number: str
    title: str
    issuer: str
    date: str
    kind: str
    status: str = "in_force"
    supersedes: list[str] = field(default_factory=list)
    superseded_by: list[str] = field(default_factory=list)
    amends: list[str] = field(default_factory=list)
    amended_by: list[str] = field(default_factory=list)
    effective_from: str = ""
    authority_tier: int = 3
    notes: str = ""

    def __post_init__(self) -> None:
        if self.authority_tier not in (1, 2, 3, 4):
            self.authority_tier = compute_authority_tier(self.issuer, self.kind)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def newer_versions(self) -> list[str]:
        return [*self.amended_by, *self.superseded_by]

    def effective_date_str(self) -> str:
        return self.effective_from or self.date

    def is_effective_on(self, as_of_date: str) -> bool:
        if not as_of_date:
            return True
        eff = self.effective_date_str()
        if not eff:
            return True
        return eff <= as_of_date

    def effective_status(self, as_of_date: str = "", registry: dict[str, "DocMeta"] | None = None) -> str:
        if as_of_date and not self.is_effective_on(as_of_date):
            return "future"
        if as_of_date and self.status == "superseded" and registry:
            replacers = [registry[r] for r in self.superseded_by if r in registry]
            if replacers and all(not rep.is_effective_on(as_of_date) for rep in replacers):
                return "in_force"
        if as_of_date and self.status == "amended" and registry:
            amenders = [registry[r] for r in self.amended_by if r in registry]
            if amenders and all(not am.is_effective_on(as_of_date) for am in amenders):
                return "in_force"
        return self.status


def guess_kind(title: str) -> str:
    lowered = title.lower()
    for keyword, kind in (
        ("master-circular", "master_circular"),
        ("annexure", "annexure"),
        ("faq", "faq"),
        ("corrigendum", "corrigendum"),
        ("undertaking", "undertaking"),
        ("regulations", "regulations"),
    ):
        if keyword in lowered:
            return kind
    return "circular"


def meta_from_filename(file: str) -> DocMeta:
    stem = Path(file).stem
    match = FILENAME_PATTERN.match(stem)
    if not match:
        return DocMeta(file=file, number=stem[:2], title=stem, issuer="", date="", kind="circular")
    number, issuer, date, title = match.groups()
    if date is None:
        found = DATE_PATTERN.search(title)
        date = found.group(0) if found else ""
    kind = guess_kind(title)
    iss = issuer.upper()
    return DocMeta(
        file=file,
        number=number,
        title=title.replace("-", " ").replace("_", " "),
        issuer=iss,
        date=date,
        kind=kind,
        authority_tier=compute_authority_tier(iss, kind),
    )


def as_file_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def merge_entry(base: DocMeta, entry: dict[str, Any]) -> DocMeta:
    for name in ("title", "issuer", "kind", "notes", "effective_from"):
        if entry.get(name):
            setattr(base, name, str(entry[name]))
    if entry.get("date"):
        base.date = str(entry["date"])
    if entry.get("status") in STATUS_VALUES:
        base.status = entry["status"]
    for name in LIST_FIELDS:
        if name in entry:
            setattr(base, name, as_file_list(entry[name]))
    if isinstance(entry.get("authority_tier"), int):
        base.authority_tier = int(entry["authority_tier"])
    else:
        base.authority_tier = compute_authority_tier(base.issuer, base.kind)
    return base


def read_registry_entries(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return []
    entries = data.get("documents", []) if isinstance(data, dict) else []
    return [entry for entry in entries if isinstance(entry, dict) and entry.get("file")]


def list_document_files(documents_dir: Path) -> list[str]:
    if not documents_dir.exists():
        return []
    return sorted(p.name for p in documents_dir.iterdir() if p.suffix.lower() in DOCUMENT_SUFFIXES)


def validate_registry_links(registry: dict[str, DocMeta]) -> list[str]:
    errors: list[str] = []
    for file, meta in registry.items():
        for field_name in LIST_FIELDS:
            for ref in getattr(meta, field_name):
                if ref not in registry:
                    errors.append(f"{file}: {field_name} references unknown file {ref!r}")
    return errors


def load_registry(registry_path: Path | None, documents_dir: Path | None = None) -> dict[str, DocMeta]:
    registry: dict[str, DocMeta] = {}
    for file in list_document_files(documents_dir) if documents_dir else []:
        registry[file] = meta_from_filename(file)
    for entry in read_registry_entries(registry_path):
        file = str(entry["file"])
        registry[file] = merge_entry(registry.get(file) or meta_from_filename(file), entry)
    return dict(sorted(registry.items()))


def registry_from_dict(data: dict[str, dict[str, Any]]) -> dict[str, DocMeta]:
    return {file: DocMeta(**values) for file, values in data.items()}