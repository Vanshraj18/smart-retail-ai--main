"""
Lightweight CSV-backed storage used to log customer visits, sentiment
predictions, and chat interactions. Swap this for a real DB (Postgres/SQLite)
in production; the interface is intentionally tiny so that swap is easy.
"""
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


def _ensure_header(path: Path, fieldnames: List[str]):
    if not path.exists():
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()


def append_row(path: Path, row: Dict):
    fieldnames = list(row.keys())
    _ensure_header(path, fieldnames)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


def read_rows(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
