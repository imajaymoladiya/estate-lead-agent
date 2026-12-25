"""Hands qualified leads to the sales team through a SQLite table."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = ("lead_key", "created_at", "name", "phone", "email", "journey", "budget_gbp", "postcode",
           "property_ids", "notes")


class LeadStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS leads (lead_key TEXT PRIMARY KEY, created_at TEXT, name TEXT, "
                "phone TEXT, email TEXT, journey TEXT, budget_gbp INTEGER, postcode TEXT, "
                "property_ids TEXT, notes TEXT)"
            )

    def save(self, **lead) -> None:
        """Insert or update by lead_key, so a retried turn never creates a duplicate."""
        lead["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        values = [lead.get(c) for c in COLUMNS]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(f"INSERT OR REPLACE INTO leads VALUES ({','.join('?' * len(COLUMNS))})", values)

    def all(self) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute("SELECT * FROM leads ORDER BY created_at")]
