import json
import sqlite3
from contextlib import closing
from pathlib import Path


class HistoryStore:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, result TEXT NOT NULL)')

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def add(self, result):
        # Store metadata, not photographs or heatmaps.
        clean = {k: v for k, v in result.items() if k != 'heatmap_png'}
        with closing(self.connect()) as db, db:
            db.execute('INSERT INTO predictions VALUES (?,?,?)', (clean['request_id'], clean['created_at'], json.dumps(clean, allow_nan=False)))

    def recent(self, limit=20):
        if not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError('History limit must be 1..100.')
        with closing(self.connect()) as db, db:
            rows = db.execute('SELECT result FROM predictions ORDER BY created_at DESC LIMIT ?', (limit,)).fetchall()
        return [json.loads(r[0]) for r in rows]
