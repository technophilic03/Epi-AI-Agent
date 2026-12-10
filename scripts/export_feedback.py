#!/usr/bin/env python3.12
"""Export private feedback as JSON Lines using read-only database access."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("/srv/epi-agent/runtime/feedback.sqlite3"))
    args = parser.parse_args()
    try:
        connection = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        with connection:
            for row in connection.execute("SELECT * FROM support_feedback ORDER BY created_at, id"):
                print(json.dumps(dict(row), ensure_ascii=False))
        connection.close()
    except sqlite3.Error as error:
        parser.exit(1, f"Could not read feedback database: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
