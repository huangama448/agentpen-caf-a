"""Atomic JSON publication, including transient Windows reader/AV sharing locks."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        for attempt in range(10):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(min(.01 * 2 ** attempt, .25))
    finally:
        # An unsuccessful publication must leave the previous checkpoint intact.
        temporary.unlink(missing_ok=True)
