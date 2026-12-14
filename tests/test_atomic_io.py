import json
import os
from unittest.mock import patch

import pytest

from scripts.atomic_io import atomic_json


def test_transient_sharing_lock_retries_without_losing_checkpoint(tmp_path):
    target = tmp_path / "progress.json"
    target.write_text('{"completed_rows": 32}', encoding="utf-8")
    replace = os.replace
    calls = []

    def temporarily_locked(source, destination):
        calls.append(source)
        assert json.loads(target.read_text()) == {"completed_rows": 32}
        if len(calls) < 3:
            raise PermissionError("simulated Windows sharing lock")
        return replace(source, destination)

    with patch("scripts.atomic_io.os.replace", side_effect=temporarily_locked), patch("scripts.atomic_io.time.sleep"):
        atomic_json(target, {"completed_rows": 64})
    assert len(calls) == 3
    assert json.loads(target.read_text()) == {"completed_rows": 64}
    assert not list(tmp_path.glob("*.tmp"))


def test_permanent_denial_keeps_last_valid_checkpoint(tmp_path):
    target = tmp_path / "progress.json"
    target.write_text('{"completed_rows": 32}', encoding="utf-8")
    with patch("scripts.atomic_io.os.replace", side_effect=PermissionError("persistent denial")), patch("scripts.atomic_io.time.sleep"):
        with pytest.raises(PermissionError):
            atomic_json(target, {"completed_rows": 64})
    assert json.loads(target.read_text()) == {"completed_rows": 32}
    assert not list(tmp_path.glob("*.tmp"))
