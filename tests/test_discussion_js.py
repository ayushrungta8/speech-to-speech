import shutil
import subprocess
from pathlib import Path

import pytest


def test_discussion_page_playback_contract_and_timing():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed for the discussion page test")
    script = Path(__file__).with_name("js") / "discussion_playback.test.mjs"
    result = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "JS playback tests passed" in result.stdout
