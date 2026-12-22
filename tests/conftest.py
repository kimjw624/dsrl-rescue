from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


@pytest.fixture(scope="session")
def setup():
    """(model, learned hover policy, default settings)"""
    from dsrl_rescue import POLICY
    from dsrl_rescue.config import RescueConfig
    from dsrl_rescue.model import load_backup
    m, actor, _ = load_backup(POLICY)
    return m, actor, RescueConfig()
