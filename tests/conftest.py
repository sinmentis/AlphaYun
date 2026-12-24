import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src  # before numpy, because it sets the number of threads
from src.model.checkpoint import load_model
from src.model.exact import Table


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def old_bot():
    """rule table and policy of the original report"""
    rule, model = load_model(ROOT / "src/model/ckpts/bot.ckpt")
    return Table(rule), model["nash"]


@pytest.fixture(scope="session")
def shipped():
    """rule table and model data of the bot that main.py plays with --rule house"""
    rule, model = load_model(ROOT / "src/model/ckpts/exact_def4.npz")
    return Table(rule), model
