import logging

import pytest

from src.utils import Timer, get_logger, load_config, set_seed
from src.utils.config import parse_overrides


def test_load_config_and_paths_absolute():
    cfg = load_config("configs/default.yaml")
    assert cfg.training.epochs == 20
    assert cfg.data.split.train + cfg.data.split.val + cfg.data.split.test == pytest.approx(1.0)
    assert cfg.paths.checkpoints.startswith("/") or ":" in cfg.paths.checkpoints


def test_overrides():
    cfg = load_config(
        "configs/default.yaml", overrides=["training.epochs=3", "model.name=xception"]
    )
    assert cfg.training.epochs == 3
    assert cfg.model.name == "xception"
    assert parse_overrides(["a.b=[1,2]"]) == {"a": {"b": [1, 2]}}
    with pytest.raises(ValueError):
        parse_overrides(["bad"])


def test_seed_reproducible():
    import random

    set_seed(7)
    a = random.random()
    set_seed(7)
    assert a == random.random()


def test_logger_no_duplicate_handlers(tmp_path):
    l1 = get_logger("t", log_dir=tmp_path)
    l2 = get_logger("t", log_dir=tmp_path)
    assert l1 is l2 and len(l1.handlers) == 2
    l1.log(logging.INFO, "hello")
    assert (tmp_path / "t.log").exists()


def test_timer():
    with Timer() as t:
        sum(range(1000))
    assert t.elapsed_ms >= 0
