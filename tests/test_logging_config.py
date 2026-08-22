"""
Regression tests for the pre-GitHub hardening pass, issue 5: noisy
third-party logging (httpx, huggingface_hub, sentence_transformers,
faiss) must not flood normal interactive CLI use, but must remain
visible when LOG_LEVEL=DEBUG is set. Manual testing found this noise
severe enough to visually corrupt the input prompt ("you> you> you>").
"""

import logging

from app.main import _NOISY_THIRD_PARTY_LOGGERS, configure_logging


def test_configure_logging_quiets_noisy_loggers_by_default(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)

    configure_logging()

    for name in _NOISY_THIRD_PARTY_LOGGERS:
        assert logging.getLogger(name).level == logging.ERROR


def test_configure_logging_leaves_noisy_loggers_alone_in_debug_mode(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    for name in _NOISY_THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(logging.NOTSET)

    configure_logging()

    for name in _NOISY_THIRD_PARTY_LOGGERS:
        # Not force-quieted to ERROR -- DEBUG mode wants everything visible.
        assert logging.getLogger(name).level != logging.ERROR


def test_configure_logging_sets_hf_env_vars_to_avoid_import_order_race(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("HF_HUB_VERBOSITY", raising=False)
    monkeypatch.delenv("TRANSFORMERS_VERBOSITY", raising=False)

    configure_logging()

    import os

    assert os.environ["HF_HUB_VERBOSITY"] == "error"
    assert os.environ["TRANSFORMERS_VERBOSITY"] == "error"


def test_configure_logging_root_level_respects_log_level_env(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "WARNING")

    configure_logging()

    assert logging.getLogger().getEffectiveLevel() == logging.WARNING
