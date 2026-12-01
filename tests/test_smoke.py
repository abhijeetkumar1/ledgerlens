import ledgerlens
from ledgerlens import config


def test_imports():
    assert ledgerlens.__version__
    assert config.EMBED_PROVIDER in {"hf", "openai"}
