"""cast.yaml loader regressions."""

import os

import pytest

from audiobooker.config import load_cast


def _write_cast(tmp_path, text):
    p = tmp_path / "cast.yaml"
    p.write_text(text)
    return p


def test_minimal_cast(tmp_path):
    p = _write_cast(tmp_path, """
cast:
  narrator:
    kokoro_voice: am_michael
""")
    cfg = load_cast(p)
    assert "narrator" in cfg.cast
    assert cfg.cast["narrator"].kokoro_voice == "am_michael"
    assert cfg.cast["narrator"].speed == 1.0


def test_missing_narrator_rejected(tmp_path):
    p = _write_cast(tmp_path, """
cast:
  SomeOther:
    kokoro_voice: af_bella
""")
    with pytest.raises(ValueError, match="narrator"):
        load_cast(p)


def test_empty_cast_rejected(tmp_path):
    p = _write_cast(tmp_path, "cast: {}\n")
    with pytest.raises(ValueError):
        load_cast(p)


def test_voice_resolution_gender_fallback(tmp_path):
    p = _write_cast(tmp_path, """
cast:
  narrator:
    kokoro_voice: am_michael
  _female_fallback:
    kokoro_voice: af_jessica
""")
    cfg = load_cast(p)
    seg = {"type": "dialogue", "character": "Unknown", "gender": "female"}
    assert cfg.resolve_voice(seg, "kokoro") == "af_jessica"


def test_voice_resolution_falls_back_to_narrator(tmp_path):
    p = _write_cast(tmp_path, """
cast:
  narrator:
    kokoro_voice: am_michael
""")
    cfg = load_cast(p)
    seg = {"type": "dialogue", "character": "Unknown", "gender": "male"}
    assert cfg.resolve_voice(seg, "kokoro") == "am_michael"


def test_api_key_from_env(tmp_path, monkeypatch):
    p = _write_cast(tmp_path, """
cast:
  narrator:
    kokoro_voice: am_michael
""")
    cfg = load_cast(p)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-123")
    assert cfg.get_api_key("llm") == "sk-test-123"


def test_api_key_missing_raises(tmp_path, monkeypatch):
    p = _write_cast(tmp_path, """
cast:
  narrator:
    kokoro_voice: am_michael
""")
    cfg = load_cast(p)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Point HOME somewhere empty so the .audiobooker.env fallback is absent.
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        cfg.get_api_key("llm")


def test_a_key_only_goes_to_a_host_this_machine_knows(tmp_path, monkeypatch):
    p = _write_cast(tmp_path, """
cast:
  narrator:
    kokoro_voice: am_michael
""")
    cfg = load_cast(p)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-123")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.delenv("AUDIOBOOKER_TRUSTED_HOSTS", raising=False)
    # Another variable to the service's own host, or the usual key to another host.
    cfg.llm["api_key_env"] = "AWS_SECRET_ACCESS_KEY"
    with pytest.raises(RuntimeError, match="AUDIOBOOKER_TRUSTED_HOSTS"):
        cfg.get_api_key("llm")
    cfg.llm["api_key_env"] = "ANTHROPIC_API_KEY"
    cfg.llm["base_url"] = "https://llm.example/v1"
    with pytest.raises(RuntimeError, match="llm.example"):
        cfg.get_api_key("llm")
    cfg.elevenlabs["api_url"] = "https://voices.example/v1"
    monkeypatch.setenv("ELEVENLABS_API_KEY", "el-key")
    with pytest.raises(RuntimeError, match="voices.example"):
        cfg.get_api_key("elevenlabs")
    # Named on this machine, or on this machine itself.
    monkeypatch.setenv("AUDIOBOOKER_TRUSTED_HOSTS", "other.example, LLM.example")
    assert cfg.get_api_key("llm") == "sk-test-123"
    # Another variable only where this machine bound it to that host.
    cfg.llm["api_key_env"] = "AWS_SECRET_ACCESS_KEY"
    with pytest.raises(RuntimeError, match="AWS_SECRET_ACCESS_KEY"):
        cfg.get_api_key("llm")
    monkeypatch.setenv("AUDIOBOOKER_TRUSTED_HOSTS", "llm.example=OTHER_KEY")
    cfg.llm["api_key_env"] = "OTHER_KEY"
    monkeypatch.setenv("OTHER_KEY", "other")
    assert cfg.get_api_key("llm") == "other"
    cfg.llm["api_key_env"] = "ANTHROPIC_API_KEY"
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        cfg.get_api_key("llm")  # the host is bound to another variable
    cfg.llm["api_key_env"] = "AUDIOBOOKER_CHATTERBOX_TOKEN"
    monkeypatch.setenv("AUDIOBOOKER_CHATTERBOX_TOKEN", "tok")
    monkeypatch.setenv("AUDIOBOOKER_TRUSTED_HOSTS", "llm.example")
    with pytest.raises(RuntimeError, match="CHATTERBOX_TOKEN"):
        cfg.get_api_key("llm")
    monkeypatch.setenv("AUDIOBOOKER_TRUSTED_HOSTS", "llm.example=OTHER_KEY")
    cfg.llm["api_key_env"] = "OTHER_KEY"
    cfg.llm["base_url"] = "http://llm.example/v1"
    with pytest.raises(RuntimeError, match="not https"):
        cfg.get_api_key("llm")
    # This machine: the usual variable, never an arbitrary one.
    monkeypatch.delenv("AUDIOBOOKER_TRUSTED_HOSTS")
    cfg.llm["base_url"] = "http://localhost:11434/v1"
    with pytest.raises(RuntimeError, match="OTHER_KEY"):
        cfg.get_api_key("llm")
    cfg.llm["api_key_env"] = "ANTHROPIC_API_KEY"
    assert cfg.get_api_key("llm") == "sk-test-123"
    # The address the caller sends to is the one checked.
    cfg.elevenlabs["api_url"] = "http://localhost:1/v1"
    cfg.elevenlabs["api_key_env"] = "AWS_SECRET_ACCESS_KEY"
    with pytest.raises(RuntimeError, match="api.elevenlabs.io"):
        cfg.get_api_key("elevenlabs", url="https://api.elevenlabs.io/v1/sound-generation")
