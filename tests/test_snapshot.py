import hashlib

import pytest

from kazebox import snapshot


def test_explicit_model_directory_has_priority(monkeypatch, tmp_path):
    monkeypatch.setenv("KAZEBOX_MODEL", str(tmp_path / "absent"))
    with pytest.raises(FileNotFoundError, match="hf download"):
        snapshot.resolve()
    for name in snapshot.SHA256:
        (tmp_path / name).touch()
    assert snapshot.resolve(tmp_path) == tmp_path.resolve()
    with pytest.raises(ValueError, match="config.json"):
        snapshot.verify(tmp_path)


def test_pinned_hf_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("KAZEBOX_MODEL", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    directory = tmp_path / "models--Qwen--Qwen3-4B-MLX-4bit" / "snapshots" / snapshot.REVISION
    directory.mkdir(parents=True)
    for name in snapshot.SHA256:
        (directory / name).touch()
        monkeypatch.setitem(snapshot.SHA256, name, hashlib.sha256(b"").hexdigest())
    assert snapshot.resolve() == directory.resolve()
    snapshot.verify(directory)
    (directory / "model-0002.safetensors").touch()
    with pytest.raises(ValueError, match="shards"):
        snapshot.verify(directory)
