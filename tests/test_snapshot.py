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


def test_unsupported_cache_hint_still_verifies_large_files(tmp_path, monkeypatch):
    def unavailable(*_):
        raise OSError("cache hint unsupported")

    monkeypatch.setattr(snapshot.fcntl, "F_NOCACHE", 48, raising=False)
    monkeypatch.setattr(snapshot.fcntl, "fcntl", unavailable)
    for name in snapshot.SHA256:
        (tmp_path / name).touch()
        monkeypatch.setitem(snapshot.SHA256, name, hashlib.sha256(b"").hexdigest())
    snapshot.verify(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="model.safetensors"):
        snapshot.verify(tmp_path)


def test_qwen4_official_alias_and_compatible_tokenizer(monkeypatch, tmp_path):
    monkeypatch.setenv("KAZEBOX_QWEN4_BF16_MODEL", str(tmp_path))
    for name in snapshot.BF16_SHA256:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    (tmp_path / "config.json").write_text(
        '{"model_type":"qwen4_moe","text_config":{"split_ngram_parts":128}}'
    )
    assert snapshot.resolve("Qwen/Qwen4-35B-A3B") == tmp_path
    assert snapshot.resolve(snapshot.QWEN4_BF16) == tmp_path
    assert snapshot.checkpoint(tmp_path)[0] == snapshot.BF16_REPO
    assert snapshot.is_official(tmp_path) and not snapshot.is_w4(tmp_path)
    assert snapshot.resolve(tmp_path) == tmp_path
    monkeypatch.setattr(snapshot, "Tokenizer", type("Fake", (), {"from_file": str}))
    assert snapshot.tokenizer(tmp_path) == str(tmp_path / "tokenizer-compat/tokenizer.json")
    (tmp_path / "model-00007-of-00033.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="KAZEBOX_QWEN4_BF16_MODEL"):
        snapshot.resolve(snapshot.BF16_REPO)
