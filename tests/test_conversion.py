import json
from threading import Event

import pytest

import conversion
from conversion import local_model_path, prepare_model


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(conversion, "CACHE", tmp_path / "cache")
    (tmp_path / "config.json").write_text('{"model_type":"whisper"}')
    for name in ("tokenizer.json", "preprocessor_config.json", "model.safetensors"):
        (tmp_path / name).write_text("{}")
    return tmp_path


def test_cache_and_source_change(source, monkeypatch):
    calls = []

    def convert(folder, out, stop):
        calls.append(folder)
        out.mkdir()
        for name in ("config.json", "model.bin", "vocabulary.json", "tokenizer.json"):
            (out / name).write_text("test")

    monkeypatch.setattr(conversion, "run_converter", convert)
    result = prepare_model(source / "model.safetensors")
    assert prepare_model(source) == prepare_model(result / "model.bin") == result
    assert calls == [source]
    (source / "model.safetensors").write_text("changed")
    assert prepare_model(source) != result
    assert len(calls) == 2
    assert not (source / "model.bin").exists()


def test_incomplete_or_wrong_model(source):
    (source / "config.json").write_text('{"model_type":"other"}')
    with pytest.raises(ValueError, match="Whisper"):
        local_model_path(source)
    (source / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="tokenizer.json"):
        local_model_path(source)


def test_shards(source):
    shard = source / "model-00001-of-00002.safetensors"
    (source / "model.safetensors").rename(shard)
    index = source / conversion.INDEX
    index.write_text(json.dumps({"weight_map": {"one": shard.name, "two": "other.safetensors"}}))
    with pytest.raises(ValueError, match="other.safetensors"):
        local_model_path(source)
    (source / "other.safetensors").write_text("test")
    assert local_model_path(shard) == local_model_path(index) == source
    index.write_text(json.dumps({"weight_map": {"one": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="shard"):
        local_model_path(source)


@pytest.mark.parametrize("cancel", [True, False])
def test_interrupted_conversion(source, monkeypatch, cancel):
    def interrupt(folder, out, stop):
        out.mkdir()
        (out / "model.bin").write_text("partial")
        if cancel:
            stop.set()
        else:
            raise RuntimeError("conversion failed")

    monkeypatch.setattr(conversion, "run_converter", interrupt)
    if cancel:
        assert prepare_model(source, Event()) is None
    else:
        with pytest.raises(RuntimeError, match="conversion failed"):
            prepare_model(source)
    assert not list(conversion.CACHE.iterdir())
