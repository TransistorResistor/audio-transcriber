"""Offline conversion subprocess and shared local model cache."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

CACHE = Path(__file__).resolve().parent / "models" / ".converted"
INDEX = "model.safetensors.index.json"


def local_model_path(location):
    if not str(location).strip():
        raise ValueError("Choose a local Whisper model folder.")
    path = Path(location).expanduser()
    if path.is_file() and (path.name.lower() in ("model.bin", INDEX) or path.suffix == ".safetensors"):
        path = path.parent
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(f"Local model folder does not exist: {path}")

    def has_file(name):
        file = path / name
        return file.is_file() and file.stat().st_size > 0

    if not (path / "model.bin").is_file() and ((path / "model.safetensors").exists() or (path / INDEX).exists()):
        source_files(path)
        return path

    missing = [name for name in ("config.json", "model.bin", "tokenizer.json") if not has_file(name)]
    if not any(has_file(name) for name in ("vocabulary.json", "vocabulary.txt")):
        missing.append("vocabulary.json or vocabulary.txt")
    if missing:
        raise ValueError(f"Incomplete local model at {path}. Missing: {', '.join(missing)}")
    return path


def read_object(file):
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid JSON object in {file}")
    return data


def source_files(path):
    names = ["config.json", "tokenizer.json", "preprocessor_config.json"]
    if (path / "generation_config.json").exists():
        names.append("generation_config.json")
    if (path / "model.safetensors").is_file():
        names.append("model.safetensors")
    else:
        names.append(INDEX)
        mapping = read_object(path / INDEX).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Missing safetensors weight_map in " + str(path / INDEX))
        for name in mapping.values():
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("Invalid safetensors shard name")
        names.extend(sorted(set(mapping.values())))
    missing = [n for n in names if not (path / n).is_file() or not (path / n).stat().st_size]
    if missing:
        raise ValueError(f"Incomplete Whisper folder at {path}. Missing: {', '.join(missing)}")
    config = read_object(path / "config.json")
    if config.get("model_type") != "whisper" or (
        config.get("architectures") and "WhisperForConditionalGeneration" not in config["architectures"]
    ):
        raise ValueError(f"Expected a Hugging Face Whisper model at {path}")
    return [path / name for name in names]


def convert(source, output):
    from ctranslate2.converters import TransformersConverter
    from tokenizers import Tokenizer
    from types import SimpleNamespace
    from transcription import LANGUAGE_CODES

    class OfflineConverter(TransformersConverter):
        def load_model(self, cls, path, **kwargs):
            return cls.from_pretrained(path, local_files_only=True, use_safetensors=True, **kwargs)

        def load_tokenizer(self, cls, path, **kwargs):
            # CT2 needs the vocabulary and language tokens, including on Transformers 5.
            tokenizer = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
            vocab = tokenizer.get_vocab()
            langs = [f"<|{code}|>" for code in LANGUAGE_CODES if f"<|{code}|>" in vocab]
            langs.sort(key=vocab.get)
            return SimpleNamespace(get_vocab=tokenizer.get_vocab, additional_special_tokens=langs,
                                   additional_special_tokens_ids=[vocab[token] for token in langs])

    OfflineConverter(source, copy_files=["tokenizer.json", "preprocessor_config.json"],
                     load_as_float16=True).convert(output, quantization="float16")


def run_converter(source, output, stop):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", PYTHONIOENCODING="utf-8")
    with tempfile.TemporaryFile(dir=output.parent) as log:
        with subprocess.Popen([sys.executable, __file__, str(source), str(output)], env=env,
                              stdout=log, stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
            while child.poll() is None:
                if stop and stop.is_set():
                    child.kill()
                    return
                try:
                    child.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
            if child.returncode:
                log.seek(0)
                detail = log.read().decode("utf-8", "replace").strip()[-1200:]
                raise RuntimeError("Offline Whisper conversion failed. Check requirements-conversion.txt "
                                   f"and free disk space.\n{detail}")


def prepare_model(location, stop=None):
    source = local_model_path(location)
    if (source / "model.bin").is_file():
        return source
    if stop and stop.is_set():
        return None
    files = source_files(source)
    stats = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files]
    digest = hashlib.sha256(json.dumps([str(source), stats]).encode()).hexdigest()[:24]
    target = CACHE / digest
    if not target.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as temp:
            output = Path(temp) / "model"
            run_converter(source, output, stop)
            if stop and stop.is_set():
                return None
            local_model_path(output)
            if not (output / "model.bin").is_file():
                raise ValueError("Conversion did not produce model.bin")
            try:
                output.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    return local_model_path(target)


if __name__ == "__main__":
    convert(*sys.argv[1:])
