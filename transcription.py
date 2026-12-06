from dataclasses import dataclass
from pathlib import Path

from cuda_setup import configure_cuda, require_cuda

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
DEMO_MODEL = PROJECT_ROOT / ".venv" / "model-small"


def local_model_path(location):
    if not str(location).strip():
        raise ValueError("Choose a local CTranslate2 Whisper model folder.")
    path = Path(location).expanduser().resolve()
    if path.is_file() and path.name.lower() == "model.bin":
        path = path.parent
    if not path.is_dir():
        raise ValueError(f"Local model folder does not exist: {path}")

    def has_file(name):
        file = path / name
        return file.is_file() and file.stat().st_size > 0

    missing = [name for name in ("config.json", "model.bin", "tokenizer.json") if not has_file(name)]
    if not any(has_file(name) for name in ("vocabulary.json", "vocabulary.txt")):
        missing.append("vocabulary.json or vocabulary.txt")
    if missing:
        raise ValueError(f"Incomplete local model at {path}. Missing: {', '.join(missing)}")
    return path


# Whisper language tokens supported by the pinned Faster-Whisper release.
LANGUAGE_CODES = (
    "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw "
    "he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my "
    "ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt "
    "uk ur uz vi yi yo zh yue"
).split()


@dataclass(frozen=True)
class Settings:
    model: str = ""
    device: str = "cpu"
    compute: str = ""
    beam: int = 3
    vad: bool = True
    words: bool = True
    language: str = "en"


class Engine:
    def __init__(self):
        self.model = None
        self.key = None

    def load(self, settings):
        compute = settings.compute or ("int8" if settings.device == "cpu" else "float16")
        path = local_model_path(settings.model)
        key = str(path), settings.device, compute
        if self.key == key:
            return
        self.key = self.model = None
        configure_cuda()
        if settings.device == "cuda":
            require_cuda()
        from faster_whisper import WhisperModel

        self.model = WhisperModel(key[0], device=key[1], compute_type=key[2], local_files_only=True)
        self.key = key

    def transcribe(self, audio, offset, settings, hotwords="", prompt=""):
        self.load(settings)
        if settings.language != "en" and (
            settings.language not in self.model.supported_languages
            or self.model.hf_tokenizer.token_to_id(f"<|{settings.language}|>") is None
        ):
            raise ValueError(
                f"The selected model does not support language '{settings.language}'. "
                "Choose a multilingual Whisper model and a supported language."
            )
        segments, _ = self.model.transcribe(
            audio, language=settings.language, task="transcribe", beam_size=settings.beam, vad_filter=settings.vad,
            word_timestamps=settings.words, hotwords=hotwords or None,
            initial_prompt=prompt or None, condition_on_previous_text=False,
        )
        for segment in segments:
            yield {
                "start": max(0, offset + segment.start), "end": max(0, offset + segment.end),
                "raw_text": segment.text.strip(), "text": segment.text.strip(),
                "words": [{"start": offset + w.start, "end": offset + w.end, "text": w.word}
                          for w in segment.words or ()],
            }
