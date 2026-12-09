"""Per-user state shared by both desktop interfaces."""
import json
import os
from pathlib import Path

from session import atomic_json

DATA = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "AudioTranscriber"
DEFAULT_CACHE = DATA / "models"


def cache_folder():
    try:
        value = json.loads((DATA / "cache.json").read_text(encoding="utf-8"))
        if isinstance(value, str) and Path(value).is_absolute():
            return Path(value)
    except (OSError, ValueError):
        pass
    return DEFAULT_CACHE


def save_cache(value):
    folder = Path(os.path.expandvars(value.strip())).expanduser() if value.strip() else DEFAULT_CACHE
    if not folder.is_absolute():
        raise ValueError("Choose an absolute path for the model cache.")
    if folder != cache_folder():
        DATA.mkdir(parents=True, exist_ok=True)
        atomic_json(DATA / "cache.json", str(folder))


def model_history():
    local = DATA / "model_locations.json"
    for path in (local, Path(__file__).with_name(local.name)):
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(saved, list):
                return [item for item in saved if isinstance(item, str)]
        except (OSError, ValueError):
            continue
    return []


def remember_models(paths):
    DATA.mkdir(parents=True, exist_ok=True)
    atomic_json(DATA / "model_locations.json", paths)


def session_folder():
    cwd = Path.cwd()
    # Windows resolves mapped network drives to UNC paths.
    return (DATA if cwd.resolve().drive.startswith("\\\\") else cwd) / "sessions"
