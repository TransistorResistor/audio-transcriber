from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4


def atomic_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def append(path, data):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(data, ensure_ascii=False) + "\n")


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.endswith("\n"):
                rows.append(json.loads(line))
    return rows


def stamp(value, milliseconds=False):
    ms = round(max(0, value) * 1000)
    base = f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}"
    return f"{base},{ms % 1000:03}" if milliseconds else base


def plain_fragment(row, previous, raw=False):
    key = "raw_text" if raw else "text"
    text = row[key].strip()
    if text and row.get("speaker") and (previous is None or previous.get("speaker") != row["speaker"]):
        return ("\n\n" if previous else "") + f"{row['speaker']}: {text}"
    if not text or previous is None:
        return text
    preceding = previous[key].rstrip()
    gap = row["start"] - previous["end"]
    if gap >= 3 or (row.get("slide") is not None and row.get("slide") != previous.get("slide")):
        return "\n\n" + text
    if gap < 1 and preceding and (
        (preceding.endswith("-") and text[0].isalnum())
        or (text.startswith("-") and len(text) > 1 and text[1].isalnum() and preceding[-1].isalnum())
        or text[0] in ",.!?:;)]…"
    ):
        return text
    return " " + text


def export(rows, format="timestamped", raw=False, titles=None):
    if format == "plain":
        parts = []
        previous = None
        for row in rows:
            fragment = plain_fragment(row, previous, raw)
            if fragment:
                parts.append(fragment)
                previous = row
        return "".join(parts) + ("\n" if parts else "")

    lines = []
    last_slide = object()
    for index, row in enumerate(rows, 1):
        message = row["raw_text"] if raw else row["text"]
        if format == "jsonl":
            lines.append(json.dumps({**row, "text": message}, ensure_ascii=False))
            continue
        if row.get("speaker"):
            message = f"{row['speaker']}: {message}"
        if format == "srt":
            lines.append(f"{index}\n{stamp(row['start'], True)} --> {stamp(row['end'], True)}\n{message}\n")
        else:
            slide = row.get("slide")
            if format == "markdown" and titles is not None and slide != last_slide:
                title = titles.get(slide, "")
                lines.append(f"\n## Slide {slide}" + (f" — {title}" if title else "") if slide is not None
                             else "\n## Unassigned")
                last_slide = slide
            lines.append(f"[{stamp(row['start'])}] {message}" + ("\n" if format == "markdown" else ""))
    return "\n".join(lines) + ("\n" if lines else "")


class Session:
    def __init__(self, folder, metadata=None):
        self.folder = Path(folder)
        self._previous_text = {}
        if metadata is not None:
            name = datetime.now().strftime("%Y-%m-%d_%H%M%S")
            self.folder = self.folder.resolve() / f"{name}_{uuid4().hex[:6]}"
            self.folder.mkdir(parents=True)
            self.metadata = metadata
            self.save()
        else:
            self.metadata = json.loads(self.path("session.json").read_text(encoding="utf-8"))

    def path(self, name):
        return self.folder / name

    def save(self):
        atomic_json(self.path("session.json"), self.metadata)

    def begin_refinement(self):
        status = self.metadata.get("refinement_status")
        files = ("transcript_refined.jsonl", "transcript_refined.txt",
                 "slide_alignment.json", "refinement_review.json")
        if status == "complete" or (status is None and self.path(files[0]).exists()):
            raise ValueError("This session already contains a completed refinement pass.")
        previous = self.metadata.get("refinement_attempt")
        if any(self.path(name).exists() for name in files):
            archive = self.path(f"refinement_interrupted_{previous or uuid4().hex}")
            archive.mkdir(exist_ok=True)
            for name in files:
                path = self.path(name)
                if path.exists():
                    path.rename(archive / name)
        self._previous_text.pop(True, None)
        self.metadata.update(refinement_attempt=uuid4().hex, refinement_status="running")
        self.save()

    def add(self, row, refined=False):
        target = self.text_path(refined)
        timestamped = self.metadata.get("text_timestamps", True)
        if not timestamped and refined not in self._previous_text and target.exists():
            previous_rows = read_rows(self.path("transcript_refined.jsonl" if refined else "transcript_raw.jsonl"))
            self._previous_text[refined] = next((r for r in reversed(previous_rows) if r["text"].strip()), None)
        append(self.path("transcript_refined.jsonl" if refined else "transcript_raw.jsonl"), row)
        fragment = export([row]) if timestamped else plain_fragment(row, self._previous_text.get(refined))
        if fragment:
            with target.open("a", encoding="utf-8") as output:
                output.write(fragment)
            self._previous_text[refined] = row

    def text_path(self, refined=False):
        return self.path("transcript_refined.txt" if refined else "transcript.txt")

    def write_text(self, rows, refined=False):
        if not rows and not self.text_path(refined).exists():
            return
        text_format = "timestamped" if self.metadata.get("text_timestamps", True) else "plain"
        text = export(rows, text_format)
        self.text_path(refined).write_text(text.rstrip("\n") if text_format == "plain" else text, encoding="utf-8")
        self._previous_text[refined] = next((row for row in reversed(rows) if row["text"].strip()), None)
