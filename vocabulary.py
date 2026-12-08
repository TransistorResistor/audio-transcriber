import re
from bisect import bisect_left, bisect_right
from threading import RLock

from session import append, read_rows
from slides import Tracker


def load_hotwords(path):
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return []
    return [line for raw in lines if (line := raw.strip()) and not line.startswith("#")]


def replace_phrase(text, original, replacement):
    if not original.strip():
        return text
    return re.sub(r"(?<!\w)" + re.escape(original) + r"(?!\w)", lambda _: replacement,
                  text, flags=re.IGNORECASE)


class Context:
    def __init__(self, session, permanent, slides=(), enabled=True, budget=96):
        self.session = session
        self.permanent = permanent
        self.slides = list(slides)
        self.budget = budget
        self.bias = True
        self.replacements = True
        self.terms = []
        self.title = ""
        self.keywords = []
        self.default_hotwords = []
        self.recent = []
        self.rules = {}
        self.presentation = list(dict.fromkeys(w for s in self.slides for w in s["keywords"]))
        self.tracker = Tracker(self.slides, enabled)
        self.lock = RLock()
        self.captured = 0.0
        self.capture_only = False
        self.processed = 0.0
        self.level = 0.0

    def active(self, time):
        with self.lock:
            if not self.bias:
                return "", ""
            number, source = self.tracker.at(time)
            slide = self.tracker.slides.get(number, {})
            nearby = [w for i in (number - 1, number + 1)
                      for w in self.tracker.slides.get(i, {}).get("keywords", [])[:4]] if number is not None else []
            active, seen = [], set()
            budget = self.budget
            priority = ((self.title,), self.keywords, self.recent, self.terms, self.default_hotwords,
                        slide.get("keywords", [])[:8 if source == "inferred" else 16],
                        self.permanent.get("terms", []), nearby, self.presentation)
            for group in priority:
                for entry in group:
                    entry = entry.strip()
                    cost = max(1, (len(entry.encode("utf-8")) + 2) // 3) + 1
                    if entry and entry.casefold() not in seen and cost <= budget:
                        seen.add(entry.casefold())
                        active.append(entry)
                        budget -= cost
            prompt = ("The presentation discusses " + ", ".join(slide.get("keywords", [])[:5]) + "."
                      if slide.get("keywords") and source in ("manual", "spoken_reference") else "")
            return " ".join(active), prompt

    def apply(self, text):
        if self.replacements:
            for original, replacement in {**self.permanent.get("corrections", {}), **self.rules}.items():
                text = replace_phrase(text, original, replacement)
        return text

    def accept(self, row, refined=False):
        with self.lock:
            if not refined:
                event = self.tracker.observe(row)
                if event:
                    append(self.session.path("slide_events.jsonl"), event)
            row["slide"], row["slide_source"] = self.tracker.at(row["start"])
            row["text"] = self.apply(row["raw_text"])


def apply_edit(row, event, exact=True):
    original, replacement = event["original"], event["replacement"]
    index = event.get("position")
    text = row["text"]
    if exact and index is not None and text[index:index + len(original)] == original:
        return text[:index] + replacement + text[index + len(original):]
    if row["raw_text"] == event.get("segment_raw") and event.get("before") is not None:
        before = event["before"]
        if exact and index is not None and before[index:index + len(original)] == original:
            return before[:index] + replacement + before[index + len(original):]
    if not exact:
        matches = list(re.finditer(r"(?<!\w)" + re.escape(original) + r"(?!\w)", text, re.I))
        if len(matches) == 1:
            match = matches[0]
            return text[:match.start()] + replacement + text[match.end():]
    return None


def correction_time(row, index, length):
    """Map a selected substring to word timestamps when the visible text matches."""
    words = row.get("words", [])
    joined = "".join(word["text"] for word in words)
    if joined.strip() != row["text"] or not words:
        return row["start"], row["end"]
    position = len(joined) - len(joined.lstrip())
    low, high = index + position, index + position + length
    position = 0
    selected = []
    for word in words:
        end = position + len(word["text"])
        if end > low and position < high:
            selected.append(word)
        position = end
    return (selected[0]["start"], selected[-1]["end"]) if selected else (row["start"], row["end"])


def corrected_rows(session, refined=False):
    rows = read_rows(session.path("transcript_refined.jsonl" if refined else "transcript_raw.jsonl"))
    ids = [row["id"] for row in rows]
    by_id = dict(zip(ids, rows))
    for event in read_rows(session.path("corrections.jsonl")):
        if bool(event.get("refined")) != refined:
            continue
        if refined and event.get("refinement_attempt") != session.metadata.get("refinement_attempt"):
            continue
        segment_id = event["segment_id"]
        row = by_id.get(segment_id)
        if row is not None:
            if event["selected"]:
                row["text"] = apply_edit(row, event) or row["text"]
            if event["earlier"]:
                position = event["position"]
                row["text"] = replace_phrase(row["text"][:position], event["original"],
                                             event["replacement"]) + row["text"][position:]
        if event["earlier"]:
            for row in rows[:bisect_left(ids, segment_id)]:
                row["text"] = replace_phrase(row["text"], event["original"], event["replacement"])
        if event["automatic_replacement"]:
            for row in rows[bisect_right(ids, segment_id):bisect_right(ids, event.get("queued_until", 0))]:
                row["text"] = replace_phrase(row["text"], event["original"], event["replacement"])
    return rows
