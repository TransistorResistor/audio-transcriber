import math
import re
from collections import Counter

WORD = re.compile(r"[A-Za-z][A-Za-z0-9-]+")
STOP = set("the and for with from this that these those have will were are can use our your into their how using which about slide to of in on as at be or is it by we an no so if up".split())
UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
NUMBERS = {word: i for i, word in enumerate(UNITS)}
for tens, name in enumerate(TENS, 2):
    NUMBERS[name] = tens * 10
    for unit, word in enumerate(UNITS[1:10], 1):
        NUMBERS[f"{name} {word}"] = tens * 10 + unit
NUMBER = r"\d+|" + "|".join(sorted(NUMBERS, key=len, reverse=True)).replace(" ", "[ -]")
REFERENCE = re.compile(
    r"\b(?:(?:we(?:'re| are) (?:now )?on|moving (?:on )?to|going (?:back )?to|back to|let's (?:go to|look at)) "
    r"(?:the )?slide (?P<number>" + NUMBER + r")\b|next slide please\b|(?:advance to|go to) the next slide\b)", re.I
)


def terms(text):
    return [w.lower() for w in WORD.findall(text) if w.lower() not in STOP]


def pdf_slides(path, offset=0, ocr=False):
    import pymupdf

    result = []
    with pymupdf.open(path) as doc:
        if not doc.is_pdf or not len(doc):
            raise ValueError("Select a PDF with at least one page.")
        for page in doc:
            text = page.get_text().strip()
            needs_ocr = len(text) < 20
            if needs_ocr and ocr:
                text = page.get_text(textpage=page.get_textpage_ocr(dpi=150, full=True)).strip()
            title = next(iter(text.splitlines()), f"Page {page.number + 1}")
            words = [w for w in WORD.findall(text) if w.lower() not in STOP]
            counts = Counter(w.casefold() for w in words)
            ordered = sorted(words, key=lambda w: (not w.isupper(), "-" not in w, -counts[w.casefold()]))
            phrases = Counter()
            for line in text.splitlines():
                line_words = WORD.findall(line)
                phrases.update(" ".join((a, b)).lower() for a, b in zip(line_words, line_words[1:])
                               if a.lower() not in STOP and b.lower() not in STOP)
            repeated = [phrase for phrase, count in phrases.most_common(6) if count > 1]
            heading_words = WORD.findall(title)
            heading_phrase = [title] if 2 <= len(heading_words) <= 5 and text else []
            keywords = []
            seen = set()
            for word in heading_phrase + heading_words + repeated + ordered:
                key = word.casefold()
                if key not in seen and key not in STOP:
                    seen.add(key)
                    keywords.append(word)
            result.append({"slide_number": page.number + 1 + offset, "pdf_page": page.number + 1,
                           "title": title, "text": text, "keywords": keywords[:24],
                           "needs_ocr": needs_ocr and not ocr})
    return result


class Tracker:
    def __init__(self, slides, enabled=True):
        self.slides = {s["slide_number"]: s for s in slides}
        self.enabled = enabled
        self.events = []
        self.recent = []
        self.candidate = None
        self.votes = 0
        docs = {n: Counter(terms(s["text"])) for n, s in self.slides.items()}
        frequency = Counter(word for doc in docs.values() for word in doc)
        self.idf = {w: math.log((1 + len(docs)) / (1 + count)) + 1 for w, count in frequency.items()}
        self.vectors = {n: self.vector(doc) for n, doc in docs.items()}

    def vector(self, counts):
        weights = {w: (1 + math.log(count)) * self.idf[w] for w, count in counts.items() if w in self.idf}
        norm = math.sqrt(sum(v * v for v in weights.values())) or 1
        return {w: v / norm for w, v in weights.items()}

    def at(self, time):
        event = next((e for e in reversed(self.events) if e["timestamp"] <= time), None)
        return (event["new_slide"], event["source"]) if event else (None, "unknown")

    def select(self, time, slide, source, reference=""):
        previous, previous_source = self.at(time)
        if (previous, previous_source) == (slide, source):
            return None
        event = {"timestamp": time, "previous_slide": previous, "new_slide": slide,
                 "source": source, "reference_text": reference}
        self.events.append(event)
        self.events.sort(key=lambda e: e["timestamp"])
        self.candidate, self.votes = None, 0
        return event

    def observe(self, row):
        if not self.slides or not self.enabled:
            return None
        start = row["start"]
        current, source = self.at(start)
        self.recent = [(t, s) for t, s in self.recent if t >= start - 25]
        prefix = " ".join(s for _, s in self.recent[-3:])
        self.recent.append((start, row["raw_text"]))
        combined = (prefix + " " + row["raw_text"]).lower().replace("’", "'")
        for match in reversed(list(REFERENCE.finditer(combined))):
            if match.end() <= len(prefix):
                break
            before = combined[max(0, match.start() - 35):match.start()].rsplit("slide ", 1)[-1]
            if re.search(r"\b(?:when|if|before|after|as we saw)\b[^.!?]*$", before):
                continue
            number = match["number"]
            slide = (int(number) if number.isdigit() else NUMBERS[number.replace("-", " ")]) if number else (
                current + 1 if current is not None else min(self.slides)
            )
            if slide in self.slides:
                return self.select(start, slide, "spoken_reference", match[0])
        event = next((e for e in reversed(self.events) if e["timestamp"] <= start), None)
        if event and source in ("manual", "spoken_reference") and start - event["timestamp"] < 25:
            return None
        query = self.vector(Counter(terms(" ".join(s for _, s in self.recent))))
        scores = {n: sum(v * doc.get(w, 0) for w, v in query.items())
                  for n, doc in self.vectors.items()}
        best = max(scores, key=lambda n: scores[n] + (0.025 if current is not None and n in (current, current + 1) else 0))
        runner_up = max((score for n, score in scores.items() if n != best), default=0)
        target = best if scores[best] >= 0.32 and scores[best] - runner_up >= 0.07 else None
        self.votes = self.votes + 1 if target == self.candidate else 1
        self.candidate = target
        if self.votes >= (2 if target is not None else 4) and target != current:
            return self.select(start, target, "inferred" if target is not None else "unknown")
        return None
