from bisect import bisect_right
from dataclasses import replace
from threading import Event
from time import monotonic

import numpy as np
import soundfile as sf

from conversion import prepare_model
from live import recording, retiring_segments, stable_segments
from media import chunks, pause_boundary, RATE
from session import atomic_json
from slides import Tracker
from vocabulary import apply_edit, replace_phrase


class Job:
    """Framework-independent transcription work. The caller owns the thread."""
    def __init__(self, engine, context, settings, source, stream, duration, live=False,
                 refined=None, window=12, refresh=2, copy_audio=False, notify=None):
        self.notify = notify or (lambda *args: None)
        self.engine, self.context, self.settings = engine, context, settings
        self.decode_settings = replace(settings, words=True) if live else settings
        self.source, self.stream, self.duration = source, stream, duration
        self.live, self.refined = live, refined
        self.window, self.refresh, self.copy_audio = window, refresh, copy_audio
        self.stop = Event()
        self.count = 0
        self.preparing = True
        self.prepare_started = monotonic()
        self.stage = "Preparing Whisper model"

    def set_stage(self, stage):
        self.stage = stage

    def preparation_status(self):
        elapsed = int(monotonic() - self.prepare_started)
        stage = "Cancelling" if self.stop.is_set() else self.stage
        suffix = " · Recording has not started" if self.live else ""
        return f"{stage} · {elapsed // 60}:{elapsed % 60:02d}{suffix}"

    def inference(self, samples, start):
        hotwords, prompt = self.context.active(start + min(len(samples) / RATE / 2, 3))
        if self.settings.language != "en":
            prompt = ""
        return self.engine.transcribe(samples, start, self.decode_settings, hotwords, prompt)

    def emit_row(self, row):
        with self.context.lock:
            self.count += 1
            row.update(id=self.count, confirmed=True)
            if self.live and not self.settings.words:
                row["words"] = []
            self.context.accept(row, self.refined is not None)
            if self.refined is not None:
                for event in self.refined["corrections"]:
                    key = event["event_id"]
                    if event.get("earlier") and row["end"] <= event["start"]:
                        row["text"] = replace_phrase(row["text"], event["original"], event["replacement"])
                    if key in self.transferred or not event.get("selected", True):
                        continue
                    if event["start"] < row["end"] and row["start"] < event["end"]:
                        updated = apply_edit(row, event, exact=False)
                        if updated is not None:
                            row["text"] = updated
                            self.transferred.add(key)
            self.context.session.add(row, self.refined is not None)
        self.notify("segment", row)

    def file(self):
        if self.refined is not None:
            with self.context.lock:
                tracker = Tracker(self.context.slides, self.context.tracker.enabled)
                if tracker.enabled:
                    tracker.events = [e for e in self.context.tracker.events if e["source"] == "manual"]
                    for row in self.refined["initial"]:
                        tracker.observe(row)
                else:
                    tracker.events = list(self.context.tracker.events)
                self.context.tracker = tracker
            atomic_json(self.context.session.path("slide_alignment.json"), tracker.events)
        clock = monotonic()
        copy = None
        copy_position = 0
        try:
            if self.copy_audio:
                copy = sf.SoundFile(self.context.session.path("audio.flac"), mode="w",
                                    samplerate=RATE, channels=1, subtype="PCM_16")
            with self.context.lock:
                boundaries = [e["timestamp"] for e in self.context.tracker.events] if self.refined is not None else []
            for start, samples in chunks(self.source, self.stream, self.window):
                if self.stop.is_set():
                    break
                if copy:
                    first = round(start * RATE)
                    while copy_position < first:
                        count = min(RATE, first - copy_position)
                        copy.write(np.zeros(count, dtype=np.float32))
                        copy_position += count
                    remaining = samples[max(0, copy_position - first):]
                    copy.write(remaining)
                    copy_position += len(remaining)
                    copy.flush()
                end = start + len(samples) / RATE
                cuts = [round((t - start) * RATE) for t in
                        boundaries[bisect_right(boundaries, start):bisect_right(boundaries, end)]
                        if start + 0.5 < t < end - 0.5]
                for left, right in zip([0, *cuts], [*cuts, len(samples)]):
                    for row in self.inference(samples[left:right], start + left / RATE):
                        if self.stop.is_set():
                            return
                        self.emit_row(row)
                self.context.processed = end
                self.notify("progress", end, monotonic() - clock)
        finally:
            if copy:
                copy.close()

    def capture_progress(self, duration, level):
        self.context.captured, self.context.level = duration, level

    def live_inference(self, audio, window_start, start, end):
        with self.context.lock:
            cuts = sorted({round((event["timestamp"] - window_start) * RATE)
                           for event in self.context.tracker.events
                           if start + 0.5 < event["timestamp"] < end - 0.5})
        for left, right in zip([0, *cuts], [*cuts, len(audio)]):
            yield from self.inference(audio[left:right], window_start + left / RATE)

    def live_pass(self):
        from contextlib import closing

        audio = np.empty(0, dtype=np.float32)
        previous = []
        confirmed_until = -1.0
        inference_error = None
        skip_spool = Event()
        path = self.context.session.path("audio.flac")
        block_size = round(self.refresh * RATE)
        # Leave room for context at the start of a 30-second Whisper window.
        batch_limit = max(1, 24 * RATE // block_size)
        with closing(recording(path, self.stream, self.stop, self.refresh,
                               self.capture_progress, batch_limit, skip_spool,
                               self.mark_capture_only)) as blocks:
            try:
                for start, samples in blocks:
                    if inference_error is not None:
                        continue
                    end = start + len(samples) / RATE
                    overlap = (min(self.window, 6) if len(samples) > block_size else
                               max(0, self.window - len(samples) / RATE))
                    keep = min(len(audio), round(overlap * RATE))
                    # Move the left edge within previously decoded context only.
                    # New audio goes to inference immediately, even mid-sentence.
                    if 2 * RATE <= keep < len(audio):
                        keep -= pause_boundary(audio[-keep:], min(keep // 3, 2 * RATE), near_start=True)
                    window_start = start - keep / RATE
                    audio = np.concatenate((audio[len(audio) - keep:], samples))
                    try:
                        current = list(self.live_inference(audio, window_start, start, end)
                                       if len(samples) > block_size else self.inference(audio, window_start))
                    except Exception as exc:
                        inference_error = exc
                        skip_spool.set()
                        self.mark_capture_only()
                        continue
                    for row in retiring_segments(previous, window_start):
                        self.emit_row(row)
                        confirmed_until = max(confirmed_until, row["end"])
                    stable, previous = stable_segments(previous, current, confirmed_until,
                                                        end - min(self.refresh * 1.5, self.window / 2))
                    for row in stable:
                        self.emit_row(row)
                        confirmed_until = row["end"]
                    self.context.processed = end
                    self.notify("provisional", " ".join(row["text"] for row in previous))
            finally:
                for row in previous:
                    self.emit_row(row)
                self.notify("provisional", "")
        if inference_error is not None:
            raise RuntimeError(f"Live transcription stopped early. The recording was saved. {inference_error}") from inference_error

    def mark_capture_only(self):
        self.context.capture_only = True

    def run(self):
        self.transferred = set()
        try:
            model = prepare_model(self.settings.model, self.stop, self.set_stage)
            if self.stop.is_set():
                self.notify("result", "cancelled", "")
                return
            self.decode_settings = replace(self.decode_settings, model=str(model))
            self.preparing = False
            if self.live:
                self.live_pass()
            else:
                self.file()
            status = "cancelled" if self.stop.is_set() and not self.live else "complete"
            if self.refined is not None:
                pending = [e for e in self.refined["corrections"]
                           if e.get("selected", True) and e["event_id"] not in self.transferred]
                atomic_json(self.context.session.path("refinement_review.json"), pending)
            self.notify("result", status, "")
        except Exception as exc:
            advice = " Check CUDA 12/cuDNN 9 DLLs and GPU memory, or select CPU." if not self.preparing and self.settings.device == "cuda" else ""
            self.notify("result", "error", f"{type(exc).__name__}: {exc}{advice}")
