import json
from contextlib import nullcontext
from enum import Flag, IntFlag
from queue import Queue
from threading import Event
from types import SimpleNamespace

import av
import numpy as np
import pytest
import soundfile as sf

from live import live_batches, ready_batches, retiring_segments, stable_segments
from media import RATE, chunks, media_info, pause_boundary
from session import Session, append, export, read_rows
from slides import Tracker, pdf_slides
from transcription import Engine, Settings, local_model_path
from vocabulary import Context, apply_edit, correction_time, replace_phrase


@pytest.mark.parametrize("kind", [Flag, IntFlag, int])
def test_media_info_prioritises_default_audio(monkeypatch, kind):
    flags = int if kind is int else kind("Disposition", {"default": 1, "dub": 2})
    streams = [SimpleNamespace(index=i, disposition=flags(value), metadata={},
                               codec_context=SimpleNamespace(name="aac"))
               for i, value in enumerate([2, 0, 3])]
    container = SimpleNamespace(streams=SimpleNamespace(audio=streams), duration=None)
    monkeypatch.setattr(av, "open", lambda path: nullcontext(container))
    assert media_info("example.mp4")[0] == [(2, "aac"), (0, "aac"), (1, "aac")]


def test_requested_language_is_passed_to_the_model(tmp_path):
    for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
        (tmp_path / name).write_text("placeholder", encoding="utf-8")
    calls = []
    engine = Engine()
    engine.key = (str(tmp_path.resolve()), "cpu", "int8")
    engine.model = SimpleNamespace(
        supported_languages=["en", "es"],
        hf_tokenizer=SimpleNamespace(token_to_id=lambda token: {"<|es|>": 1}.get(token)),
        transcribe=lambda audio, **options: (calls.append(options) or [], None),
    )
    list(engine.transcribe(np.zeros(RATE), 0, Settings(model=str(tmp_path))))
    list(engine.transcribe(np.zeros(RATE), 0, Settings(model=str(tmp_path), language="es")))
    assert [call["language"] for call in calls] == ["en", "es"]
    assert all(call["task"] == "transcribe" for call in calls)
    with pytest.raises(ValueError, match="does not support language 'fr'"):
        list(engine.transcribe(np.zeros(RATE), 0, Settings(model=str(tmp_path), language="fr")))


def test_local_model_requires_local_tokenizer(tmp_path):
    model = tmp_path / "model.bin"
    for name in ("model.bin", "config.json", "vocabulary.json"):
        (tmp_path / name).write_text("placeholder", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing: tokenizer.json"):
        Engine().load(Settings(model=str(model)))
    with pytest.raises(ValueError, match="Local model folder does not exist"):
        Engine().load(Settings(model=str(tmp_path / "publisher" / "remote-model")))
    (tmp_path / "tokenizer.json").write_text("placeholder", encoding="utf-8")
    assert local_model_path(model) == tmp_path.resolve()


def row(text, start=0, end=1):
    return {"start": start, "end": end, "raw_text": text, "text": text}


def test_slide_references_and_offset(tmp_path):
    import pymupdf

    source = tmp_path / "deck.pdf"
    with pymupdf.open() as doc:
        for name in ("Introduction", "Signal Processing", "Doppler Distribution"):
            doc.new_page().insert_text((60, 60), name)
        doc.save(source)
    slides = pdf_slides(source, offset=10)
    tracker = Tracker(slides)
    assert tracker.observe(row("As we saw on slide eleven", 0)) is None
    assert tracker.observe(row("We’re on slide", 1)) is None
    assert tracker.observe(row("twelve now", 2))["new_slide"] == 12
    assert tracker.observe(row("Next slide please", 3))["new_slide"] == 13
    assert tracker.observe(row("Going back to slide eleven", 4))["new_slide"] == 11
    assert tracker.observe(row("Moving to slide ninety-nine", 5)) is None
    assert tracker.observe(row("On the next slide we'll see", 6)) is None


def test_vocabulary_and_replacements(tmp_path):
    session = Session(tmp_path, {})
    context = Context(session, {"terms": ["cfar", "Doppler"], "corrections": {"sea far": "CFAR"}})
    context.terms = ["CFAR", "phased array"]
    hotwords, _ = context.active(0)
    assert hotwords == "CFAR phased array Doppler"
    assert replace_phrase("Sea Far, sea faring and overseas", "sea far", "CFAR") == "CFAR, sea faring and overseas"
    context.replacements = False
    assert context.apply("sea far") == "sea far"


def test_lexical_tracker_requires_repeated_evidence():
    tracker = Tracker([
        {"slide_number": 1, "text": "phased arrays beamforming antennas"},
        {"slide_number": 2, "text": "Doppler velocities spectra coherent integration"},
    ])
    assert tracker.observe(row("phased arrays and antennas", 0)) is None
    assert tracker.observe(row("beamforming with antennas", 2))["new_slide"] == 1
    assert tracker.observe(row("Doppler velocities", 30)) is None
    assert tracker.observe(row("coherent integration spectra", 32))["new_slide"] == 2


def test_correction_persistence(tmp_path):
    session = Session(tmp_path, {"status": "complete"})
    original = {**row("sea far, then sea far"), "id": 1}
    session.add(original)
    event = {"position": 14, "original": "sea far", "replacement": "CFAR"}
    append(session.path("corrections.jsonl"), event)
    reopened = Session(session.folder)
    raw, = read_rows(reopened.path("transcript_raw.jsonl"))
    saved, = read_rows(reopened.path("corrections.jsonl"))
    assert raw["text"] == "sea far, then sea far"
    assert apply_edit(raw, saved) == "sea far, then CFAR"
    assert apply_edit(raw, saved, exact=False) is None
    assert json.loads(export([raw], "jsonl"))["id"] == 1
    assert "00:00:00,000 --> 00:00:01,000" in export([raw], "srt")


def test_correction_uses_word_times():
    segment = {**row("a phased array", 0, 2), "words": [
        {"start": 0, "end": 0.2, "text": " a"},
        {"start": 0.4, "end": 0.8, "text": " phased"},
        {"start": 1.0, "end": 1.4, "text": " array"},
    ]}
    assert correction_time(segment, 2, len("phased array")) == (0.4, 1.4)


def test_optional_plain_text_output_keeps_structured_timing(tmp_path):
    session = Session(tmp_path, {"text_timestamps": False})
    rows = [
        row("Any kind of one", 0, 1),
        row("-dimensional data set", 1, 2),
        row("is a string of real numbers.", 2, 4),
        row("Now consider a polynomial.", 8, 10),
    ]
    for segment in rows:
        session.add(segment)
    expected = "Any kind of one-dimensional data set is a string of real numbers.\n\nNow consider a polynomial."
    assert session.text_path().read_text(encoding="utf-8") == expected
    assert export(rows, "plain") == expected + "\n"
    assert read_rows(session.path("transcript_raw.jsonl"))[-1]["start"] == 8

    session.write_text(rows[:3], refined=True)
    session.add(rows[-1], refined=True)
    assert session.text_path(refined=True).read_text(encoding="utf-8") == expected

    session.metadata["text_timestamps"] = True
    session.write_text(rows)
    assert "[00:00:08] Now consider a polynomial." in session.text_path().read_text(encoding="utf-8")


def test_live_overlap_and_drain():
    current = {**row("old new", 0, 2), "words": [
        {"start": 0, "end": 1, "text": " old"},
        {"start": 1, "end": 2, "text": " new"},
    ]}
    confirmed, provisional = stable_segments([], [current], 1, 1.2)
    assert not confirmed and provisional[0]["text"] == "new"
    confirmed, provisional = stable_segments([], [current], 1, 1.2, final=True)
    assert confirmed[0]["start"] == 1 and confirmed[0]["text"] == "new"
    assert not provisional


def test_file_pauses_preserve_samples_and_offsets(tmp_path):
    samples = np.full(11 * RATE, 0.25, dtype=np.float32)
    for t in (4, 8):
        samples[t * RATE:t * RATE + RATE // 2] = 0.0078125
    path = tmp_path / "speech.flac"
    sf.write(path, samples, RATE, subtype="PCM_16")
    blocks = list(chunks(path, 0, 5))
    assert 4 < blocks[1][0] < 4.5
    assert 8 < blocks[2][0] < 8.5
    offset = 0
    for start, audio in blocks:
        assert start == offset / RATE
        assert len(audio) <= 5 * RATE
        offset += len(audio)
    np.testing.assert_array_equal(np.concatenate([a for _, a in blocks]), samples)


def test_pause_boundary_ignores_brief_dips_and_adjusts_overlap():
    samples = np.full(6 * RATE, 0.25, dtype=np.float32)
    samples[5 * RATE:5 * RATE + RATE // 10] = 0
    assert pause_boundary(samples, RATE) == len(samples)
    assert pause_boundary(samples, RATE, near_start=True) == 0
    samples[RATE // 2:RATE] = 0
    assert RATE // 2 < pause_boundary(samples, RATE, near_start=True) < RATE
    assert pause_boundary(np.zeros_like(samples), RATE) == len(samples)


def test_live_pause_carries_audio_through_stop(tmp_path):
    queue, stop = Queue(), Event()
    samples = np.full(48 * RATE, 0.25, dtype=np.float32)
    for t in (23, 46):
        samples[t * RATE:t * RATE + RATE // 2] = 0
    for t in range(0, 48, 2):
        path = tmp_path / f"{t}.flac"
        sf.write(path, samples[t * RATE:(t + 2) * RATE], RATE, subtype="PCM_16")
        queue.put((t, path))
    batches = live_batches(queue, 12, stop)
    first = next(batches)
    assert 23 < len(first[1]) / RATE < 23.5
    stop.set()
    queue.put(None)
    blocks = [first, *batches]
    assert len(blocks[-1][1]) <= 2 * RATE
    offset = 0
    for start, audio in blocks:
        assert start == pytest.approx(offset / RATE)
        assert len(audio) <= 24 * RATE
        offset += len(audio)
    np.testing.assert_array_equal(np.concatenate([a for _, a in blocks]), samples)


def test_live_batches_wait_only_for_first_block_and_preserve_tail():
    queue = Queue()
    queue.put("live")
    batches = ready_batches(queue, limit=3)
    assert next(batches) == ["live"]
    for block in (0, 1, 2, 3, "partial", None):
        queue.put(block)
    assert list(batches) == [[0, 1, 2], [3, "partial"]]


def test_catchup_preserves_provisional_words_outside_the_new_window():
    previous = {**row("one two three", 0, 3), "words": [
        {"start": 0, "end": 1, "text": " one"},
        {"start": 1, "end": 2, "text": " two"},
        {"start": 2, "end": 3, "text": " three"},
    ]}
    retired, = retiring_segments([previous], 2)
    confirmed, _ = stable_segments([previous], [previous], retired["end"], 4)
    assert retired["text"] == "one two"
    assert [r["text"] for r in confirmed] == ["three"]


def test_live_worker_decodes_every_sample_of_an_oversized_batch(tmp_path, monkeypatch):
    import worker

    session = Session(tmp_path, {})
    context = Context(session, {})
    job = worker.Job(None, context, Settings(), None, None, 0, live=True, window=12, refresh=2)
    samples = np.arange(28 * RATE, dtype=np.float32)
    blocks = [(0, samples[:2 * RATE]), (2, samples[2 * RATE:26 * RATE]), (26, samples[26 * RATE:])]
    def capture(*args):
        yield from blocks

    monkeypatch.setattr(worker, "recording", capture)
    decoded = []
    monkeypatch.setattr(job, "inference", lambda audio, start: decoded.append((start, audio)) or [])
    job.live_pass()
    assert [start for start, _ in decoded] == [0, 0, 16]
    np.testing.assert_array_equal(decoded[1][1], samples[:26 * RATE])
    np.testing.assert_array_equal(decoded[2][1], samples[16 * RATE:])
    assert context.processed == 28


def test_live_overlap_uses_word_timings_even_when_export_is_disabled(tmp_path, monkeypatch):
    import worker

    session = Session(tmp_path, {})
    context = Context(session, {})
    first, overlap = row("one", 0, 1), row("one two", 0, 3)
    first["words"] = [{"text": " one", "start": 0, "end": 1}]
    overlap["words"] = [*first["words"], {"text": " two", "start": 1, "end": 3}]
    decoded = iter([first, overlap])

    def transcribe(audio, start, settings, hotwords, prompt):
        assert settings.words
        return [next(decoded)]

    job = worker.Job(SimpleNamespace(transcribe=transcribe), context, Settings(words=False),
                     None, None, 0, live=True, window=2, refresh=2)
    monkeypatch.setattr(worker, "recording", lambda *args: iter_capture())

    def iter_capture():
        yield 0, np.zeros(2 * RATE)
        yield 2, np.zeros(2 * RATE)

    job.live_pass()
    rows = read_rows(session.path("transcript_raw.jsonl"))
    assert [r["text"] for r in rows] == ["one", "two"]
    assert all(r["words"] == [] for r in rows)


def test_refinement_replays_relative_slide_reference_once(tmp_path, monkeypatch):
    import worker

    session = Session(tmp_path, {})
    context = Context(session, {}, [{"slide_number": n, "text": "", "keywords": []} for n in (1, 2, 3)])
    context.tracker.select(0, 1, "manual")
    initial = row("Next slide please", 2, 3)
    context.tracker.observe(initial)
    assert context.tracker.at(3)[0] == 2
    job = worker.Job(None, context, Settings(), None, None, 0,
                     refined={"initial": [initial], "corrections": []})
    monkeypatch.setattr(worker, "chunks", lambda *args: iter(()))
    job.file()
    assert context.tracker.at(3)[0] == 2


def test_interrupted_refinement_archives_partial_results(tmp_path):
    session = Session(tmp_path, {"text_timestamps": False})
    session.begin_refinement()
    attempt = session.metadata["refinement_attempt"]
    session.add(row("partial"), refined=True)
    session.metadata["refinement_status"] = "cancelled"
    session.save()
    session.begin_refinement()
    assert session.metadata["refinement_attempt"] != attempt
    assert session.path(f"refinement_interrupted_{attempt}/transcript_refined.txt").read_text() == "partial"
    session.add(row("retry"), refined=True)
    assert session.text_path(True).read_text() == "retry"
    assert len(read_rows(session.path("transcript_refined.jsonl"))) == 1


def test_live_inference_failure_leaves_capture_running(tmp_path, monkeypatch):
    import worker

    context = Context(Session(tmp_path, {}), {})
    job = worker.Job(None, context, Settings(), None, None, 0, live=True)

    def record(path, device, stop, refresh, update, batch_limit, skip_spool, degraded):
        yield 0, np.zeros(2 * RATE)
        assert skip_spool.is_set()
        assert context.capture_only
        assert not stop.is_set()

    def fail(*args):
        raise ValueError("model failure")

    monkeypatch.setattr(worker, "recording", record)
    monkeypatch.setattr(job, "inference", fail)
    with pytest.raises(RuntimeError, match="model failure"):
        job.live_pass()


def test_live_catchup_changes_vocabulary_at_known_slide_boundaries(tmp_path):
    import worker

    slides = [
        {"slide_number": 1, "text": "sampling", "keywords": ["sampling"]},
        {"slide_number": 2, "text": "spectrum", "keywords": ["spectrum"]},
    ]
    context = Context(Session(tmp_path, {}), {}, slides)
    context.tracker.select(0, 1, "manual")
    context.tracker.select(4, 2, "manual")
    calls = []

    def transcribe(audio, start, settings, hotwords, prompt):
        calls.append((start, len(audio), prompt))
        return []

    job = worker.Job(SimpleNamespace(transcribe=transcribe), context, Settings(), None, None, 0, live=True)
    list(job.live_inference(np.zeros(8 * RATE), 0, 2, 8))
    assert [(start, count) for start, count, _ in calls] == [(0, 4 * RATE), (4, 4 * RATE)]
    assert calls[0][2].endswith("sampling.")
    assert calls[1][2].endswith("spectrum.")


@pytest.mark.parametrize("suffix,codec", [("mp3", "libmp3lame"), ("mp4", "aac"), ("flac", "flac")])
def test_decode_formats_in_bounded_chunks(tmp_path, suffix, codec):
    path = tmp_path / f"speech.{suffix}"
    samples = np.sin(np.arange(RATE * 2, dtype=np.float32) / 4) * 0.15
    if suffix == "flac":
        sf.write(path, samples, RATE, subtype="PCM_16")
        decoded, rate = sf.read(path, dtype="float32")
        assert rate == RATE
        np.testing.assert_allclose(decoded, samples, atol=1/32768)
    else:
        with av.open(str(path), "w") as destination:
            video = destination.add_stream("mpeg4", rate=25) if suffix == "mp4" else None
            if video:
                video.width = video.height = 32
            stream = destination.add_stream(codec, rate=RATE)
            stream.layout = "mono"
            if video:
                image = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), dtype=np.uint8), format="rgb24")
                for packet in [*video.encode(image), *video.encode(None)]:
                    destination.mux(packet)
            frame = av.AudioFrame.from_ndarray(samples[None, :], format="fltp", layout="mono")
            frame.sample_rate = RATE
            for packet in stream.encode(frame):
                destination.mux(packet)
            for packet in stream.encode(None):
                destination.mux(packet)
    streams, duration = media_info(path)
    blocks = list(chunks(path, streams[0][0], 0.5))
    assert 1.9 < duration < 2.2
    assert all(len(samples) <= RATE // 2 for _, samples in blocks)
    assert blocks[0][0] == pytest.approx(0, abs=0.1)
    assert sum(len(samples) for _, samples in blocks) >= RATE * 1.9
    assert blocks[-1][0] >= 1.5


def test_playback_seeks_within_selected_track(tmp_path):
    from playback import pcm_blocks, RATE as playback_rate

    path = tmp_path / "tracks.mka"
    with av.open(str(path), "w") as container:
        tracks = [container.add_stream("pcm_s16le", rate=playback_rate) for _ in range(2)]
        for track in tracks:
            track.layout = "mono"
        for second in range(2):
            for index, track in enumerate(tracks):
                level = (second + 1) * (1 if index else -1) * 1000
                samples = np.full((1, playback_rate), level, dtype=np.int16)
                frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
                frame.sample_rate = playback_rate
                frame.pts = second * playback_rate
                for packet in track.encode(frame):
                    container.mux(packet)
    for index, sign in ((0, -1), (1, 1)):
        data = b"".join(pcm_blocks(path, index, 1250))
        samples = np.frombuffer(data, dtype="<i2").reshape(-1, 2)
        assert len(samples) == pytest.approx(playback_rate * 0.75, abs=50)
        assert np.all(samples * sign > 1000)
