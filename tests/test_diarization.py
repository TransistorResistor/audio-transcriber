import json
from types import SimpleNamespace

import numpy as np

from diarization import labelled_rows, model_inputs, suggested_names
from session import export


def test_labels_split_words_and_preserve_corrections():
    turns = [{"speaker": "Speaker 1", "start": 0, "end": 1},
             {"speaker": "Speaker 2", "start": 1, "end": 3}]
    row = {"id": 42, "start": 0, "end": 3, "raw_text": "Hello world", "text": "Hello world",
           "words": [{"start": 0, "end": 1, "text": " Hello"},
                     {"start": 1, "end": 3, "text": " world"}]}
    labels = labelled_rows([row], turns)
    assert [r["speaker"] for r in labels] == ["Speaker 1", "Speaker 2"]
    assert all(r["source_segment_id"] == 42 for r in labels)
    assert export(labels, "plain") == "Speaker 1: Hello\n\nSpeaker 2: world\n"
    for fmt in ("srt", "markdown", "timestamped"):
        assert "Speaker 2: world" in export(labels, fmt)
    assert json.loads(export(labels, "jsonl").splitlines()[0])["speaker"] == "Speaker 1"
    assert "speaker" not in row
    edited, = labelled_rows([{**row, "text": "Hello everyone"}], turns)
    assert (edited["speaker"], edited["text"]) == ("Speaker 2", "Hello everyone")
    unknown, = labelled_rows([{**row, "words": []}], [])
    assert unknown["speaker"] == "Unknown"


def test_model_chunks_preserve_lookahead_and_flush_last_block():
    class Processor:
        num_samples_first_audio_chunk = 8
        num_samples_per_audio_chunk = 9
        num_mel_frames_per_step = 5
        feature_extractor = SimpleNamespace(hop_length=1)

        def audio_chunk_start(self, step):
            return step - 1

        def __call__(self, samples, **kwargs):
            return samples.tolist(), kwargs

    chunks = list(model_inputs(Processor(), [np.arange(3), np.arange(3, 20)]))
    assert [samples for samples, _ in chunks] == [
        list(range(8)), list(range(4, 13)), list(range(9, 18)), list(range(14, 20))]
    assert chunks[0][1]["is_first_audio_chunk"]
    assert chunks[-1][1]["is_last_audio_chunk"]
    assert "is_streaming" not in next(model_inputs(Processor(), [np.arange(5)]))[1]


def test_speaker_suggestions_require_confirmation_and_preserve_ids():
    turns = [{"speaker": "Speaker 1", "start": 0, "end": 10}]
    row = {"id": 1, "start": 1, "end": 3, "text": "Hi, I’m Chris.", "raw_text": "Hi, I’m Chris."}
    original = labelled_rows([row], turns)
    assert suggested_names(original) == {"Speaker 1": "Chris"}
    assert original[0]["speaker"] == "Speaker 1"
    named = labelled_rows([row], turns, {"Speaker 1": "Chris Lee"})
    assert json.loads(export(named, "jsonl"))["speaker_id"] == "Speaker 1"
    for fmt in ("timestamped", "plain", "markdown", "srt"):
        assert "Chris Lee: Hi, I’m Chris." in export(named, fmt)
    assert turns[0]["speaker"] == "Speaker 1"
    assert not suggested_names(original + [dict(original[0], text="My name is Jane.")])


def test_intro_patterns():
    for text, name in [("Me llamo María José.", "María José"), ("Je m’appelle Léa.", "Léa"),
                       ("我叫张华。", "张华"), ("私は田中です。", "田中")]:
        assert suggested_names([{"speaker_id": "Speaker 2", "text": text}]) == {"Speaker 2": name}
    assert not suggested_names([{"speaker_id": "Speaker 1", "text": "Thanks, Jane. I'm glad to be here."}])
