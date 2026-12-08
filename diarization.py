"""Offline Nemotron 3 inference and alignment with saved Whisper transcripts."""
import json
import os
import re
from pathlib import Path
import sys

import numpy as np

from media import RATE, chunks, media_info


MODEL_FILES = ("config.json", "processor_config.json", "model.safetensors")


def timeline(path, stream):
    """Preserve media offsets, including gaps, without loading a whole recording."""
    cursor = 0
    for start, samples in chunks(path, stream, 10):
        first = round(start * RATE)
        while first > cursor:
            size = min(first - cursor, RATE)
            yield np.zeros(size, dtype=np.float32)
            cursor += size
        remaining = samples[max(0, cursor - first):]
        if len(remaining):
            yield remaining
            cursor += len(remaining)


def model_inputs(processor, blocks):
    """Keep the processor's audio lookahead in the buffer for the following step."""
    pending = np.empty(0, dtype=np.float32)
    first = True
    size = processor.num_samples_first_audio_chunk
    step = processor.num_mel_frames_per_step
    for samples in blocks:
        pending = np.concatenate((pending, samples))
        while len(pending) > size:
            yield processor(pending[:size], sampling_rate=RATE, is_streaming=True,
                            is_first_audio_chunk=first)
            advance = processor.audio_chunk_start(step) if first else step * processor.feature_extractor.hop_length
            pending = pending[advance:]
            first = False
            size = processor.num_samples_per_audio_chunk
    if len(pending):
        if first:
            yield processor(pending, sampling_rate=RATE)
        else:
            yield processor(pending, sampling_rate=RATE, is_streaming=True,
                            is_first_audio_chunk=False, is_last_audio_chunk=True)


def detect(path, stream, folder, device):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requires a CUDA-enabled PyTorch installation. Choose CPU for speakers.")
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    ).eval().to(device)
    streams, duration = media_info(path)
    if stream is None:
        stream = streams[0][0]
    if stream not in [index for index, _ in streams]:
        raise ValueError("The session audio stream is missing.")
    cache = None
    logits = []
    frames = 0
    with torch.inference_mode():
        for inputs in model_inputs(processor, timeline(path, stream)):
            inputs = inputs.to(model.device, dtype=model.dtype)
            output = model(**inputs, speaker_cache=cache)
            cache = output.speaker_cache
            logits.append(output.logits.cpu())
            frames += output.logits.shape[1]
            print(json.dumps({"seconds": frames / 100, "duration": duration}), flush=True)
    if not logits:
        raise ValueError("The recording contains no audio.")
    turns = processor.extract_speaker_dict(torch.cat(logits, dim=1))[0]
    if not turns:
        raise ValueError("Nemotron detected no speech.")
    return [{"start": t["Start"], "end": t["End"], "speaker": f"Speaker {t['Speaker'] + 1}"}
            for t in turns]


_INTRODUCTION = re.compile(
    r"(?i:\b(?:my name is|i['’]m|i am|me llamo|mi nombre es|je m['’]appelle|mon nom est)\s+)"
    r"([A-ZÀ-ÖØ-Þ][^\W\d_]*(?:[-'’][^\W\d_]+)*(?:\s+[A-ZÀ-ÖØ-Þ][^\W\d_]*(?:[-'’][^\W\d_]+)*){0,2})"
    r"|(?:我叫|我的名字是)([\u3400-\u9fff]{2,4})(?=[，。！？,!.?\s]|$)"
    r"|(?:私は|わたしは)([ぁ-んァ-ヶ一-龯ー]{1,10}?)(?:と申します|です)"
)


def suggested_names(rows):
    candidates = {}
    for row in rows:
        key = row["speaker_id"]
        if key == "Unknown":
            continue
        for match in _INTRODUCTION.finditer(row["text"]):
            name = next(value for value in match.groups() if value)
            candidates.setdefault(key, set()).add(name)
    return {key: next(iter(names)) for key, names in candidates.items() if len(names) == 1}


def labelled_rows(rows, turns, names=None):
    """Split verbatim rows at word boundaries. Preserve edits as whole segments."""
    result = []
    cursor = 0
    for row in rows:
        words = row.get("words") or []
        verbatim = bool(words) and "".join(w["text"] for w in words).strip() == row["text"]
        groups = []
        for unit in words if verbatim else [row]:
            start, end = unit["start"], unit["end"]
            while cursor < len(turns) and turns[cursor]["end"] <= start:
                cursor += 1
            scores = {}
            for i in range(cursor, len(turns)):
                turn = turns[i]
                if turn["start"] >= end:
                    break
                overlap = min(end, turn["end"]) - max(start, turn["start"])
                if overlap > 0:
                    speaker = turn["speaker"]
                    scores[speaker] = scores.get(speaker, 0) + overlap
            label = max(scores, key=scores.get) if scores else "Unknown"
            if groups and groups[-1][0] == label:
                groups[-1][1].append(unit)
            else:
                groups.append((label, [unit]))
        for speaker, units in groups:
            item = dict(row, speaker=(names or {}).get(speaker, speaker), speaker_id=speaker,
                        source_segment_id=row["id"], id=len(result) + 1)
            if verbatim:
                text = "".join(w["text"] for w in units).strip()
                item.update(start=units[0]["start"], end=units[-1]["end"], words=units, text=text, raw_text=text)
            result.append(item)
    return result


if __name__ == "__main__":
    try:
        source, index, folder, device = sys.argv[1:]
        turns = detect(source, int(index) if index else None, Path(folder), device)
        print(json.dumps({"turns": turns}), flush=True)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
        sys.exit(1)
