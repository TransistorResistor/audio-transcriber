"""WASAPI capture with a disk-backed inference queue."""
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tempfile

import av
import numpy as np
import soundfile as sf

from media import pause_boundary, RATE


def devices():
    import pyaudiowpatch as pa

    with pa.PyAudio() as audio:
        default = audio.get_default_wasapi_loopback()["index"]
        return default, [(d["index"], d["name"]) for d in audio.get_loopback_device_info_generator()]


def ready_batches(queue, limit):
    """Take the next block, plus any ready blocks up to the inference limit."""
    while (first := queue.get()) is not None:
        batch = [first]
        finished = False
        while len(batch) < limit:
            try:
                item = queue.get_nowait()
            except Empty:
                break
            if item is None:
                finished = True
                break
            batch.append(item)
        yield batch
        if finished:
            return


def live_batches(queue, limit, stop):
    """Keep the tail after a pause for the next pass, including on Stop."""
    tail = np.empty(0, dtype=np.float32)
    for batch in ready_batches(queue, limit):
        start = (round(batch[0][0] * RATE) - len(tail)) / RATE
        parts = [tail] if len(tail) else []
        for _, chunk in batch:
            samples, _ = sf.read(chunk, dtype="float32")
            chunk.unlink()
            parts.append(samples)
        audio = parts[0] if len(parts) == 1 else np.concatenate(parts)
        cut = min(len(audio), 24 * RATE)
        if len(batch) > 1 and (not stop.is_set() or queue.qsize() > 1):
            # Bound the carry even across consecutive full catch-up batches.
            remaining = 2 * RATE - (len(audio) - cut)
            cut = pause_boundary(audio[:cut], min(cut // 4, remaining))
        tail = audio[cut:]
        yield start, audio[:cut]
    if len(tail):
        yield start + cut / RATE, tail


def recording(path, device, stop, refresh, update, batch_limit=1, skip_spool=None, degraded=None):
    queue = Queue()
    failures = []
    with tempfile.TemporaryDirectory(dir=Path(path).parent) as spool:
        def capture():
            position = 0
            pending = np.empty(0, dtype=np.float32)
            block_size = round(refresh * RATE)
            try:
                import pyaudiowpatch as pa

                with pa.PyAudio() as audio, sf.SoundFile(
                    path, mode="w", samplerate=RATE, channels=1, subtype="PCM_16"
                ) as output:
                    info = audio.get_device_info_by_index(device) if device is not None else (
                        audio.get_default_wasapi_loopback()
                    )
                    rate = int(info["defaultSampleRate"])
                    channels = int(info["maxInputChannels"])
                    resampler = av.AudioResampler(format="fltp", layout="mono", rate=RATE)

                    def publish(samples):
                        nonlocal pending, position
                        output.write(samples)
                        pending = np.concatenate((pending, samples))
                        while len(pending) >= block_size:
                            enqueue(pending[:block_size])
                            pending = pending[block_size:]

                    def enqueue(samples):
                        nonlocal position
                        if skip_spool is None or not skip_spool.is_set():
                            chunk = Path(spool) / f"{position}.flac"
                            try:
                                sf.write(chunk, samples, RATE, subtype="PCM_16")
                            except (OSError, sf.SoundFileError) as exc:
                                if skip_spool is None:
                                    raise
                                failures.append(RuntimeError(f"Cannot queue audio for transcription: {exc}"))
                                skip_spool.set()
                                degraded()
                            else:
                                queue.put((position / RATE, chunk))
                        position += len(samples)
                        output.flush()

                    with audio.open(format=pa.paInt16, channels=channels, rate=rate, input=True,
                                    input_device_index=info["index"], frames_per_buffer=1024) as stream:
                        while not stop.is_set():
                            raw = stream.read(1024, exception_on_overflow=True)
                            samples = np.frombuffer(raw, dtype=np.int16).reshape(-1, channels)
                            mono = samples.mean(axis=1, dtype=np.float32) / 32768
                            frame = av.AudioFrame.from_ndarray(mono[None, :], format="fltp", layout="mono")
                            frame.sample_rate = rate
                            for frame in resampler.resample(frame):
                                publish(frame.to_ndarray()[0])
                            update(position / RATE + len(pending) / RATE, float(np.max(np.abs(mono))))
                    for frame in resampler.resample(None):
                        publish(frame.to_ndarray()[0])
                    if len(pending):
                        enqueue(pending)
            except Exception as exc:
                failures.append(RuntimeError(f"WASAPI recording interrupted: {exc}"))
            finally:
                queue.put(None)

        worker = Thread(target=capture)
        worker.start()
        try:
            yield from live_batches(queue, batch_limit, stop)
            if failures:
                raise RuntimeError(str(failures[-1])) from failures[-1]
        finally:
            stop.set()
            worker.join()


def with_words(row, words, start=None):
    text = "".join(word["text"] for word in words).strip()
    return {**row, "start": words[0]["start"] if start is None else start,
            "end": words[-1]["end"], "raw_text": text, "text": text, "words": words}


def retiring_segments(previous, boundary):
    """Finalize provisional speech that the next inference window cannot see."""
    for row in previous:
        if row["start"] >= boundary:
            break
        if row["end"] <= boundary or not row.get("words"):
            yield row
            continue
        words = [word for word in row["words"] if (word["start"] + word["end"]) / 2 < boundary]
        if words:
            yield with_words(row, words)


def stable_segments(previous, current, committed, cutoff, final=False):
    """Use overlapping word timestamps, plus agreement or age, to commit text."""
    confirmed, provisional = [], []
    for row in current:
        if row["end"] <= committed + 0.06:
            continue
        words = row.get("words", [])
        if words:
            words = [w for w in words if (w["start"] + w["end"]) / 2 > committed + 0.03]
            if not words:
                continue
            row = with_words(row, words, max(committed, words[0]["start"]))
        elif row["start"] < committed - 0.1:
            continue
        agrees = any(
            old["raw_text"].casefold() == row["raw_text"].casefold()
            and abs(old["end"] - row["end"]) < 0.45 for old in previous
        )
        if not provisional and (final or row["end"] <= cutoff or (agrees and row["end"] <= cutoff + 2)):
            confirmed.append(row)
        else:
            provisional.append(row)
    return confirmed, provisional
