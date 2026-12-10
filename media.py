"""Incremental mono decoding on the original media timeline."""
import av
import numpy as np

RATE = 16_000


def pause_boundary(samples, search_samples, *, near_start=False):
    """Find a quiet 240 ms stretch close to the requested edge, in sample units."""
    fallback = 0 if near_start else len(samples)
    frame_size = RATE // 50
    frames = len(samples) // frame_size
    if frames < 12 or search_samples < 12 * frame_size:
        return fallback
    values = samples[:frames * frame_size].reshape(frames, frame_size)
    rms = np.sqrt(np.mean(values * values, axis=1))
    speech_level = np.percentile(rms, 90)
    if speech_level < 0.001:
        return fallback
    quiet = rms <= speech_level * 0.10
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8), prepend=0, append=0))
    pauses = edges.reshape(-1, 2)
    for left, right in (pauses if near_start else pauses[::-1]):
        if right - left < 12:
            continue
        if (near_start and left == 0) or (not near_start and right == frames):
            return fallback
        # Stay inside long pauses even when their midpoint is outside the search area.
        if near_start:
            cut = min((left + right) // 2, left + 12) * frame_size
            if cut <= search_samples:
                return cut
        else:
            cut = max((left + right) // 2, right - 12) * frame_size
            if len(samples) - cut <= search_samples:
                return cut
    return fallback


def _is_default_audio(stream):
    # PyAV exposes Disposition as Flag, IntFlag, or a plain integer.
    flags = getattr(stream, "disposition", 0)
    return bool(flags & getattr(type(flags), "default", 1))


def media_info(path):
    with av.open(str(path)) as container:
        streams = sorted(container.streams.audio, key=_is_default_audio, reverse=True)
        if not streams:
            raise ValueError("The file has no audio streams.")
        return [(s.index, s.metadata.get("language", s.codec_context.name)) for s in streams], (
            container.duration / av.time_base if container.duration else 0
        )


def chunks(path, index, seconds=24):
    size = max(1, round(seconds * RATE))
    buffer = np.empty(size, dtype=np.float32)
    with av.open(str(path)) as container:
        stream = container.streams[index]
        origin = (container.start_time or 0) / av.time_base
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=RATE)

        def frames():
            for frame in container.decode(stream):
                yield from resampler.resample(frame)
            yield from resampler.resample(None)

        used = 0
        position = None
        for frame in frames():
            timestamp = round((frame.time - origin) * RATE) if frame.time is not None else position
            timestamp = timestamp if timestamp is not None else 0
            if position is None or abs(timestamp - position) > RATE // 20:
                if used:
                    yield (position - used) / RATE, buffer[:used].copy()
                position, used = timestamp, 0
            samples = frame.to_ndarray()[0]
            while samples.size:
                if used == size:
                    cut = pause_boundary(buffer, min(size // 4, 5 * RATE))
                    yield (position - used) / RATE, buffer[:cut].copy()
                    used -= cut
                    if used:
                        buffer[:used] = buffer[cut:]
                count = min(size - used, samples.size)
                buffer[used:used + count] = samples[:count]
                used += count
                position += count
                samples = samples[count:]
        if used:
            yield (position - used) / RATE, buffer[:used].copy()
