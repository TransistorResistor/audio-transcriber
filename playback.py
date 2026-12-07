"""Play the selected media stream through Qt 5 without relying on Windows codecs."""
import av
from PyQt5.QtCore import QObject, QTimer, pyqtSignal
from PyQt5.QtMultimedia import QAudio, QAudioFormat, QAudioOutput

from media import media_info


RATE = 44100
FRAME_BYTES = 4  # interleaved stereo, signed 16-bit


def pcm_blocks(path, index, milliseconds):
    with av.open(str(path)) as container:
        stream = container.streams[index]
        origin = container.start_time or 0
        if milliseconds:
            container.seek(origin + milliseconds * 1000, backward=True)
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=RATE)
        position = round(milliseconds * RATE / 1000)

        def frames():
            for frame in container.decode(stream):
                yield from resampler.resample(frame)
            yield from resampler.resample(None)

        for frame in frames():
            start = position if frame.time is None else round((frame.time - origin / av.time_base) * RATE)
            # Seeking may start before the requested sample. Keep any leading silence
            # on tracks that begin later than the container's first stream.
            while start - position > RATE // 20:
                gap = min(RATE, start - position)
                yield bytes(gap * FRAME_BYTES)
                position += gap
            skip = max(0, position - start)
            if skip < frame.samples:
                yield frame.to_ndarray().tobytes()[skip * FRAME_BYTES:]
                position += frame.samples - skip


class AudioPlayer(QObject):
    positionChanged = pyqtSignal(int)
    durationChanged = pyqtSignal(int)
    failed = pyqtSignal(str)

    def __init__(self, parent):
        super().__init__(parent)
        fmt = QAudioFormat()
        fmt.setCodec("audio/pcm")
        fmt.setSampleRate(RATE)
        fmt.setChannelCount(2)
        fmt.setSampleSize(16)
        fmt.setSampleType(QAudioFormat.SignedInt)
        fmt.setByteOrder(QAudioFormat.LittleEndian)
        self.output = QAudioOutput(fmt, self)
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self.fill)
        self.blocks = None
        self.clear()

    def clear(self):
        self.stop()
        self.path = None
        self.duration = 0
        self.durationChanged.emit(0)
        self.setPosition(0)

    def load(self, path, stream):
        try:
            streams, duration = media_info(path)
            self.index = streams[0][0] if stream is None else stream
            if self.index not in [index for index, _ in streams]:
                raise ValueError("The selected audio stream is unavailable.")
            self.path = path
            self.duration = min(round(duration * 1000), 2**31 - 1)
            self.durationChanged.emit(self.duration)
        except Exception as exc:
            self.failed.emit(str(exc))

    @property
    def playing(self):
        return self.timer.isActive()

    def position(self):
        return self.milliseconds

    def setPosition(self, milliseconds):
        resume = self.playing
        if resume:
            self.stop()
        self.milliseconds = max(0, min(milliseconds, self.duration) if self.duration else milliseconds)
        self.positionChanged.emit(self.milliseconds)
        if resume:
            self.play()

    def play(self):
        if self.duration and self.milliseconds >= self.duration:
            self.setPosition(0)
        self.start_ms = self.milliseconds
        self.blocks = pcm_blocks(self.path, self.index, self.start_ms)
        self.pending = b""
        self.device = self.output.start()
        self.timer.start()
        self.fill()

    def fill(self):
        try:
            if self.device is None or self.output.error() not in (QAudio.NoError, QAudio.UnderrunError):
                raise RuntimeError("Cannot play audio on the default output device.")
            elapsed = min(self.output.elapsedUSecs(), self.output.processedUSecs())
            self.milliseconds = self.start_ms + elapsed // 1000
            self.positionChanged.emit(self.milliseconds)
            while self.output.bytesFree() >= self.output.periodSize() > 0:
                if not self.pending:
                    self.pending = next(self.blocks, b"")
                    if not self.pending:
                        if self.output.state() == QAudio.IdleState:
                            self.stop()
                            self.setPosition(0)
                        return
                written = self.device.write(self.pending[:self.output.bytesFree()])
                if written < 0:
                    raise RuntimeError("Audio output failed.")
                if not written:
                    return
                self.pending = self.pending[written:]
        except Exception as exc:
            self.stop()
            self.failed.emit(str(exc))

    def stop(self):
        self.timer.stop()
        self.output.stop()
        if self.blocks is not None:
            self.blocks.close()
            self.blocks = None

    def pause(self):
        self.stop()
