import json
import sys
from pathlib import Path
from uuid import uuid4

from PyQt5.QtCore import QThread, pyqtSignal, QLocale, QProcess, Qt, QTimer
from PyQt5.QtGui import QPixmap, QTextCursor
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from app_paths import cache_folder, model_history, remember_models, save_cache, session_folder
from diarization import MODEL_FILES, labelled_rows, suggested_names
from live import devices
from media import media_info
from playback import AudioPlayer
from session import Session, append, atomic_json, export, read_rows, stamp
from slides import pdf_slides
from transcription import DEMO_MODEL, MODELS_DIR, PROJECT_ROOT, Engine, LANGUAGE_CODES, Settings, local_model_path
from vocabulary import Context, corrected_rows, correction_time, load_hotwords
from worker import Job


class QtJob(QThread):
    segment = pyqtSignal(dict)
    provisional = pyqtSignal(str)
    progress = pyqtSignal(float, float)
    result = pyqtSignal(str, str)

    def __init__(self, *args):
        super().__init__()
        self.task = Job(*args, notify=self.notify)

    def notify(self, name, *args):
        getattr(self, name).emit(*args)

    def run(self):
        self.task.run()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Presentation Transcriber")
        self.resize(1100, 750)
        self.engine = Engine()
        self.job = self.session = self.context = None
        self.speaker_process = None
        self.speaker_folder = MODELS_DIR / "Nemotron-3-Diarization"
        self.turns = []
        self.speaker_names = {}
        self.media = self.pdf = ""
        self.duration = 0
        self.slides = []
        self.rows = []
        self.pending_edits = {}
        self.initial = []
        self.refined = False
        self.progress = (0, 0)
        self.vocab_file = Path(__file__).resolve().with_name("vocabulary.json")
        self.hotwords_file = PROJECT_ROOT / "hotwords.txt"
        self.permanent = (json.loads(self.vocab_file.read_text(encoding="utf-8"))
                          if self.vocab_file.exists() else {"terms": [], "corrections": {}})
        self.session_terms = []
        self.session_rules = {}
        self.presentation_override = None
        self.bias = self.replacements_enabled = True
        body = QWidget()
        self.setCentralWidget(body)
        layout = QVBoxLayout(body)
        self.mode = QComboBox()
        self.mode.addItems(["Media file", "Live recording"])
        self.source = QLabel("Choose an audio or video file")
        self.source.setWordWrap(True)
        self.open_media = self.button("Open media…", self.choose_media)
        self.open_session = self.button("Reopen session…", self.reopen)
        self.open_pdf = self.button("Load PDF…", self.choose_pdf)
        self.clear_pdf_button = self.button("Clear PDF", self.clear_pdf)
        layout.addLayout(self.line(self.mode, self.open_media, self.open_session, self.open_pdf,
                                   self.clear_pdf_button, self.source))

        self.input = QComboBox()
        self.device = QComboBox()
        self.device.addItems(["cpu", "cuda"])
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.setInsertPolicy(QComboBox.NoInsert)
        self.model.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.model.setMinimumContentsLength(20)
        self.model.lineEdit().setPlaceholderText("Local Whisper model folder")
        self.model.addItems(self.available_models())
        self.browse_model = self.button("Browse model…", self.choose_model)
        self.model.lineEdit().returnPressed.connect(self.save_typed_model)
        self.language = QComboBox()
        aliases = {"jw": "jv", "tl": "fil"}
        languages = []
        for code in LANGUAGE_CODES:
            if code == "en":
                continue
            language = QLocale(aliases.get(code, code)).language()
            name = QLocale.languageToString(language) if language != QLocale.C else code
            languages.append((name, code))
        self.language.addItem("English", "en")
        for name, code in sorted(languages):
            self.language.addItem(name, code)
        self.profile = QComboBox()
        self.profile.addItems(["Fast", "High accuracy"])
        self.compute = QLineEdit()
        self.compute.setPlaceholderText("Default compute type")
        self.compute.setMaximumWidth(150)
        self.advanced = self.button("Settings…", self.settings)
        self.options = {"beam": 3, "vad": True, "words": True, "window": 12,
                        "refresh": 2, "file_window": 24, "budget": 96}
        layout.addLayout(self.line(QLabel("Audio"), self.input, QLabel("Device"), self.device,
                                   QLabel("Local model"), self.model, self.browse_model,
                                   self.profile, self.compute, self.advanced))

        self.output = QLineEdit(str(session_folder()))
        self.copy_audio = QCheckBox("Save extracted FLAC")
        self.vocab = self.button("Vocabulary…", self.vocabulary)
        layout.addLayout(self.line(QLabel("Language"), self.language, QLabel("Output"),
                                   self.output, self.button("Browse…", self.choose_output),
                                   self.copy_audio, self.vocab))
        self.presentation_title = QLineEdit()
        self.presentation_title.setPlaceholderText("Optional presentation title")
        self.presentation_keywords = QLineEdit()
        self.presentation_keywords.setPlaceholderText("Comma-separated words or phrases")
        self.presentation_title.editingFinished.connect(self.update_presentation_context)
        self.presentation_keywords.editingFinished.connect(self.update_presentation_context)
        layout.addLayout(self.line(QLabel("Presentation title"), self.presentation_title,
                                   QLabel("Keywords"), self.presentation_keywords))
        self.start_button = self.button("Start", self.start)
        self.stop_button = self.button("Stop / Cancel", self.stop)
        self.refine_button = self.button("Refine transcript", self.refine)
        self.speaker_button = self.button("Label speakers…", self.label_speakers)
        self.export_button = self.button("Export…", self.save_export)
        self.text_timestamps = QCheckBox("Timestamps in saved text")
        self.text_timestamps.setChecked(True)
        self.text_timestamps.toggled.connect(self.set_text_timestamps)
        self.version = QComboBox()
        self.version.addItems(["Corrected", "Initial", "Refined"])
        self.version.currentTextChanged.connect(self.switch_version)
        layout.addLayout(self.line(self.start_button, self.stop_button, self.refine_button, self.speaker_button,
                                   self.export_button, self.version, self.text_timestamps))

        self.transcript = QPlainTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setContextMenuPolicy(Qt.CustomContextMenu)
        self.transcript.customContextMenuRequested.connect(self.transcript_menu)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find in transcript")
        self.search.returnPressed.connect(self.find)
        self.follow = QCheckBox("Auto-scroll")
        self.follow.setChecked(True)
        self.preview_text = QLabel()
        self.preview_text.setWordWrap(True)
        self.preview_text.setStyleSheet("color: gray; font-style: italic")
        transcript_panel = QWidget()
        panel = QVBoxLayout(transcript_panel)
        panel.addLayout(self.line(self.search, self.button("Find next", self.find), self.follow))
        panel.addWidget(self.transcript)
        panel.addWidget(self.preview_text)

        self.slides_panel = QWidget()
        slide_layout = QVBoxLayout(self.slides_panel)
        self.slide_pick = QComboBox()
        self.slide_pick.activated.connect(self.manual_slide)
        self.track = QCheckBox("Automatic tracking")
        self.track.setChecked(True)
        self.track.toggled.connect(self.toggle_tracking)
        slide_layout.addLayout(self.line(self.button("Previous", lambda: self.step_slide(-1)),
                                         self.slide_pick, self.button("Next", lambda: self.step_slide(1))))
        slide_layout.addWidget(self.track)
        self.slide_status = QLabel()
        self.slide_status.setWordWrap(True)
        self.slide_image = QLabel()
        self.slide_image.setAlignment(Qt.AlignCenter)
        self.slide_image.setMinimumWidth(280)
        self.slide_image.setWordWrap(True)
        self.slide_words = QLabel()
        self.slide_words.setWordWrap(True)
        slide_layout.addWidget(self.slide_status)
        slide_layout.addWidget(self.slide_image)
        slide_layout.addWidget(self.slide_words)
        slide_layout.addStretch()
        splitter = QSplitter()
        splitter.addWidget(transcript_panel)
        splitter.addWidget(self.slides_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        self.player = AudioPlayer(self)
        self.player.failed.connect(lambda message: self.statusBar().showMessage(message, 8000))
        self.position = QLabel("00:00:00")
        self.seek = QSlider(Qt.Horizontal)
        self.seek.sliderMoved.connect(self.player.setPosition)
        self.player.positionChanged.connect(self.player_position)
        self.player.durationChanged.connect(lambda duration: self.seek.setRange(0, min(duration, 2**31 - 1)))
        self.play_button = self.button("Play / Pause", self.play)
        self.names_button = self.button("Manage speakers…", lambda: self.manage_speakers())
        layout.addLayout(self.line(self.play_button, self.seek, self.position,
                                   self.button("Seek to selected segment", self.seek_segment), self.names_button))
        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_status)
        self.timer.start(250)
        self.populate_slides()
        self.set_busy(False)

    @staticmethod
    def button(label, action):
        button = QPushButton(label)
        button.clicked.connect(action)
        return button

    @staticmethod
    def line(*widgets):
        layout = QHBoxLayout()
        for widget in widgets:
            layout.addWidget(widget)
        return layout

    def warning(self, exc):
        QMessageBox.warning(self, "Presentation Transcriber", str(exc))

    def available_models(self):
        candidates = model_history()
        candidates.append(DEMO_MODEL)
        if MODELS_DIR.is_dir():
            candidates.extend(sorted(MODELS_DIR.iterdir()))
        paths = []
        for candidate in candidates:
            try:
                path = str(local_model_path(candidate))
            except (OSError, ValueError):
                continue
            if path not in paths:
                paths.append(path)
        return paths

    def remember_model(self, location):
        path = str(local_model_path(location))
        paths = [path, *(entry for entry in self.available_models() if entry != path)]
        remember_models(paths)
        index = self.model.findText(path)
        if index < 0:
            self.model.addItem(path)
            index = self.model.findText(path)
        self.model.setCurrentIndex(index)
        self.model.setEditText(path)
        return path

    def save_typed_model(self):
        try:
            self.remember_model(self.model.currentText())
        except (OSError, ValueError) as exc:
            self.warning(exc)

    def choose_model(self):
        folder = QFileDialog.getExistingDirectory(self, "Local Whisper model", self.model.currentText())
        if folder:
            try:
                self.remember_model(folder)
            except (OSError, ValueError) as exc:
                self.warning(exc)

    def choose_output(self):
        folder = QFileDialog.getExistingDirectory(self, "Session output folder")
        if folder:
            self.output.setText(folder)

    def mode_changed(self):
        self.input.clear()
        if self.mode.currentIndex():
            self.source.setText("Windows playback audio")
            try:
                _, available = devices()
                self.input.addItem("Default playback device", None)
                for index, name in available:
                    self.input.addItem(name, index)
            except Exception as exc:
                self.warning(f"WASAPI playback devices unavailable: {exc}")
        elif self.media:
            self.set_media(self.media)
        else:
            self.source.setText("Choose an audio or video file")
        self.set_busy(False)

    def set_media(self, path):
        streams, self.duration = media_info(path)
        self.media = path
        self.source.setText(Path(path).name)
        self.input.clear()
        for index, description in streams:
            self.input.addItem(f"Stream {index} · {description}", index)

    def choose_media(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open audio or video")
        if path:
            try:
                self.mode.setCurrentIndex(0)
                self.set_media(path)
            except Exception as exc:
                self.warning(f"Cannot open media: {exc}")

    def settings(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Transcription settings")
        form = QFormLayout(dialog)
        fields = {}
        specs = [("beam", "Beam size", 1, 10), ("window", "Live window (seconds)", 4, 30),
                 ("refresh", "Live refresh (seconds)", 1, 8), ("file_window", "Max file window (seconds)", 5, 30),
                 ("budget", "Approximate vocabulary token budget", 8, 144)]
        for key, label, low, high in specs:
            field = QSpinBox()
            field.setRange(low, high)
            field.setValue(self.options[key])
            form.addRow(label, field)
            fields[key] = field
        for key, label in (("vad", "Voice activity detection"), ("words", "Word timestamps")):
            field = QCheckBox()
            field.setChecked(self.options[key])
            form.addRow(label, field)
            fields[key] = field
        cache = QLineEdit(str(cache_folder()))
        cache.setMinimumWidth(260)

        def browse_cache():
            folder = QFileDialog.getExistingDirectory(dialog, "Local model cache", cache.text())
            if folder:
                cache.setText(folder)

        form.addRow("Model cache", self.line(cache, self.button("Browse...", browse_cache)))
        self.dialog_buttons(dialog, form)
        if dialog.exec_():
            config = {k: f.isChecked() if isinstance(f, QCheckBox) else f.value() for k, f in fields.items()}
            if config["window"] < 2 * config["refresh"]:
                self.warning("The live window must be at least twice the refresh interval.")
                return
            try:
                save_cache(cache.text())
            except (OSError, ValueError) as exc:
                self.warning(exc)
                return
            self.options = config

    @staticmethod
    def dialog_buttons(dialog, layout):
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)

    def choose_pdf(self):
        path, _ = QFileDialog.getOpenFileName(self, "Supporting slides", filter="PDF (*.pdf)")
        if not path:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Supporting slides")
        form = QFormLayout(dialog)
        offset = QSpinBox()
        offset.setRange(-1000, 1000)
        ocr = QCheckBox("OCR pages with little embedded text (requires Tesseract data)")
        form.addRow("Offset added to PDF page numbers", offset)
        form.addRow(ocr)
        self.dialog_buttons(dialog, form)
        if dialog.exec_():
            try:
                slides = pdf_slides(path, offset.value(), ocr.isChecked())
                self.pdf, self.slides = path, slides
                self.presentation_override = None
                self.populate_slides()
            except Exception as exc:
                self.warning(f"Cannot read slides: {exc}")

    def populate_slides(self):
        self.slide_pick.clear()
        self.slide_pick.addItem("Unknown", None)
        for slide in self.slides:
            number = slide["slide_number"]
            self.slide_pick.addItem(f"{number} · {slide['title']}", number)
        self.slides_panel.setVisible(bool(self.slides))
        self.show_slide(None, "unknown")

    def clear_pdf(self):
        self.pdf, self.slides = "", []
        self.presentation_override = None
        self.populate_slides()

    def show_slide(self, number, source):
        index = max(0, self.slide_pick.findData(number))
        if self.slide_pick.currentIndex() == index and getattr(self, "preview_key", None) == (self.pdf, number, source):
            return
        self.preview_key = self.pdf, number, source
        self.slide_pick.setCurrentIndex(index)
        self.slide_status.setText(source.replace("_", " ").capitalize())
        self.slide_image.clear()
        self.slide_words.clear()
        slide = next((s for s in self.slides if s["slide_number"] == number), None)
        if slide is None:
            return
        self.slide_words.setText(", ".join(slide["keywords"]) + ("\nOCR may be useful" if slide["needs_ocr"] else ""))
        try:
            import pymupdf

            with pymupdf.open(self.pdf) as doc:
                page = doc[slide["pdf_page"] - 1]
                scale = min(350 / page.rect.width, 260 / page.rect.height)
                pixmap = QPixmap()
                pixmap.loadFromData(page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png"))
                self.slide_image.setPixmap(pixmap)
        except Exception:
            self.slide_image.setText("PDF preview unavailable")

    def step_slide(self, delta):
        index = max(0, min(self.slide_pick.count() - 1, self.slide_pick.currentIndex() + delta))
        self.slide_pick.setCurrentIndex(index)
        self.manual_slide(index)

    def manual_slide(self, index):
        number = self.slide_pick.itemData(index)
        if self.context and self.session.metadata.get("pdf") == self.pdf:
            with self.context.lock:
                time = self.context.captured if self.job and self.job.task.live else (
                    self.context.processed if self.job else self.player.position() / 1000
                )
                event = self.context.tracker.select(time, number, "manual")
                if event:
                    append(self.session.path("slide_events.jsonl"), event)
        self.show_slide(number, "manual")

    def toggle_tracking(self, enabled):
        if self.context:
            with self.context.lock:
                self.context.tracker.enabled = enabled

    def selected_settings(self):
        model = self.remember_model(self.model.currentText())
        return Settings(model, self.device.currentText(), self.compute.text().strip(),
                        self.options["beam"] + (2 if self.profile.currentIndex() else 0),
                        self.options["vad"], self.options["words"], self.language.currentData())

    def new_context(self, use_pending_vocabulary=False):
        context = Context(self.session, self.permanent, self.slides, self.track.isChecked(),
                          self.options["budget"])
        context.bias = self.bias
        context.replacements = self.replacements_enabled
        if use_pending_vocabulary:
            context.terms = list(self.session_terms)
            context.rules = dict(self.session_rules)
            if self.presentation_override is not None:
                context.presentation = list(self.presentation_override)
        return context

    def set_presentation_context(self, context):
        context.default_hotwords = load_hotwords(self.hotwords_file)
        context.title, context.keywords = self.presentation_fields()

    def presentation_fields(self):
        return (
            self.presentation_title.text().strip(),
            [word.strip() for word in self.presentation_keywords.text().split(",") if word.strip()],
        )

    def update_presentation_context(self):
        if self.job is None:
            return
        title, keywords = self.presentation_fields()
        with self.context.lock:
            if (title, keywords) == (self.context.title, self.context.keywords):
                return
            self.context.title, self.context.keywords = title, keywords
            try:
                self.persist_context()
            except OSError as exc:
                error = exc
            else:
                return
        self.warning(error)

    def set_busy(self, busy):
        for widget in (self.mode, self.input, self.open_media, self.open_pdf, self.clear_pdf_button, self.open_session,
                       self.device, self.model, self.browse_model, self.language, self.profile, self.compute, self.advanced,
                       self.output, self.copy_audio, self.start_button, self.version, self.text_timestamps):
            widget.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        can_refine = self.session is not None and (
            bool(self.initial) or self.session.path("audio.flac").is_file()
        ) and self.session.metadata.get("refinement_status") != "complete"
        self.refine_button.setEnabled(not busy and can_refine)
        self.speaker_button.setEnabled(not busy and self.session is not None and bool(
            self.initial or self.session.path("transcript_refined.jsonl").exists()))
        self.export_button.setEnabled(self.session is not None)
        self.play_button.setEnabled(not busy and self.session is not None)
        self.names_button.setEnabled(not busy and bool(self.turns))

    def start(self):
        if self.job:
            return
        live = bool(self.mode.currentIndex())
        try:
            settings = self.selected_settings()
            if self.input.count() == 0 or (not live and not self.media):
                raise ValueError("Select an audio stream or playback device.")
            selected = self.slide_pick.currentData()
            self.session = Session(Path(self.output.text()), {
                "mode": "live" if live else "file", "source": None if live else self.media,
                "stream": self.input.currentData(), "pdf": self.pdf, "status": "running",
                "language": settings.language, "model_path": settings.model,
                "text_timestamps": self.text_timestamps.isChecked(),
            })
            atomic_json(self.session.path("slides.json"), self.slides)
            self.context = self.new_context(use_pending_vocabulary=True)
            self.set_presentation_context(self.context)
            self.session_terms, self.session_rules, self.presentation_override = [], {}, None
            if selected is not None:
                append(self.session.path("slide_events.jsonl"), self.context.tracker.select(0, selected, "manual"))
            self.persist_context()
            self.initial = []
            self.turns = []
            self.speaker_names = {}
            self.start_job(settings, self.media, self.input.currentData(), self.duration, live=live)
        except Exception as exc:
            self.warning(exc)

    def start_job(self, settings, path, stream, duration, live=False, refinement=None):
        self.player.clear()
        self.active_settings = settings
        self.refined = refinement is not None
        if self.refined:
            self.session.metadata["refinement_language"] = settings.language
            self.session.metadata["refinement_model_path"] = settings.model
            self.session.save()
        self.progress = (0, 0)
        self.rows = []
        self.pending_edits.clear()
        self.transcript.clear()
        self.version.blockSignals(True)
        while self.version.count() > 3:
            self.version.removeItem(3)
        self.version.setCurrentText("Refined" if self.refined else "Corrected")
        self.version.blockSignals(False)
        self.job = QtJob(self.engine, self.context, settings, path, stream, duration, live, refinement,
                       self.options["window" if live else "file_window"], self.options["refresh"],
                       self.copy_audio.isChecked() and not live and refinement is None)
        self.job.segment.connect(self.add_row)
        self.job.provisional.connect(self.preview_text.setText)
        self.job.progress.connect(self.on_progress)
        self.job.result.connect(self.job_result)
        self.job.finished.connect(self.job_finished)
        self.set_busy(True)
        self.job.start()

    def stop(self):
        if self.speaker_process is not None:
            self.speaker_cancelled = True
            self.speaker_process.kill()
            self.stop_button.setEnabled(False)
        elif self.job:
            self.job.task.stop.set()
            self.stop_button.setEnabled(False)

    def on_progress(self, seconds, elapsed):
        self.progress = (seconds, elapsed)

    def job_result(self, status, message):
        self.session.metadata["refinement_status" if self.refined else "status"] = status
        try:
            self.session.save()
        except OSError as exc:
            message = f"{message}\n{exc}".strip()
        self.job_message = message
        if self.refined and status == "complete":
            review = json.loads(self.session.path("refinement_review.json").read_text(encoding="utf-8"))
            if review:
                self.job_message = f"{len(review)} corrections need review. See refinement_review.json."

    def job_finished(self):
        self.job.deleteLater()
        self.job = None
        if not self.refined:
            self.initial = list(self.rows)
        self.speaker_versions()
        self.set_busy(False)
        self.prepare_player()
        if self.job_message:
            self.warning(self.job_message)
        if getattr(self, "close_after_job", False):
            self.close()

    def update_status(self):
        if self.speaker_process is not None:
            return
        if not self.job:
            if self.session:
                status = self.session.metadata.get("refinement_status" if self.refined else "status", "")
                self.statusBar().showMessage(f"{status.capitalize()} · {self.session.folder}")
            return
        if self.job.task.preparing:
            self.statusBar().showMessage(self.job.task.preparation_status())
            return
        settings = self.active_settings
        context = self.context
        if self.job.task.live:
            time = context.captured
            detail = f"{stamp(time)} · level {context.level:.0%} · backlog {max(0, time-context.processed):.1f}s"
            if context.capture_only:
                detail = f"{stamp(time)} · Recording only. Use Refine transcript after Stop."
        else:
            time, elapsed = self.progress
            duration = self.job.task.duration
            progress = f"{min(1, time/duration):.0%} · {stamp(time)} / {stamp(duration)}" if duration else stamp(time)
            detail = f"{progress} · elapsed {stamp(elapsed)} · {time/elapsed if elapsed else 0:.1f}×"
        with context.lock:
            number, source = context.tracker.at(time)
        self.show_slide(number, source)
        prefix = "Stopping · " if self.job.task.stop.is_set() else ""
        model_name = Path(settings.model).name
        self.statusBar().showMessage(
            f"{prefix}{settings.device.upper()} · {model_name} · {detail} · {self.session.folder.name}"
        )

    def display_row(self, row):
        slide = f" · Slide {row['slide']}" if row.get("slide") is not None else ""
        speaker = f" · {row['speaker']}" if row.get("speaker") else ""
        return f"[{stamp(row['start'])}{slide}{speaker}] {row['text']}"

    def add_row(self, row):
        row = self.pending_edits.pop(row["id"], row)
        bar = self.transcript.verticalScrollBar()
        position = bar.value()
        at_bottom = position >= bar.maximum() - 1
        cursor = QTextCursor(self.transcript.document())
        cursor.movePosition(QTextCursor.End)
        if self.rows:
            cursor.insertBlock()
        cursor.insertText(self.display_row(row))
        self.rows.append(row)
        bar.setValue(bar.maximum() if at_bottom and self.follow.isChecked()
                     and not self.transcript.textCursor().hasSelection() else position)

    def redraw(self, rows):
        self.rows = list(rows)
        self.transcript.setPlainText("\n".join(self.display_row(row) for row in self.rows))

    def find(self):
        term = self.search.text()
        if term and not self.transcript.find(term):
            self.transcript.moveCursor(QTextCursor.Start)
            self.transcript.find(term)

    def transcript_menu(self, point):
        cursor = self.transcript.textCursor()
        menu = self.transcript.createStandardContextMenu()
        action = menu.addAction("Correct transcription…")
        action.setEnabled(cursor.hasSelection() and self.version.currentText() in ("Corrected", "Refined")
                          and self.speaker_process is None)
        action.triggered.connect(lambda: self.correct(cursor))
        index = self.transcript.cursorForPosition(point).blockNumber()
        if 0 <= index < len(self.rows) and self.speaker_process is None:
            speaker = self.rows[index].get("speaker_id")
            if speaker and speaker != "Unknown":
                rename = menu.addAction("Rename speaker…")
                rename.triggered.connect(lambda: self.manage_speakers(speaker))
        action2 = menu.addAction("Seek to timestamp")
        action2.triggered.connect(lambda: self.seek_segment(self.transcript.cursorForPosition(point)))
        menu.exec_(self.transcript.mapToGlobal(point))

    def corrections(self):
        return read_rows(self.session.path("corrections.jsonl"))

    def corrected(self, refined=False):
        return corrected_rows(self.session, refined)

    def correct(self, cursor):
        doc = self.transcript.document()
        block = doc.findBlock(cursor.selectionStart())
        if not block.isValid() or block.blockNumber() >= len(self.rows):
            return
        if doc.findBlock(cursor.selectionEnd() - 1) != block:
            self.warning("Select text within one transcript segment.")
            return
        row = self.rows[block.blockNumber()]
        # Qt positions count UTF-16 code units, while Python indexes Unicode characters.
        line = block.text()
        index = len(line.encode("utf-16-le")[:2 * (cursor.selectionStart() - block.position())].decode("utf-16-le"))
        index -= len(self.display_row(row)) - len(row["text"])
        original = cursor.selectedText()
        if index < 0 or not original.strip():
            self.warning("Select words after the timestamp.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Correct transcription")
        form = QFormLayout(dialog)
        replacement = QLineEdit(original)
        replacement.selectAll()
        form.addRow("Original", QLabel(original))
        form.addRow("Correction", replacement)
        boxes = {}
        for key, label, default in (("selected", "Apply to selected occurrence", True),
                                     ("earlier", "Correct earlier matching occurrences", False),
                                     ("automatic_replacement", "Correct future matching occurrences", False),
                                     ("add_hotword", "Add corrected term to active hotwords", True),
                                     ("remember", "Remember for future sessions", False)):
            box = QCheckBox(label)
            box.setChecked(default)
            form.addRow(box)
            boxes[key] = box
        self.dialog_buttons(dialog, form)
        if not dialog.exec_() or not replacement.text().strip():
            return
        event = {k: box.isChecked() for k, box in boxes.items()}
        start, end = correction_time(row, index, len(original))
        event.update(event_id=uuid4().hex, refined=self.refined, segment_id=row["id"], start=start,
                     end=end, original=original, replacement=replacement.text().strip(),
                     position=index, segment_raw=row["raw_text"], before=row["text"])
        if self.refined:
            event["refinement_attempt"] = self.session.metadata.get("refinement_attempt")
        try:
            with self.context.lock:
                event["queued_until"] = self.job.task.count if self.job else 0
                append(self.session.path("corrections.jsonl"), event)
                term = event["replacement"]
                if event["add_hotword"]:
                    self.context.recent.insert(0, term)
                if event["automatic_replacement"]:
                    self.context.rules[original] = term
                if event["remember"]:
                    if event["add_hotword"] and term not in self.permanent["terms"]:
                        self.permanent["terms"].append(term)
                    if event["automatic_replacement"]:
                        self.permanent["corrections"][original] = term
                    atomic_json(self.vocab_file, self.permanent)
                self.persist_context()
                rows = self.corrected(self.refined)
                self.session.write_text(rows, self.refined)
            self.refresh_edits(rows)
        except Exception as exc:
            self.warning(exc)

    def refresh_edits(self, rows):
        bar = self.transcript.verticalScrollBar()
        position = bar.value()
        updated = {row["id"]: row for row in rows}
        for index, old in enumerate(self.rows):
            row = updated.get(old["id"], old)
            if old["text"] != row["text"]:
                block = self.transcript.document().findBlockByNumber(index)
                cursor = QTextCursor(block)
                cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
                cursor.insertText(self.display_row(row))
                self.rows[index] = row
        bar.setValue(position)
        if self.job:
            self.pending_edits.update({row["id"]: row for row in rows[len(self.rows):]})
        if not self.refined:
            self.initial = list(rows)

    def persist_context(self):
        if self.session:
            self.session.metadata.update(terms=self.context.terms, presentation=self.context.presentation,
                                         presentation_title=self.context.title,
                                         presentation_keywords=self.context.keywords,
                                         recent=self.context.recent, rules=self.context.rules,
                                         bias=self.context.bias, replacements=self.context.replacements)
            self.session.save()
    def vocabulary(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Vocabulary and replacement rules")
        dialog.resize(650, 670)
        form = QFormLayout(dialog)
        context = self.context
        permanent = QPlainTextEdit("\n".join(self.permanent["terms"]))
        session = QPlainTextEdit("\n".join(context.terms if context else self.session_terms))
        extracted = (context.presentation if context else self.presentation_override
                     if self.presentation_override is not None else
                     list(dict.fromkeys(w for s in self.slides for w in s["keywords"])))
        presentation = QPlainTextEdit("\n".join(extracted))
        permanent_rules = QPlainTextEdit(json.dumps(self.permanent["corrections"], ensure_ascii=False, indent=2))
        rules = QPlainTextEdit(json.dumps(context.rules if context else self.session_rules, ensure_ascii=False, indent=2))
        active = QPlainTextEdit(context.active(context.processed)[0] if context else "")
        active.setReadOnly(True)
        bias = QCheckBox("Bias recognition with active vocabulary")
        bias.setChecked(context.bias if context else self.bias)
        replacements = QCheckBox("Enable automatic replacements")
        replacements.setChecked(context.replacements if context else self.replacements_enabled)

        def import_terms():
            path, _ = QFileDialog.getOpenFileName(dialog, "Import one term per line")
            if path:
                try:
                    permanent.appendPlainText(Path(path).read_text(encoding="utf-8-sig"))
                except Exception as exc:
                    self.warning(exc)

        form.addRow("Permanent terms", permanent)
        form.addRow(self.button("Import terms…", import_terms))
        form.addRow("Session terms", session)
        form.addRow("Presentation terms", presentation)
        form.addRow("Active hotwords", active)
        form.addRow("Permanent replacements (JSON)", permanent_rules)
        form.addRow("Session replacements (JSON)", rules)
        form.addRow(bias)
        form.addRow(replacements)
        self.dialog_buttons(dialog, form)

        def lines(edit):
            return list(dict.fromkeys(s.strip() for s in edit.toPlainText().splitlines() if s.strip()))

        while dialog.exec_():
            try:
                parsed = [json.loads(edit.toPlainText()) for edit in (permanent_rules, rules)]
                for group in parsed:
                    if not isinstance(group, dict) or any(not k.strip() or not isinstance(v, str)
                                                          for k, v in group.items()):
                        raise ValueError("Enter replacement rules as a JSON object of phrases and strings.")
                data = {"terms": lines(permanent), "corrections": parsed[0]}
                atomic_json(self.vocab_file, data)
                self.permanent = data
                self.bias, self.replacements_enabled = bias.isChecked(), replacements.isChecked()
                if context:
                    with context.lock:
                        context.permanent, context.terms, context.presentation = data, lines(session), lines(presentation)
                        context.rules, context.bias, context.replacements = parsed[1], self.bias, self.replacements_enabled
                        self.persist_context()
                else:
                    self.session_terms, self.session_rules = lines(session), parsed[1]
                    self.presentation_override = lines(presentation)
                break
            except (ValueError, OSError) as exc:
                self.warning(exc)

    def reopen(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open session metadata", self.output.text(),
                                              "Session metadata (session.json)")
        if not path:
            return
        try:
            session = Session(Path(path).parent)
            metadata = session.metadata
            self.language.setCurrentIndex(max(0, self.language.findData(metadata.get("language", "en"))))
            slides_path = session.path("slides.json")
            self.slides = json.loads(slides_path.read_text(encoding="utf-8")) if slides_path.exists() else []
            self.pdf = metadata.get("pdf", "")
            self.session = session
            self.text_timestamps.blockSignals(True)
            self.text_timestamps.setChecked(metadata.get("text_timestamps", True))
            self.text_timestamps.blockSignals(False)
            self.context = self.new_context()
            self.presentation_title.setText(metadata.get("presentation_title", ""))
            self.presentation_keywords.setText(", ".join(metadata.get("presentation_keywords", [])))
            self.set_presentation_context(self.context)
            for key in ("terms", "presentation", "recent", "rules", "bias", "replacements"):
                if key in metadata:
                    setattr(self.context, key, metadata[key])
            self.context.tracker.events = read_rows(session.path("slide_events.jsonl"))
            self.initial = self.corrected()
            self.refined = False
            turn_file = session.path("speakers.json")
            saved = json.loads(turn_file.read_text(encoding="utf-8")) if turn_file.exists() else []
            self.turns = saved if isinstance(saved, list) else saved["turns"]
            self.speaker_names = {} if isinstance(saved, list) else saved.get("names", {})
            self.speaker_versions()
            self.version.setCurrentText("Corrected")
            self.redraw(self.initial)
            self.populate_slides()
            self.prepare_player()
            self.source.setText(session.folder.name)
            self.set_busy(False)
        except Exception as exc:
            self.warning(exc)

    def source_for_session(self):
        if self.session.metadata["mode"] == "live":
            return str(self.session.path("audio.flac")), None
        return self.session.metadata["source"], self.session.metadata.get("stream")

    def speaker_versions(self):
        self.names_button.setEnabled(bool(self.turns))
        self.version.blockSignals(True)
        while self.version.count() > 3:
            self.version.removeItem(3)
        if self.turns:
            self.version.addItem("Corrected + speakers")
            if self.session.path("transcript_refined.jsonl").exists():
                self.version.addItem("Refined + speakers")
        self.version.blockSignals(False)

    def manage_speakers(self, focus=None):
        if not self.turns or self.job or self.speaker_process is not None:
            return
        examples = {}
        for turn in self.turns:
            key = turn["speaker"]
            old = examples.get(key)
            if old is None or turn["end"] - turn["start"] > old["end"] - old["start"]:
                examples[key] = turn
        suggestions = suggested_names(labelled_rows(self.corrected(self.refined), self.turns))
        dialog = QDialog(self)
        dialog.setWindowTitle("Manage speakers")
        form = QFormLayout(dialog)
        fields = {}
        timer = QTimer(dialog)
        timer.setSingleShot(True)
        timer.timeout.connect(self.player.pause)
        original_position = self.player.position()
        playing = self.player.playing
        self.player.pause()

        def preview(turn):
            self.player.pause()
            self.player.setPosition(round(turn["start"] * 1000))
            self.player.play()
            timer.start(max(1, min(6000, round((turn["end"] - turn["start"]) * 1000))))

        for key in sorted(examples):
            field = QLineEdit(self.speaker_names.get(key, ""))
            field.setPlaceholderText(key)
            fields[key] = field
            play = self.button("Play sample", lambda checked=False, k=key: preview(examples[k]))
            play.setAutoDefault(False)
            play.setEnabled(self.player.path is not None)
            line = self.line(field, play)
            if key in suggestions:
                name = suggestions[key]
                use = self.button(f"Use {name}", lambda checked=False, f=field, n=name: f.setText(n))
                use.setAutoDefault(False)
                use.setToolTip("Suggested from a spoken introduction. Check the sample before saving.")
                line.addWidget(use)
            form.addRow(key, line)
        self.dialog_buttons(dialog, form)
        if focus in fields:
            fields[focus].setFocus()
            fields[focus].selectAll()
        accepted = dialog.exec_()
        timer.stop()
        self.player.pause()
        self.player.setPosition(original_position)
        if playing:
            self.player.play()
        if not accepted:
            return
        names = {key: field.text().strip() for key, field in fields.items() if field.text().strip()}
        try:
            atomic_json(self.session.path("speakers.json"), {"turns": self.turns, "names": names})
        except OSError as exc:
            self.warning(exc)
            return
        self.speaker_names = names
        target = ("Refined" if self.refined else "Corrected") + " + speakers"
        if self.version.currentText() == target:
            self.switch_version(target)
        else:
            self.version.setCurrentText(target)

    def label_speakers(self):
        path, stream = self.source_for_session()
        if not path or not Path(path).is_file():
            path, stream = self.session.path("audio.flac"), None
        if not Path(path).is_file():
            self.warning("The recording or original media is missing.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Label speakers with Nemotron 3")
        form = QFormLayout(dialog)
        folder = QLineEdit(str(self.speaker_folder))
        folder.setMinimumWidth(360)
        device = QComboBox()
        device.addItems(["cpu", "cuda"])

        def browse():
            selected = QFileDialog.getExistingDirectory(dialog, "Local Nemotron 3 folder", folder.text())
            if selected:
                folder.setText(selected)

        form.addRow("Local model", self.line(folder, self.button("Browse…", browse)))
        form.addRow("Device", device)
        if self.speaker_names:
            form.addRow(QLabel("Running again replaces saved names because speaker numbers can change."))
        self.dialog_buttons(dialog, form)
        if not dialog.exec_():
            return
        selected = Path(folder.text().strip()).expanduser().resolve()
        if not all((selected / name).is_file() for name in MODEL_FILES):
            self.warning("Select the local Nemotron-3-Diarization folder containing " + ", ".join(MODEL_FILES))
            return
        self.speaker_folder = selected
        self.player.stop()
        self.speaker_cancelled = False
        self.speaker_error = ""
        self.pending_turns = []
        process = QProcess(self)
        self.speaker_process = process
        process.readyReadStandardOutput.connect(self.read_speaker_output)
        process.finished.connect(self.finish_speakers)
        process.errorOccurred.connect(self.speaker_process_error)
        self.set_busy(True)
        self.statusBar().showMessage("Loading Nemotron 3…")
        process.start(sys.executable, ["-u", str(PROJECT_ROOT / "diarization.py"), str(path),
                                       str(stream) if stream is not None else "", str(selected), device.currentText()])

    def speaker_process_error(self, error):
        if error == QProcess.FailedToStart:
            self.speaker_error = self.speaker_process.errorString()
            self.finish_speakers(1)

    def read_speaker_output(self):
        process = self.speaker_process
        while process.canReadLine():
            try:
                result = json.loads(bytes(process.readLine()))
            except ValueError:
                continue
            if "error" in result:
                self.speaker_error = result["error"]
            elif "turns" in result:
                self.pending_turns = result["turns"]
            elif "seconds" in result:
                self.statusBar().showMessage(
                    f"Labeling speakers · {stamp(result['seconds'])} / {stamp(result['duration'])}")

    def finish_speakers(self, code):
        self.read_speaker_output()
        process = self.speaker_process
        self.speaker_process = None
        self.set_busy(False)
        process.deleteLater()
        if not self.speaker_cancelled:
            try:
                if code or not self.pending_turns:
                    detail = self.speaker_error or bytes(process.readAllStandardError()).decode(errors="replace")[-500:]
                    raise RuntimeError(f"Speaker labelling failed. {detail or code}")
                atomic_json(self.session.path("speakers.json"), self.pending_turns)
                self.turns = self.pending_turns
                self.speaker_names = {}
                self.speaker_versions()
                self.version.setCurrentText(("Refined" if self.refined else "Corrected") + " + speakers")
            except (OSError, ValueError, RuntimeError) as exc:
                self.warning(exc)
        if getattr(self, "close_after_job", False):
            self.close()

    def refine(self):
        try:
            path, stream = self.source_for_session()
            if not path or not Path(path).is_file():
                raise ValueError("The original media or recording is missing.")
            streams, duration = media_info(path)
            settings = self.selected_settings()
            corrections = [e for e in self.corrections() if not e.get("refined")]
            self.session.begin_refinement()
            self.set_presentation_context(self.context)
            self.persist_context()
            self.start_job(settings, path, streams[0][0] if stream is None else stream, duration,
                           refinement={"initial": self.initial, "corrections": corrections})
        except Exception as exc:
            self.warning(exc)

    def switch_version(self, name):
        if self.session and not self.job:
            if name.startswith("Refined"):
                rows = self.corrected(True)
            elif name == "Initial":
                rows = [{"text": row["raw_text"], **{k: v for k, v in row.items() if k != "text"}}
                        for row in read_rows(self.session.path("transcript_raw.jsonl"))]
            else:
                rows = self.corrected()
            self.refined = name.startswith("Refined")
            if name.endswith(" + speakers"):
                rows = labelled_rows(rows, self.turns, self.speaker_names)
            self.redraw(rows)

    def set_text_timestamps(self, enabled):
        if self.session is None or self.job:
            return
        try:
            self.session.metadata["text_timestamps"] = enabled
            self.session.write_text(self.corrected())
            self.session.write_text(self.corrected(True), refined=True)
            self.session.save()
        except (OSError, ValueError) as exc:
            self.warning(exc)

    def save_export(self):
        if not self.rows:
            self.warning("There are no segments in the selected transcript.")
            return
        filters = {"Timestamped text (*.txt)": "timestamped", "Plain text (*.txt)": "plain",
                   "JSON Lines (*.jsonl)": "jsonl", "Subtitles (*.srt)": "srt", "Markdown (*.md)": "markdown"}
        preferred = ("Timestamped text (*.txt)" if self.text_timestamps.isChecked()
                     else "Plain text (*.txt)")
        path, selected = QFileDialog.getSaveFileName(self, "Export the displayed transcript", "",
                                                       ";;".join(filters), preferred)
        if path:
            try:
                extension = selected.split("*")[-1].rstrip(")")
                target = Path(path)
                if not target.suffix:
                    target = target.with_suffix(extension)
                titles = {s["slide_number"]: s["title"] for s in self.slides}
                if target.resolve().parent == self.session.folder.resolve() and target.exists():
                    raise ValueError("Choose a new filename to protect the session files.")
                target.write_text(export(self.rows, filters[selected], titles=titles or None), encoding="utf-8")
            except Exception as exc:
                self.warning(exc)

    def prepare_player(self):
        self.player.clear()
        path, stream = self.source_for_session()
        if not path or not Path(path).is_file():
            path, stream = self.session.path("audio.flac"), None
        if Path(path).is_file():
            self.player.load(path, stream)

    def play(self):
        if self.player.path is None:
            self.warning("The session audio could not be found.")
        elif self.player.playing:
            self.player.pause()
        else:
            self.player.play()

    def player_position(self, milliseconds):
        if not self.seek.isSliderDown():
            self.seek.setValue(milliseconds)
        self.position.setText(stamp(milliseconds / 1000))

    def seek_segment(self, cursor=None):
        if self.job or not self.rows:
            return
        cursor = cursor if isinstance(cursor, QTextCursor) else self.transcript.textCursor()
        self.player.setPosition(round(self.rows[cursor.blockNumber()]["start"] * 1000))

    def closeEvent(self, event):
        if self.job or self.speaker_process is not None:
            self.close_after_job = True
            self.stop()
            event.ignore()
        else:
            self.player.stop()
            super().closeEvent(event)
