"""Tkinter front end. All widget access stays on the Tk event loop."""
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from uuid import uuid4

from app_paths import cache_folder, model_history, remember_models, save_cache, session_folder
from diarization import MODEL_FILES, labelled_rows, suggested_names
from live import devices
from media import media_info
from session import Session, append, atomic_json, export, read_rows, stamp
from slides import pdf_slides
from transcription import DEMO_MODEL, LANGUAGE_CODES, MODELS_DIR, PROJECT_ROOT, Engine, Settings, local_model_path
from vocabulary import Context, corrected_rows, correction_time, load_hotwords
from worker import Job


def choose_folder(field):
    folder = filedialog.askdirectory(initialdir=field.get() or None)
    if folder:
        field.set(folder)


def read_json(path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def language_options():
    names = {
        "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "as": "Assamese", "az": "Azerbaijani",
        "ba": "Bashkir", "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "bo": "Tibetan",
        "br": "Breton", "bs": "Bosnian", "ca": "Catalan", "cs": "Czech", "cy": "Welsh",
        "da": "Danish", "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
        "et": "Estonian", "eu": "Basque", "fa": "Persian", "fi": "Finnish", "fo": "Faroese",
        "fr": "French", "gl": "Galician", "gu": "Gujarati", "ha": "Hausa", "haw": "Hawaiian",
        "he": "Hebrew", "hi": "Hindi", "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian",
        "hy": "Armenian", "id": "Indonesian", "is": "Icelandic", "it": "Italian", "ja": "Japanese",
        "jw": "Javanese", "ka": "Georgian", "kk": "Kazakh", "km": "Khmer", "kn": "Kannada",
        "ko": "Korean", "la": "Latin", "lb": "Luxembourgish", "ln": "Lingala", "lo": "Lao",
        "lt": "Lithuanian", "lv": "Latvian", "mg": "Malagasy", "mi": "Maori", "mk": "Macedonian",
        "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "mt": "Maltese",
        "my": "Burmese", "ne": "Nepali", "nl": "Dutch", "nn": "Norwegian Nynorsk", "no": "Norwegian",
        "oc": "Occitan", "pa": "Punjabi", "pl": "Polish", "ps": "Pashto", "pt": "Portuguese",
        "ro": "Romanian", "ru": "Russian", "sa": "Sanskrit", "sd": "Sindhi", "si": "Sinhala",
        "sk": "Slovak", "sl": "Slovenian", "sn": "Shona", "so": "Somali", "sq": "Albanian",
        "sr": "Serbian", "su": "Sundanese", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil",
        "te": "Telugu", "tg": "Tajik", "th": "Thai", "tk": "Turkmen", "tl": "Filipino",
        "tr": "Turkish", "tt": "Tatar", "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek",
        "vi": "Vietnamese", "yi": "Yiddish", "yo": "Yoruba", "zh": "Chinese", "yue": "Cantonese",
    }
    return [f"{names[code]} ({code})" for code in LANGUAGE_CODES]


class Window(tk.Tk):
    def __init__(self, model=None, device="cpu"):
        super().__init__()
        self.title("Presentation Transcriber Â· Tk")
        self.geometry("1120x780")
        self.minsize(960, 650)
        self.engine = Engine()
        self.session = self.context = self.job = None
        self.events = Queue()
        self.speaker_stop = None
        self.closing = False
        self.rows = []
        self.turns, self.names = [], {}
        self.media, self.pdf, self.slides = "", "", []
        self.streams = []
        self.next_terms, self.next_rules = [], {}
        self.duration = 0
        self.locked = []
        choices = []
        for item in [*model_history(), DEMO_MODEL,
                     *(sorted(MODELS_DIR.iterdir()) if MODELS_DIR.is_dir() else [])]:
            try:
                choices.append(str(local_model_path(item)))
            except (OSError, ValueError):
                continue
        self.models = list(dict.fromkeys(choices))
        self.model = tk.StringVar(value=model or (self.models[0] if self.models else ""))
        self.device = tk.StringVar(value=device)
        self.mode = tk.StringVar(value="Media file")
        self.source = tk.StringVar(value="Choose a recording")
        self.output = tk.StringVar(value=str(session_folder()))
        self.title_field, self.keywords = tk.StringVar(), tk.StringVar()
        self.version = tk.StringVar(value="Corrected")
        self.timestamps = tk.BooleanVar(value=True)
        self.follow = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Ready")
        self.preview = tk.StringVar()
        self.slide_info = tk.StringVar(value="No slides attached")
        self.options = dict(beam=3, window=12, refresh=2, file_window=24, budget=96,
                            compute="", vad=True, words=True, copy=False, tracking=True, ocr=False, offset=0)
        self.speaker_path = MODELS_DIR / "Nemotron-3-Diarization"
        self.build()
        self.busy(False)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(100, self.poll)

    def report_callback_exception(self, error, value, traceback):
        messagebox.showerror("Presentation Transcriber", str(value), parent=self)

    def build(self):
        style = ttk.Style(self)
        style.configure("Heading.TLabel", font=("Segoe UI Semibold", 16))
        style.configure("Action.TButton", padding=(12, 5))
        style.configure("Muted.TLabel", foreground="#495e73")
        body = ttk.Frame(self, padding=(18, 12))
        body.pack(fill="both", expand=True)

        def line():
            frame = ttk.Frame(body)
            frame.pack(fill="x", pady=4)
            return frame

        def put(widget, stretch=False, lock=True):
            widget.pack(side="left", padx=(0, 7), expand=stretch, fill="x" if stretch else "none")
            if lock:
                self.locked.append(widget)
            return widget

        def label(frame, text):
            put(ttk.Label(frame, text=text), lock=False)

        top = line()
        ttk.Label(top, text="Presentation Transcriber", style="Heading.TLabel").pack(side="left")
        ttk.Button(top, text="Vocabulary", command=self.vocabulary).pack(side="right", padx=4)
        for text, action in [("Settings", self.settings), ("Reopen session", self.reopen)]:
            button = ttk.Button(top, text=text, command=action)
            button.pack(side="right", padx=4)
            self.locked.append(button)
        src = line()
        mode = put(ttk.Combobox(src, textvariable=self.mode, state="readonly",
                                values=["Media file", "Live recording"], width=16))
        mode.bind("<<ComboboxSelected>>", lambda e: self.source_changed())
        self.browse = put(ttk.Button(src, text="Open media", command=self.open_media))
        put(ttk.Label(src, textvariable=self.source, width=24, style="Muted.TLabel"), True, False)
        label(src, "Audio")
        self.input = put(ttk.Combobox(src, state="readonly", width=30), True)
        setup = line()
        label(setup, "Model")
        self.model_box = put(ttk.Combobox(setup, textvariable=self.model, values=self.models, width=34), True)
        put(ttk.Button(setup, text="Browse", command=lambda: choose_folder(self.model)))
        label(setup, "Device")
        put(ttk.Combobox(setup, textvariable=self.device, values=["cpu", "cuda"], width=7, state="readonly"))
        label(setup, "Language")
        self.language = put(ttk.Combobox(setup, values=language_options(), width=20, state="readonly"))
        self.language.current(LANGUAGE_CODES.index("en"))
        dest = line()
        label(dest, "Output")
        put(ttk.Entry(dest, textvariable=self.output), True)
        put(ttk.Button(dest, text="Browse", command=lambda: choose_folder(self.output)))
        put(ttk.Checkbutton(dest, text="Timestamps in saved text", variable=self.timestamps,
                            command=self.change_format))
        fields = line()
        for title, var in [("Presentation title", self.title_field), ("Keywords (comma-separated)", self.keywords)]:
            label(fields, title)
            field = put(ttk.Entry(fields, textvariable=var, width=32), True, False)
            for trigger in ("<Return>", "<FocusOut>"):
                field.bind(trigger, lambda e: self.update_context())
        deck = line()
        put(ttk.Button(deck, text="Load PDF", command=self.load_pdf))
        put(ttk.Button(deck, text="Clear PDF", command=lambda: self.set_slides("", [])))
        self.slide = put(ttk.Combobox(deck, state="readonly", width=11), lock=False)
        self.slide.bind("<<ComboboxSelected>>", self.manual_slide)
        put(ttk.Label(deck, textvariable=self.slide_info, style="Muted.TLabel", width=50), True, False)
        ttk.Separator(body).pack(fill="x", pady=7)
        bar = line()
        put(ttk.Button(bar, text="Start", style="Action.TButton", command=self.start))
        self.stop_button = put(ttk.Button(bar, text="Stop / Cancel", command=self.stop), lock=False)
        self.refine_button = put(ttk.Button(bar, text="Refine", command=lambda: self.start(True)))
        self.label_button = put(ttk.Button(bar, text="Label speakers", command=self.label_speakers))
        self.names_button = put(ttk.Button(bar, text="Manage speakers", command=self.manage_speakers))
        self.versions = put(ttk.Combobox(bar, textvariable=self.version, width=22, state="readonly"), True)
        self.versions.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        self.export_button = put(ttk.Button(bar, text="Export", command=self.save_export), lock=False)
        tools = line()
        self.search = put(ttk.Entry(tools), True, False)
        self.search.bind("<Return>", self.find)
        put(ttk.Button(tools, text="Find next", command=self.find), lock=False)
        put(ttk.Button(tools, text="Correct selection", command=self.correct), lock=False)
        put(ttk.Checkbutton(tools, text="Auto-scroll", variable=self.follow), lock=False)
        foot = ttk.Frame(body)
        foot.pack(side="bottom", fill="x", pady=(6, 0))
        ttk.Label(foot, textvariable=self.preview, wraplength=900, style="Muted.TLabel").pack(anchor="w")
        ttk.Label(foot, textvariable=self.status, width=1).pack(fill="x", pady=3)
        self.progress = ttk.Progressbar(foot)
        self.progress.pack(fill="x")
        panel = ttk.Frame(body)
        panel.pack(fill="both", expand=True)
        self.text = tk.Text(panel, wrap="word", font=("Segoe UI", 11), padx=14, pady=10,
                            spacing3=7, state="disabled", relief="flat", exportselection=False,
                            foreground="#192d40", background="white")
        scroll = ttk.Scrollbar(panel, command=self.text.yview)
        scroll.pack(side="right", fill="y")
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(fill="both", expand=True)
        self.text.tag_configure("prefix", foreground="#315f85", font=("Segoe UI Semibold", 10))
        self.text.bind("<Button-3>", lambda e: self.correct() if self.text.tag_ranges("sel") else None)

    def busy(self, active):
        for widget in self.locked:
            widget.state(["disabled" if active else "!disabled"])
        self.stop_button.state(["!disabled" if active else "disabled"])
        if not active:
            self.browse.state(["disabled" if self.mode.get() == "Live recording" else "!disabled"])
            versions = ["Corrected", "Initial"]
            if self.session and self.session.path("transcript_refined.jsonl").exists():
                versions.append("Refined")
            if self.turns:
                versions += [v + " + speakers" for v in versions if v != "Initial"]
            self.versions.configure(values=versions)
            if not self.turns:
                self.names_button.state(["disabled"])
            if not self.session or self.session.metadata.get("refinement_status") == "complete":
                self.refine_button.state(["disabled"])
            if not self.session:
                self.label_button.state(["disabled"])

    def open_media(self, path=None):
        path = path or filedialog.askopenfilename(title="Open media")
        if path:
            streams, duration = media_info(path)
            self.media, self.duration = str(Path(path).resolve()), duration
            self.mode.set("Media file")
            self.source.set(Path(path).name)
            self.set_inputs(streams)

    def set_inputs(self, streams):
        self.streams = streams
        self.input.set("")
        self.input.configure(values=[f"{i} Â· {name}" if i is not None else name for i, name in streams])
        if streams:
            self.input.current(0)

    def source_changed(self):
        self.set_inputs([])
        self.busy(False)
        if self.mode.get() == "Live recording":
            self.source.set("Windows playback audio")
            self.set_inputs([(None, "Default playback device"), *devices()[1]])
        elif self.media:
            self.open_media(self.media)
        else:
            self.source.set("Choose a recording")

    def load_pdf(self):
        path = filedialog.askopenfilename(filetypes=[("Slides", "*.pdf")])
        if path:
            self.set_slides(path, pdf_slides(path, self.options["offset"], self.options["ocr"]))

    def set_slides(self, path, slides):
        self.pdf, self.slides = path, slides
        self.slide.configure(values=["Unknown"] + [str(s["slide_number"]) for s in slides])
        self.slide.current(0)
        self.slide_info.set(f"{Path(path).name} Â· {len(slides)} slides" if path else "No slides attached")

    def show_slide(self, number):
        item = next((s for s in self.slides if s["slide_number"] == number), None)
        self.slide.set(str(number) if item else "Unknown")
        self.slide_info.set((item["title"] + " Â· " + ", ".join(item["keywords"][:6]))[:110]
                            if item else f"{len(self.slides)} slides")

    def manual_slide(self, event):
        number = int(self.slide.get()) if self.slide.current() > 0 else None
        self.show_slide(number)
        if self.job:
            with self.context.lock:
                seconds = self.context.captured if self.job.live else self.context.processed
                change = self.context.tracker.select(seconds, number, "manual")
                if change:
                    append(self.session.path("slide_events.jsonl"), change)

    def settings(self):
        dialog = tk.Toplevel(self)
        dialog.title("Transcription settings")
        dialog.transient(self)
        dialog.grab_set()
        fields = {}
        ranges = {"beam": ("Beam size", 1, 10), "window": ("Live window (s)", 4, 30),
                  "refresh": ("Live refresh (s)", 1, 8), "file_window": ("Max file window (s)", 5, 30),
                  "budget": ("Hotword budget", 8, 144), "offset": ("Slide number offset", -1000, 1000)}
        for i, (key, (label, low, high)) in enumerate(ranges.items()):
            ttk.Label(dialog, text=label).grid(row=i, column=0, sticky="w", padx=12, pady=4)
            fields[key] = tk.StringVar(value=str(self.options[key]))
            ttk.Spinbox(dialog, from_=low, to=high, textvariable=fields[key], width=12).grid(row=i, column=1, padx=12)
        ttk.Label(dialog, text="Compute type").grid(row=6, column=0, sticky="w", padx=12)
        fields["compute"] = tk.StringVar(value=self.options["compute"])
        ttk.Combobox(dialog, textvariable=fields["compute"], values=["", "float16", "int8", "float32", "int8_float16"],
                     width=12).grid(row=6, column=1, padx=12)
        for i, (key, label) in enumerate([("vad","Voice activity detection"), ("words","Word timestamps"),
                                          ("copy","Save extracted FLAC"), ("tracking","Automatic slide tracking"),
                                          ("ocr","OCR when loading image-only slides")], 7):
            fields[key] = tk.BooleanVar(value=self.options[key])
            ttk.Checkbutton(dialog, text=label, variable=fields[key]).grid(row=i, column=0, columnspan=2,
                                                                         sticky="w", padx=12, pady=3)

        cache = tk.StringVar(value=str(cache_folder()))
        ttk.Label(dialog, text="Model cache").grid(row=12, column=0, sticky="w", padx=12)
        ttk.Entry(dialog, textvariable=cache, width=36).grid(row=12, column=1, padx=4)
        ttk.Button(dialog, text="Browse", command=lambda: choose_folder(cache)).grid(row=12, column=2, padx=8)

        def save():
            values = {key: field.get() for key, field in fields.items()}
            for key, (label, low, high) in ranges.items():
                try:
                    values[key] = int(values[key])
                    if not low <= values[key] <= high:
                        raise ValueError
                except ValueError:
                    messagebox.showerror("Settings", f"{label} must be between {low} and {high}.", parent=dialog)
                    return
            if values["window"] < 2 * values["refresh"]:
                messagebox.showerror("Settings", "Live window must cover two refresh intervals.", parent=dialog)
                return
            try:
                save_cache(cache.get())
            except (OSError, ValueError) as exc:
                messagebox.showerror("Settings", str(exc), parent=dialog)
                return
            self.options.update(values)
            dialog.destroy()
        ttk.Button(dialog, text="Save settings", command=save).grid(row=13, columnspan=3, pady=12)

    def vocabulary(self):
        dialog = tk.Toplevel(self)
        dialog.title("Vocabulary and replacement rules")
        dialog.transient(self)
        dialog.grab_set()
        path = PROJECT_ROOT / "vocabulary.json"
        permanent = read_json(path, {"terms": [], "corrections": {}})
        ctx = self.context
        tabs = ttk.Notebook(dialog)
        tabs.pack(fill="both", expand=True, padx=12, pady=10)

        def editor(label, value):
            field = tk.Text(tabs, width=62, height=13, padx=8, pady=8, wrap="word")
            field.insert("1.0", value)
            tabs.add(field, text=label)
            return field

        persistent = editor("Permanent terms", "\n".join(permanent["terms"]))
        terms = editor("Session terms", "\n".join(ctx.terms if ctx else self.next_terms))
        shared = editor("Permanent rules", json.dumps(permanent["corrections"], ensure_ascii=False, indent=2))
        rules = editor("Session rules", json.dumps(ctx.rules if ctx else self.next_rules, ensure_ascii=False, indent=2))
        if ctx:
            editor("Active hotwords", ctx.active(ctx.processed)[0]).configure(state="disabled")
        ttk.Label(dialog, text='Use one term per line. Enter rules as JSON, e.g. {"old": "new"}.').pack(padx=12)

        def read_rules(field):
            group = json.loads(field.get("1.0", "end").strip() or "{}")
            if not isinstance(group, dict) or any(not k.strip() or not isinstance(v, str) for k, v in group.items()):
                raise ValueError("Enter rules as a JSON object containing pairs of phrases.")
            return group

        def lines(field):
            return list(dict.fromkeys(s.strip() for s in field.get("1.0", "end").splitlines() if s.strip()))

        def save():
            data = dict(terms=lines(persistent), corrections=read_rules(shared))
            terms_list, replacements = lines(terms), read_rules(rules)
            atomic_json(path, data)
            if ctx:
                with ctx.lock:
                    ctx.permanent, ctx.terms, ctx.rules = data, terms_list, replacements
                    self.update_context(True)
            else:
                self.next_terms, self.next_rules = terms_list, replacements
            dialog.destroy()
        ttk.Button(dialog, text="Save vocabulary", command=save).pack(pady=12)

    def update_context(self, force=False):
        if self.job is None and not force:
            return
        ctx = self.context
        title = self.title_field.get().strip()
        keywords = [x.strip() for x in self.keywords.get().split(",") if x.strip()]
        with ctx.lock:
            if not force and (title, keywords) == (ctx.title, ctx.keywords):
                return
            ctx.title, ctx.keywords = title, keywords
            self.session.metadata.update(presentation_title=title, presentation_keywords=keywords,
                                         recent=ctx.recent, rules=ctx.rules, terms=ctx.terms,
                                         presentation=ctx.presentation, bias=ctx.bias, replacements=ctx.replacements)
            self.session.save()

    def start(self, refine=False):
        if self.job or self.speaker_stop:
            return
        options = self.options
        model = str(local_model_path(self.model.get()))
        self.models = [model] + [path for path in self.models if path != model]
        remember_models(self.models)
        self.model_box.configure(values=self.models)
        language = LANGUAGE_CODES[self.language.current()]
        settings = Settings(model, self.device.get(), options["compute"].strip(), options["beam"],
                            options["vad"], options["words"], language)
        permanent = read_json(PROJECT_ROOT / "vocabulary.json", {"terms": [], "corrections": {}})
        defaults = load_hotwords(PROJECT_ROOT / "hotwords.txt")
        live = not refine and self.mode.get() == "Live recording"
        refinement = None
        if refine:
            path, stream = self.recording_path()
            streams, duration = media_info(path)
            if stream is None:
                stream = streams[0][0]
            refinement = {"initial": corrected_rows(self.session), "corrections": [
                e for e in read_rows(self.session.path("corrections.jsonl")) if not e.get("refined")]}
            self.session.begin_refinement()
            self.session.metadata.update(refinement_model_path=model, refinement_language=language)
            self.context.permanent = permanent
            self.context.budget = options["budget"]
            self.context.tracker.enabled = options["tracking"]
        else:
            if self.input.current() < 0 or (not live and not self.media):
                raise ValueError("Choose a media file or live playback device first.")
            path, duration = (None, 0) if live else (self.media, self.duration)
            stream = self.streams[self.input.current()][0]
            session = Session(Path(self.output.get()), dict(mode="live" if live else "file", source=path,
                stream=stream, pdf=self.pdf, status="running", language=language, model_path=model,
                text_timestamps=self.timestamps.get()))
            atomic_json(session.path("slides.json"), self.slides)
            self.context = Context(session, permanent, self.slides, options["tracking"], options["budget"])
            self.context.terms, self.context.rules = self.next_terms, self.next_rules
            self.next_terms, self.next_rules = [], {}
            self.session = session
            self.turns, self.names = [], {}
            if self.slide.current() > 0:
                event = self.context.tracker.select(0, int(self.slide.get()), "manual")
                append(session.path("slide_events.jsonl"), event)
        self.context.default_hotwords = defaults
        self.context.processed = 0
        self.update_context(True)
        self.version.set("Refined" if refine else "Corrected")
        self.clear_text()
        self.preview.set("")
        self.progress["value"] = 0
        self.status.set("Starting transcription…")
        self.job = Job(self.engine, self.context, settings, path, stream, duration, live, refinement,
                       options["window" if live else "file_window"], options["refresh"],
                       options["copy"] and not live and not refine, notify=self.notify)
        self.busy(True)
        Thread(target=self.job.run).start()

    def recording_path(self):
        info = self.session.metadata
        if info["mode"] == "file" and info.get("source") and Path(info["source"]).is_file():
            return info["source"], info.get("stream")
        path = self.session.path("audio.flac")
        if not path.is_file():
            raise ValueError("The original media and session audio are unavailable.")
        return str(path), None

    def stop(self):
        if self.job:
            self.job.stop.set()
        if self.speaker_stop:
            self.speaker_stop.set()
        self.stop_button.state(["disabled"])
        self.status.set("Stopping…")

    def close(self):
        if self.job or self.speaker_stop:
            self.closing = True
            self.stop()
        else:
            self.destroy()

    def notify(self, kind, *args):
        self.events.put((kind, args))

    def poll(self):
        try:
            for _ in range(100):
                try:
                    kind, args = self.events.get_nowait()
                except Empty:
                    break
                if kind == "segment":
                    if not self.rows or args[0]["id"] > self.rows[-1]["id"]:
                        self.add_row(args[0])
                elif kind == "provisional":
                    self.preview.set(args[0][-240:])
                elif kind == "progress":
                    seconds, elapsed = args
                    self.progress["value"] = min(100, 100 * seconds / max(self.job.duration, 1))
                    self.status.set(f"{stamp(seconds)} / {stamp(self.job.duration)} · {seconds/max(elapsed, .01):.1f}×")
                elif kind == "result":
                    self.finished(*args)
                elif kind == "speaker_progress":
                    self.status.set(f"Labelling speakers · {stamp(args[0])} / {stamp(args[1])}")
                    self.progress["value"] = 100 * args[0] / max(args[1], 1)
                elif kind == "speakers":
                    self.finish_speakers(*args)
            if self.job:
                ctx = self.context
                if self.job.preparing:
                    self.status.set(self.job.preparation_status())
                elif self.job.live:
                    action = "Recording only" if ctx.capture_only else ("Draining" if self.job.stop.is_set() else "Live")
                    self.status.set(f"{action} · {stamp(ctx.captured)} · Backlog {max(0,ctx.captured-ctx.processed):.1f}s")
                    self.progress["value"] = min(100, ctx.level * 100)
                if self.slides and ctx.slides == self.slides:
                    with ctx.lock:
                        number, _ = ctx.tracker.at(ctx.captured if self.job.live else ctx.processed)
                    if str(number or "Unknown") != self.slide.get():
                        self.show_slide(number)
        finally:
            if self.closing and not self.job and not self.speaker_stop:
                self.destroy()
            else:
                self.after(100, self.poll)

    def finished(self, status, message):
        refined = self.job.refined is not None
        self.job = None
        self.preview.set("")
        self.session.metadata["refinement_status" if refined else "status"] = status
        self.busy(False)
        self.session.save()
        self.status.set(f"{status.capitalize()} · {self.session.folder}")
        if status == "complete":
            self.progress["value"] = 100
            if refined:
                pending = read_json(self.session.path("refinement_review.json"), [])
                if pending:
                    message = f"{len(pending)} corrections need review. See refinement_review.json."
        if message and not self.closing:
            messagebox.showwarning("Transcription", message, parent=self)

    def clear_text(self):
        self.rows = []
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def add_row(self, row, scroll=True):
        self.text.configure(state="normal")
        if self.rows:
            self.text.insert("end", "\n")
        self.rows.append(row)
        prefix = [stamp(row["start"])]
        if row.get("slide") is not None:
            prefix.append(f"Slide {row['slide']}")
        if row.get("speaker"):
            prefix.append(row["speaker"])
        self.text.insert("end", " · ".join(prefix) + "   ", "prefix")
        self.text.insert("end", row["text"], ())
        self.text.configure(state="disabled")
        if scroll and self.follow.get():
            self.text.see("end")

    def redraw(self):
        if not self.session:
            return
        version = self.version.get()
        if version == "Initial":
            rows = read_rows(self.session.path("transcript_raw.jsonl"))
            for row in rows:
                row["text"] = row["raw_text"]
        else:
            rows = corrected_rows(self.session, version.startswith("Refined"))
        if version.endswith(" + speakers"):
            rows = labelled_rows(rows, self.turns, self.names)
        self.clear_text()
        for row in rows:
            self.add_row(row, False)

    def find(self, event=None):
        term = self.search.get()
        if term:
            pos = self.text.search(term, "insert +1c", nocase=True)
            if pos:
                self.text.tag_remove("sel", "1.0", "end")
                self.text.tag_add("sel", pos, f"{pos}+{len(term)}c")
                self.text.mark_set("insert", pos)
                self.text.see(pos)

    def correct(self):
        if self.version.get() not in ("Corrected", "Refined") or self.speaker_stop:
            raise ValueError("Select the Corrected or Refined transcript to edit a word.")
        selection = self.text.tag_ranges("sel")
        if not selection:
            raise ValueError("Select words within a transcript segment.")
        first, last = selection
        index = int(self.text.index(first).split(".")[0]) - 1
        if index >= len(self.rows) or self.text.compare(last, ">", f"{first} lineend"):
            raise ValueError("Choose words in one segment.")
        row = self.rows[index]
        original = self.text.get(first, last)
        position = len(row["text"]) - len(self.text.get(first, f"{first} lineend"))
        if position < 0 or not original.strip() or row["text"][position:position+len(original)] != original:
            raise ValueError("Choose words after the timestamp.")
        refined = self.version.get() == "Refined"
        replacement = simpledialog.askstring("Correct selection", "Replacement and session hotword",
                                             initialvalue=original, parent=self)
        if not replacement or not replacement.strip() or original == replacement.strip():
            return
        start, end = correction_time(row, position, len(original))
        event = dict(event_id=uuid4().hex, refined=refined, segment_id=row["id"], position=position,
                     start=start, end=end, before=row["text"], segment_raw=row["raw_text"],
                     original=original, replacement=replacement.strip(), selected=True, earlier=False,
                     automatic_replacement=False, add_hotword=True, remember=False)
        if refined:
            event["refinement_attempt"] = self.session.metadata.get("refinement_attempt")
        scroll = self.text.yview()[0]
        with self.context.lock:
            append(self.session.path("corrections.jsonl"), event)
            self.context.recent.insert(0, replacement.strip())
            self.update_context(True)
            self.redraw()
            self.session.write_text(self.rows, refined)
        self.text.yview_moveto(scroll)

    def change_format(self):
        if self.session:
            self.session.metadata["text_timestamps"] = self.timestamps.get()
            for refined in (False, True):
                self.session.write_text(corrected_rows(self.session, refined), refined)
            self.session.save()

    def reopen(self):
        path = filedialog.askopenfilename(title="Reopen session", filetypes=[("Session", "session.json")])
        if not path:
            return
        session = Session(Path(path).parent)
        info = session.metadata
        slides = read_json(session.path("slides.json"), [])
        saved = read_json(session.path("speakers.json"), [])
        ctx = Context(session, read_json(PROJECT_ROOT / "vocabulary.json", {}), slides,
                      self.options["tracking"], self.options["budget"])
        ctx.title = info.get("presentation_title", "")
        ctx.keywords = info.get("presentation_keywords", [])
        ctx.default_hotwords = load_hotwords(PROJECT_ROOT / "hotwords.txt")
        ctx.tracker.events = sorted(read_rows(session.path("slide_events.jsonl")), key=lambda e:e["timestamp"])
        for key in ("recent", "terms", "presentation", "rules", "bias", "replacements"):
            if key in info:
                setattr(ctx, key, info[key])
        self.context, self.session = ctx, session
        self.turns = saved if isinstance(saved, list) else saved["turns"]
        self.names = {} if isinstance(saved, list) else saved.get("names", {})
        self.set_slides(info.get("pdf") or "", slides)
        self.title_field.set(info.get("presentation_title", ""))
        self.keywords.set(", ".join(info.get("presentation_keywords", [])))
        self.timestamps.set(info.get("text_timestamps", True))
        code = info.get("language","en")
        self.language.current(LANGUAGE_CODES.index(code) if code in LANGUAGE_CODES else LANGUAGE_CODES.index("en"))
        self.version.set("Corrected")
        self.redraw()
        self.busy(False)
        self.status.set(f"Session · {session.folder}")
        self.progress["value"] = 0

    def save_export(self):
        if not self.rows:
            raise ValueError("There are no transcript segments to export.")
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[
            ("Text", "*.txt"), ("Markdown", "*.md"), ("Subtitles", "*.srt"), ("JSON Lines", "*.jsonl")])
        if path:
            target = Path(path).resolve()
            if target.parent == self.session.folder.resolve() and target.exists():
                raise ValueError("Choose a new filename to protect session files.")
            fmt = {".md":"markdown", ".srt":"srt", ".jsonl":"jsonl"}.get(
                target.suffix.lower(), "timestamped" if self.timestamps.get() else "plain")
            titles = {s["slide_number"]:s["title"] for s in self.context.slides}
            target.write_text(export(self.rows, fmt, titles=titles or None), encoding="utf-8")

    def label_speakers(self):
        source, index = self.recording_path()
        dialog = tk.Toplevel(self)
        dialog.title("Label speakers with Nemotron 3")
        dialog.transient(self)
        dialog.grab_set()
        model = tk.StringVar(value=str(self.speaker_path))
        device = tk.StringVar(value="cpu")
        ttk.Entry(dialog, textvariable=model, width=57).grid(row=0, column=0, padx=12, pady=12)
        ttk.Button(dialog, text="Browse", command=lambda: choose_folder(model)).grid(row=0, column=1, padx=8)
        ttk.Combobox(dialog, state="readonly", values=["cpu","cuda"], textvariable=device).grid(
            row=1, column=0, sticky="w", padx=12)
        if self.names:
            ttk.Label(dialog, text="Running again replaces saved speaker names.").grid(row=2, columnspan=2)

        def run():
            folder = Path(model.get()).expanduser().resolve()
            if not all((folder/name).is_file() for name in MODEL_FILES):
                messagebox.showerror("Model", "Choose the local Nemotron 3 diarisation folder.", parent=dialog)
                return
            self.speaker_path = folder
            command = [sys.executable, "-u", str(PROJECT_ROOT / "diarization.py"), source,
                       str(index) if index is not None else "", str(folder), device.get()]
            dialog.destroy()
            self.busy(True)
            self.status.set("Loading Nemotron 3…")
            self.speaker_stop = Event()
            Thread(target=self.detect, args=(command,self.speaker_stop)).start()

        ttk.Button(dialog, text="Label speakers", command=run).grid(row=3, columnspan=2, pady=12)

    def detect(self, command, stop):
        turns, error = [], ""
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
                def cancel():
                    stop.wait()
                    if process.poll() is None:
                        process.kill()
                watcher = Thread(target=cancel)
                watcher.start()
                try:
                    for line in process.stdout:
                        try:
                            result = json.loads(line)
                        except ValueError:
                            continue
                        if "seconds" in result:
                            self.notify("speaker_progress", result["seconds"], result["duration"])
                        elif "error" in result:
                            error = result["error"]
                        elif "turns" in result:
                            turns = result["turns"]
                    if process.wait() or not turns:
                        error = error or "Speaker labelling failed. Check the optional dependencies."
                finally:
                    cancelled = stop.is_set()
                    stop.set()
                    watcher.join()
                if cancelled:
                    turns, error = [], ""
        except Exception as exc:
            error = str(exc)
        self.notify("speakers", turns, error)

    def finish_speakers(self, turns, error):
        self.speaker_stop = None
        self.busy(False)
        if error:
            self.status.set("Speaker labelling failed")
            if not self.closing:
                messagebox.showerror("Speaker labelling", error, parent=self)
        elif turns:
            atomic_json(self.session.path("speakers.json"), turns)
            self.turns, self.names = turns, {}
            self.busy(False)
            self.show_names()
            self.status.set(f"Speaker labels saved · {self.session.folder}")
        else:
            self.status.set("Speaker labelling cancelled")

    def show_names(self):
        self.version.set(("Refined" if self.version.get().startswith("Refined") else "Corrected") + " + speakers")
        self.redraw()

    def manage_speakers(self):
        dialog = tk.Toplevel(self)
        dialog.title("Manage speakers")
        dialog.transient(self)
        dialog.grab_set()
        suggestions = suggested_names(labelled_rows(
            corrected_rows(self.session, self.version.get().startswith("Refined")), self.turns))
        fields = {}
        for i, key in enumerate(sorted({t["speaker"] for t in self.turns})):
            ttk.Label(dialog, text=key).grid(row=i, column=0, padx=10, pady=6)
            fields[key] = tk.StringVar(value=self.names.get(key, ""))
            ttk.Entry(dialog, textvariable=fields[key], width=32).grid(row=i, column=1, padx=10)
            if key in suggestions:
                ttk.Button(dialog, text=f"Use {suggestions[key]}",
                           command=lambda k=key: fields[k].set(suggestions[k])).grid(row=i, column=2, padx=10)

        def save():
            names = {k:v.get().strip() for k,v in fields.items() if v.get().strip()}
            atomic_json(self.session.path("speakers.json"), dict(turns=self.turns, names=names))
            self.names = names
            dialog.destroy()
            self.show_names()
        ttk.Button(dialog, text="Save names", command=save).grid(row=len(fields), column=1, pady=12)
