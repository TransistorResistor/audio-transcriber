# Windows presentation transcriber

A Python 3.11 desktop app for local transcription from Windows playback or an audio/video file. It saves timestamped text as confirmed segments arrive and keeps the original recognition alongside edits.

## Run

Run these commands from the project directory in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --only-binary=:all: -r requirements.txt
.venv\Scripts\python main.py
```

### Tkinter interface

Run `.venv\Scripts\python main.py --tk` to open the alternative interface. It accepts the same media path, `--model`, `--device` and `--cuda-dll-dir` options. For a Tkinter-only installation, use Python with Tcl/Tk enabled and install `requirements-tk.txt` in place of `requirements.txt`. The default launch still uses PyQt5.

Both interfaces share the same session folders, corrections, models, vocabulary and speaker data. Tkinter shows slide numbers, titles and keywords. Use **Settings** for OCR, slide numbering, beam size and recording options. **Correct selection** changes one occurrence and adds the replacement as a session hotword. Use **Vocabulary** to manage replacement rules. Text exports follow the timestamp checkbox. In-app playback, seeking, speaker audio previews and graphical slide previews are available in PyQt5.

If the project environment is already set up, run the last command directly. The app starts in CPU mode. Select an installed model from **Local model**, paste a model folder, `model.bin` or `model.safetensors` path, or use **Browse model**. The application discovers complete models in `models/` and remembers locations you use. Changing the device or accuracy setting keeps the selected model folder.

Transcription and the smoke test use local files. For direct loading, supply a local CTranslate2 Whisper model such as multilingual `small` or `large-v3-turbo`. A model needs `model.bin`, `config.json`, `tokenizer.json`, and a vocabulary file in the same folder. Keep any included `preprocessor_config.json` with the model. To open your own media and select a model at launch, run the following with your paths and then press **Start**.

```powershell
.venv\Scripts\python main.py path\to\recording.mp4 --model path\to\local-model
```

### Hugging Face Whisper safetensors

For either interface or the smoke test, install the optional conversion packages once during setup.

```powershell
.venv\Scripts\python -m pip install -r requirements-conversion.txt
```

Select the folder containing `model.safetensors`, `config.json`, `tokenizer.json` and `preprocessor_config.json`. Keep `generation_config.json` if supplied. Sharded checkpoints need `model.safetensors.index.json` and all listed shards. A weights file alone is insufficient.

On first Start, the app converts locally to FP16 CTranslate2 under `%LOCALAPPDATA%\AudioTranscriber\models`. Allow space for a second copy of the weights. Live capture begins after conversion, so prepare the model before a call. Stop cancels conversion. Both interfaces reuse the cache across restarts. Moving the source or changing file sizes or modification times triggers a new conversion. The original folder stays untouched. For offline deployment you can copy the completed cache subfolder to the target as a regular CTranslate2 model and skip the conversion packages there.

When running from a network share, leave the original model on the share. Conversion writes temporary files and output to the local cache. **Settings > Model cache** changes the cache folder for both interfaces and the smoke test. Clear the field and save to restore the default. Choose a writable local drive with room for the converted weights. The status bar shows the current stage and elapsed time. Existing conversions in the old `models/.converted` directory can still be selected directly.

Recent model paths are stored per user under `%LOCALAPPDATA%\AudioTranscriber`. When the working directory is a Windows network share, new sessions default to the `sessions` folder there in the user profile. You can still choose another output location.

Select **Open media** for file transcription or **Live recording** for WASAPI loopback. The **Audio** selector lists media audio streams or playback devices. Select **Load PDF** to attach slides, or **Start** to proceed without slides. Live stop drains pending audio and saves it as 16 kHz mono PCM-16 FLAC. File cancellation keeps confirmed text.

**Max file window** sets the longest chunk for file transcription and refinement. The decoder looks for a pause of at least 240 ms in the last quarter of each window, searching back up to five seconds. It measures quiet relative to the surrounding audio. If no pause qualifies, it uses the full window. Audio after a cut carries forward with its original timing.

Live transcription updates at the configured refresh interval when inference keeps up. The worker can move the start of the overlapping context to a nearby pause without waiting for more audio. During catch-up it combines up to 24 seconds of new audio per pass and can carry up to two seconds forward to end at a pause. Stop drains all remaining audio.

**Language** defaults to English. Select the spoken language before starting live or file transcription, or before refinement. Choose a multilingual Whisper model such as `small` for languages other than English. The selected language applies to the entire pass, and transcripts stay in that language. Spoken slide references use English rules.

Enter a **Presentation title** and comma-separated **Keywords** to bias transcription. During transcription, press Enter or leave either field to save the changes and use them for subsequent inference passes. Add shared defaults to `hotwords.txt` beside `main.py`, one word or phrase per line. The app reads the file when starting a session or refinement. Terms share the active hotword budget in **Settings**.

Select words within a segment and right-click **Correct transcription** to apply an edit. By default it changes the selected occurrence and adds the corrected term to the session vocabulary. The dialog also supports earlier matches, future replacements, and saving approved changes for future sessions. **Vocabulary** accepts one term per line and phrase-to-phrase replacement rules as JSON objects.

**Refine transcript** runs a second pass on the original media or the live FLAC, using the slide timeline and active model settings. Use the transcript selector to review the initial, corrected, and refined versions. Reopen a session via its `session.json`. Clear **Timestamps in saved text** for paragraph-style session text. The session retains segment timings for seeking, JSONL, and subtitles. Use **Export** for plain text, timestamped text, SRT, JSONL, or Markdown. Markdown exports with slides include slide headings.

## Optional speaker labels

After transcription finishes, including after a live recording drains, choose **Label speakers…**. The separate Nemotron 3 process analyses the recording on the CPU by default. CUDA requires a CUDA build of PyTorch and sufficient free GPU memory. Stop cancels the speaker pass. The original transcripts and any previously saved speaker turns are preserved on cancellation or failure.

Install the optional packages into the same environment as the app.

```powershell
.venv\Scripts\python -m pip install -r requirements-speakers.txt
```

Obtain the Transformers files from [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) under its model licence. Put `model.safetensors`, `config.json` and `processor_config.json` together in `models/Nemotron-3-Diarization` or select their folder in the dialog. The app uses local files only. The speaker model and its optional packages are separate from Whisper.

The session stores the time ranges in `speakers.json`. Choose **Corrected + speakers** or **Refined + speakers** to review or export labels. Edit words in the corresponding regular transcript, then return to the labelled view. Each word goes to the speaker with the most overlapping speech. Edited segments and segments without word timings use one label for the whole segment. Unmatched speech appears as **Unknown**. Speaker numbers identify voices within the recording. Overlapping voices may be misassigned.

Choose **Manage speakers…** or right-click a labelled transcript row and choose **Rename speaker…**. Play a sample, type a name or select a suggested name, then press **OK**. Suggestions use local self-introduction patterns in English, Spanish, French, Mandarin and Japanese. Check each suggestion against the recording. Clear a name to restore its numbered label. Names apply to both labelled views and their exports within the session. Running diarisation again resets the names because speaker numbers may change.

## GPU setup and verification

CTranslate2 4.6.0 uses CUDA 12 and cuDNN 9 on Windows. The app searches the installed PyTorch package's `lib` folder before importing the transcription backend. To register DLL directories, set `TRANSCRIBER_DLL_DIR` before launching the process or pass `--cuda-dll-dir` to either entry point. An NVIDIA driver can enumerate the GPU even when Windows cannot load the required application DLLs. A failure mentioning `cublas64_12.dll` means Windows could not load that DLL or one of its dependencies.

```powershell
$env:TRANSCRIBER_DLL_DIR = "C:\path\to\compatible\dlls"
.venv\Scripts\python smoke_test.py path\to\speech.wav --device cuda --model path\to\local-model
```

The smoke test prints runtime and device diagnostics and iterates the model's output to verify actual inference. Use `--device cpu` for a CPU comparison. In the GUI, High accuracy raises the beam size by two. Use a local `small` model to validate GPU inference first on a 4 GB device. A CUDA failure is reported in the GUI and CPU can be selected explicitly.

If the CUDA libraries are in separate directories, join the directories with semicolons in `TRANSCRIBER_DLL_DIR`.

An isolated venv avoids mixing Anaconda's MKL/OpenMP runtime with the inference wheels. If reusing a system-site-packages environment, install the PyPI NumPy wheel into the venv with `pip install --only-binary=:all: --ignore-installed --no-deps numpy==1.26.4` if Anaconda's NumPy is inherited.

## License

The application source is licensed under the [MIT License](LICENSE). The PyQt5 dependency is available under GPLv3 or a commercial license. When redistributing the combined application, follow the applicable [PyQt licensing terms](https://www.riverbankcomputing.com/software/pyqt/intro). Other dependencies and separately obtained models have their own licenses.

## Verification and limits

- Windows Python 3.11.7. Tested with Faster-Whisper 1.2.1, CTranslate2 4.6.0, PyQt5 5.15.10, ONNX Runtime 1.20.1, PyAV 18.1.1, NumPy 1.26.4, SoundFile 0.14.0, PyAudioWPatch 0.2.12.9 and PyMuPDF 2.2.
- Verified CPU INT8 and GTX 1650 CUDA FP16 inference with the `small` model. Transcribed generated MP3 and MP4 speech on CPU, and verified desktop file and WASAPI sessions, a FLAC round trip, correction persistence after reopening, and transfer of a correction during refinement.
- Tests cover pause detection, sample continuity, live batching and overlap, output formatting, local model validation, language selection, media formats, corrections, vocabulary, and slide tracking. Install pytest with precompiled wheels and run `python -m pytest -q`.
- The installed Faster-Whisper passes both the initial prompt and hotwords to the decoder when no prefix is set. Runtime smoke tests exercise both parameters. The effect on technical terminology requires a representative recorded deck and reference transcript.
- OCR is opt-in and uses PyMuPDF with local Tesseract language data. OCR quality and transcript accuracy on long presentations have not been benchmarked. Alignment uses lexical similarity with spoken and manual anchors. A session supports one completed refinement. Retrying an interrupted refinement archives its partial transcript in the session folder. Corrections that cannot be confidently transferred are saved in `refinement_review.json`.
