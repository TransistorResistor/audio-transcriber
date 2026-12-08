import argparse
import os
import time

from cuda_setup import configure_cuda, cudnn_version, diagnostics, require_cuda
from conversion import prepare_model
from transcription import DEMO_MODEL, LANGUAGE_CODES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--model", default=str(DEMO_MODEL), help="Local Whisper folder, model.bin or model.safetensors path")
    parser.add_argument("--compute")
    parser.add_argument("--language", choices=LANGUAGE_CODES, default="en")
    parser.add_argument("--cuda-dll-dir", help="CUDA DLL folders separated by semicolons on Windows")
    args = parser.parse_args()
    try:
        model_path = prepare_model(args.model)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.cuda_dll_dir:
        os.environ["TRANSCRIBER_DLL_DIR"] = args.cuda_dll_dir
    configure_cuda()
    diagnostics()
    if args.device == "cuda":
        require_cuda()
        print("Loaded cuDNN version:", cudnn_version(), flush=True)
    from faster_whisper import WhisperModel

    compute = args.compute or ("float16" if args.device == "cuda" else "int8")
    model = WhisperModel(str(model_path), device=args.device, compute_type=compute, local_files_only=True)
    if args.language not in model.supported_languages:
        parser.error(f"{args.model} does not support language '{args.language}'")
    start = time.perf_counter()
    count = 0
    segments, _ = model.transcribe(args.audio, language=args.language, task="transcribe", word_timestamps=True)
    for segment in segments:
        print(f"{segment.start:.2f}–{segment.end:.2f} {segment.text}")
        count += 1
    if not count:
        raise SystemExit("No speech was transcribed. Use a short recording in the selected language.")
    print(f"Completed {count} segments on {model.model.device} in {time.perf_counter()-start:.2f}s")


if __name__ == "__main__":
    main()
