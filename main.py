import argparse
import os
from pathlib import Path

from cuda_setup import configure_cuda


def main():
    parser = argparse.ArgumentParser(description="Local Windows presentation transcriber")
    parser.add_argument("media", nargs="?", help="Audio or video file to open on launch")
    parser.add_argument("--model", help="Local Whisper folder, model.bin or model.safetensors path")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tk", action="store_true", help="Use the Tkinter interface")
    parser.add_argument("--cuda-dll-dir", help="CUDA DLL folders separated by semicolons on Windows")
    args = parser.parse_args()
    if args.cuda_dll_dir:
        os.environ["TRANSCRIBER_DLL_DIR"] = args.cuda_dll_dir
    configure_cuda()
    if args.tk:
        from tk_gui import Window

        window = Window(args.model, args.device)
        if args.media:
            window.after_idle(window.open_media, args.media)
        window.mainloop()
        return 0

    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    from gui import Window

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = QApplication([])
    window = Window()
    window.device.setCurrentText(args.device)
    if args.model:
        window.model.setCurrentText(args.model)
    window.show()
    if args.media:
        try:
            window.set_media(str(Path(args.media).resolve()))
        except Exception as exc:
            window.warning(f"Cannot open media: {exc}")
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
