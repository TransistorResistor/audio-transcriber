from importlib.util import find_spec
from pathlib import Path
import ctypes
import os
import subprocess
import sys

_handles = {}
_cuda_libraries = {}


def configure_cuda(extra=None):
    spec = find_spec("torch")
    paths = [Path(spec.origin).parent / "lib"] if spec and spec.origin else []
    extra = extra or os.environ.get("TRANSCRIBER_DLL_DIR")
    if extra:
        manual = [Path(entry) for entry in str(extra).split(os.pathsep) if entry.strip()]
        for path in manual:
            if not path.is_dir():
                raise RuntimeError(f"NVIDIA DLL directory does not exist: {path}")
        paths.extend(manual)
    for path in paths:
        path = path.resolve()
        if path.is_dir() and path not in _handles and hasattr(os, "add_dll_directory"):
            _handles[path] = os.add_dll_directory(str(path))
            os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")


def require_cuda():
    if os.name == "nt":
        for name in ("cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll",
                     "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll"):
            if name not in _cuda_libraries:
                try:
                    _cuda_libraries[name] = ctypes.WinDLL(name)
                except OSError as exc:
                    registered = ", ".join(map(str, _handles)) or "none"
                    raise RuntimeError(
                        f"Cannot load {name}. Install CUDA 12/cuDNN 9 PyTorch or configure "
                        f"TRANSCRIBER_DLL_DIR. Registered DLL folders: {registered}. "
                        f"Windows reported: {exc}"
                    ) from exc


def cudnn_version():
    library = _cuda_libraries.get("cudnn64_9.dll")
    if library is not None:
        version = library.cudnnGetVersion
        version.restype = ctypes.c_size_t
        version.argtypes = []
        return version()
    return None


def diagnostics():
    from importlib.metadata import version, PackageNotFoundError

    configure_cuda()
    print("Registered DLL folders:", ", ".join(map(str, _handles)) or "none", flush=True)
    for name in ("torch", "faster-whisper", "ctranslate2", "av", "soundfile", "PySide6"):
        try:
            print(name, version(name), flush=True)
        except PackageNotFoundError:
            print(name, "missing", flush=True)
    if find_spec("torch"):
        probe = subprocess.run([sys.executable, "-c",
            "from cuda_setup import configure_cuda; configure_cuda(); import torch; "
            "print('PyTorch CUDA:', torch.version.cuda, 'cuDNN:', torch.backends.cudnn.version()); "
            "print('PyTorch devices:', [torch.cuda.get_device_name(i) "
            "for i in range(torch.cuda.device_count())])"], check=False)
        if probe.returncode:
            print(f"PyTorch runtime probe failed ({probe.returncode}).")
    import ctranslate2
    print("CPU compute types:", ctranslate2.get_supported_compute_types("cpu"))
    print("CTranslate2 CUDA devices:", ctranslate2.get_cuda_device_count())
    for i in range(ctranslate2.get_cuda_device_count()):
        print(f"CUDA device {i} compute types:", ctranslate2.get_supported_compute_types("cuda", i))
