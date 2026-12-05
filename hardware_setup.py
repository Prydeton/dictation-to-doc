import os
import platform
import ctypes
import logging

logger = logging.getLogger("dictate_to_doc")


def get_device_config():
    """Handles OS detection and injects Windows GPU bypasses if necessary."""
    current_os = platform.system()

    if current_os == "Windows":
        logger.info("Windows detected. Applying NVIDIA GPU bypass...")
        dll_folder = os.path.abspath("libs")
        if os.path.exists(dll_folder):
            os.environ["PATH"] = dll_folder + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, 'add_dll_directory'):
                os.add_dll_directory(dll_folder)
            try:
                ctypes.CDLL(os.path.join(dll_folder, "zlibwapi.dll"))
                ctypes.CDLL(os.path.join(dll_folder, "cudnn_ops_infer64_8.dll"))
            except OSError:
                logger.exception("Failed to preload CUDA/cuDNN DLLs; falling back to CPU")
                return "cpu", "float32"

        return "cuda", "int8"

    elif current_os == "Darwin":
        logger.info("macOS detected. Routing to Apple Silicon CPU (int8)...")
        return "cpu", "int8"

    else:
        return "cpu", "float32"