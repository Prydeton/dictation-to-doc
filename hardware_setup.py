import os
import platform
import ctypes

def get_device_config():
    """Handles OS detection and injects Windows GPU bypasses if necessary."""
    current_os = platform.system()

    if current_os == "Windows":
        print("[System] Windows detected. Applying NVIDIA GPU bypass...")
        dll_folder = os.path.abspath("libs")
        if os.path.exists(dll_folder):
            os.environ["PATH"] = dll_folder + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, 'add_dll_directory'):
                os.add_dll_directory(dll_folder)
            try:
                ctypes.CDLL(os.path.join(dll_folder, "zlibwapi.dll"))
                ctypes.CDLL(os.path.join(dll_folder, "cudnn_ops_infer64_8.dll"))
            except OSError as e:
                print(f"\n[!] PRE-LOAD FAILED: {e}")
        
        return "cuda", "int8"

    elif current_os == "Darwin":
        print("[System] macOS detected. Routing to Apple Silicon CPU...")
        return "cpu", "float32"

    else:
        return "cpu", "float32"