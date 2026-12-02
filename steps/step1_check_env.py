"""Air Piano - Step 1: checking the environment.

Goal: confirm that Python and the project libraries are installed in
the right versions, before writing a single line of image processing.

Run (virtual environment activated):
    python steps/step1_check_env.py
"""

import importlib
import platform
import sys

# mediapipe 0.10.21 only exists for these Python versions.
PYTHON_MIN = (3, 9)
PYTHON_MAX = (3, 12)

# (module name to import, displayed name, expected version or None)
MODULES = [
    ("numpy", "numpy", "1.26.4"),
    ("cv2", "opencv-contrib-python", "4.11.0"),
    ("mediapipe", "mediapipe", "0.10.21"),
    ("sounddevice", "sounddevice", None),
]


def check_python() -> bool:
    version = sys.version_info[:2]
    text = platform.python_version()
    if PYTHON_MIN <= version <= PYTHON_MAX:
        print(f"[OK]     Python {text}")
        return True
    print(
        f"[ERROR]  Python {text}: a version between "
        f"{PYTHON_MIN[0]}.{PYTHON_MIN[1]} and {PYTHON_MAX[0]}.{PYTHON_MAX[1]} is required."
    )
    return False


def check_virtual_environment() -> bool:
    if sys.prefix != sys.base_prefix:
        print(f"[OK]     Virtual environment active: {sys.prefix}")
        return True
    print(
        "[ERROR]  No virtual environment active. "
        "First run: source .venv/bin/activate"
    )
    return False


def check_module(import_name: str, display_name: str, expected) -> bool:
    try:
        module = importlib.import_module(import_name)
    except Exception as error:  # ImportError, but also native loading errors
        print(f"[ERROR]  {display_name}: cannot import ({error})")
        return False

    version = getattr(module, "__version__", "unknown")
    if expected is not None and not version.startswith(expected):
        print(f"[ERROR]  {display_name} {version}: expected version {expected}")
        return False
    print(f"[OK]     {display_name} {version}")
    return True


def check_hand_detector() -> bool:
    """The project will use HandLandmarker (MediaPipe "Tasks" API)."""
    try:
        from mediapipe.tasks.python import vision

        vision.HandLandmarker  # noqa: B018 - we only check that it exists
    except Exception as error:
        print(f"[ERROR]  HandLandmarker not found in mediapipe ({error})")
        return False
    print("[OK]     HandLandmarker available in mediapipe")
    return True


def main() -> int:
    print("=== Machine ===")
    print(f"System       : {platform.system()} {platform.mac_ver()[0] or platform.release()}")
    print(f"Architecture : {platform.machine()}")
    print(f"Processor    : {platform.processor() or 'not reported'}")
    print()

    print("=== Checks ===")
    results = [check_python(), check_virtual_environment()]
    for import_name, display_name, expected in MODULES:
        results.append(check_module(import_name, display_name, expected))
    results.append(check_hand_detector())

    num_errors = results.count(False)
    print()
    if num_errors == 0:
        print("All good: you can move on to the webcam test (step 2).")
        return 0
    print(f"{num_errors} problem(s) to fix before continuing.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
