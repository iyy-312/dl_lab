"""Download the official Google MediaPipe Hand Landmarker task asset."""
from pathlib import Path
import hashlib
import urllib.request

URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
TARGET = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.is_file():
        temporary = TARGET.with_suffix(".download")
        urllib.request.urlretrieve(URL, temporary)
        temporary.replace(TARGET)
    print(f"Model: {TARGET}\nSHA256: {hashlib.sha256(TARGET.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
