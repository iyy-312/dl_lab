# Detector training source verification

Checked 2026-11-29. Parallel API key was unavailable; used built-in web access to primary sources.

- Ultralytics YOLO11: https://docs.ultralytics.com/models/yolo11/
  Confirms nano detection checkpoint and support for training, validation and inference. This project chooses YOLO11n as a manageable baseline, not as a claim of best performance.
- Ultralytics training: https://docs.ultralytics.com/modes/train/
  Confirms pretrained weight transfer, custom dataset training, hyperparameters, validation, and the Windows main guard requirement.
- Ultralytics detection dataset format: https://docs.ultralytics.com/datasets/detect/
  Confirms dataset configuration and normalized YOLO detection labels.
- Official PyTorch installation guidance: https://pytorch.org/get-started/locally/
  Used the official CUDA 12.8 wheel index. Actual installed versions were verified locally: torch 2.11.0+cu128, torchvision 0.26.0+cu128, Ultralytics 8.4.220, Python 3.13.9.

Local verification: RTX 4070 Laptop, 8188 MiB; CUDA inference, torchvision CUDA NMS and autograd passed. Both Python environments passed pip check. A one-epoch four-class synthetic smoke run completed, transferred 493/499 pretrained state items and produced a loadable four-class checkpoint. Prediction and mAP scripts were exercised against synthetic fixtures only, with all resulting artifacts isolated under tmp. These scores are not task results. No actual self-collected dataset or real task fine-tuning run existed at this readiness checkpoint.

Dataset provenance and metric tests passed: unreviewed proposals excluded, edited labels invalidate approval, exact duplicates cannot cross splits, group splits preserved, malformed boxes rejected, wrong classes count as FP and FN, and duplicate detections cannot count as extra TP. The full test suite passed 32 tests. Existing gesture_control.py, gesture_core.py and tools/input_probe.py hashes still match the frozen interaction baseline.

User chose to collect their own gestures first over multiple physical capture sessions. The protocol uses 12 preassigned sessions covering normal, bright and dim lighting across train/val/test, and limits conclusions to the single-person setting. Real personal data collection requires the user's physical participation and explicit per-image annotation approval.
