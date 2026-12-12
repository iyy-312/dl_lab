# Gesture game control: official source verification

Checked 2026-11-29. Parallel API key unavailable; used built-in web search as fallback.

- Google Hand Landmarker: https://developers.google.cn/edge/mediapipe/solutions/vision/hand_landmarker
  Detects 21 hand landmarks and handedness; supports streams and tracking. Use for pointer coordinates and normalized pinch distance. No performance on this user's hardware has been measured.
- Ultralytics configuration: https://docs.ultralytics.com/usage/cfg
  Supports detection and pose tasks and custom dataset training. Proposed course project uses a trained gesture detector plus hand landmarks; the model version remains undecided.
- Microsoft SendInput: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput
  Synthesizes keyboard and mouse events, subject to UIPI restrictions. Compatibility must be tested in the chosen game; universal compatibility is not established.

Design proposals, not established benchmark results: pinch transitions generate mouse down/up; use temporal confirmation and hysteresis; edge-trigger discrete keyboard actions; release held inputs on sustained hand loss, focus loss or application exit. Compare detector metrics and end-to-end task metrics separately.

## Arknights follow-up

- Official PC test announcement: https://ak.hypergryph.com/news/7388
  Search result states PC technical open test began 2026-02-10 and supports keyboard/mouse. Actual client and key settings used by the student remain unknown; E and ESC must not be assumed to have fixed game meanings.
- Proposed demonstration: deployment drag, direction selection, operator selection, skill activation and pause/resume. Verify the chosen client's actual mouse interactions before binding gestures.

## Input diagnosis follow-up

- https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput
  Return value counts events inserted into the input stream, not application responses. UIPI limits injection to equal or lower integrity. A successful call alone does not establish that the game processed the event.
- https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-msllhookstruct
  Windows mouse hook event flags include injected-input markers. This establishes that injected input is distinguishable, not that Arknights specifically filters it.
- https://learn.microsoft.com/en-us/windows/win32/secauthz/mandatory-integrity-control
  Standard users typically receive medium integrity, elevated users high integrity.
- Local read-only observation on 2026-11-29: current probe/terminal were not elevated; OpenProcessToken(TOKEN_QUERY) for Arknights PID 4440 returned access denied (5). The game's actual elevation was not determined. No game input was sent by the agent during this diagnostic.

## User-confirmed compatibility and camera prototype

- User confirmed the administrator-terminal click test worked, followed by drag, E and ESC all working. This is user-reported actual client behavior, not a result measured by the agent.
- Rechecked Google Python Hand Landmarker documentation: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python
- Downloaded official model: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
  SHA256 fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1
- Local isolated runtime verified: Python 3.13.9, MediaPipe 1.2.3, OpenCV contrib 5.1.0.95, NumPy 2.5.5. Actual installed API signatures were inspected before implementation.
- Camera single-frame inference passed at 640x480; frame was not saved. Blank-frame model smoke and synthetic preview main loop passed. Eleven interaction/output tests passed using a mock desktop backend; pip check passed.
- The prototype uses a pretrained hand detector/landmarker plus handwritten geometry and temporal logic. No custom course gesture detector has been trained, and live gesture gaming performance remains unverified.

## Click and deployment direction follow-up

User reported missing click responses, poor recognition in bright light and insensitive deployment direction changes. User clarified failed clicks did not consistently produce both MOUSE DOWN and MOUSE UP, supporting investigation of gesture detection/state thresholds before blaming game input compatibility.

- OpenCV video properties: https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html
  Camera exposure and buffering properties are backend/device dependent; do not assume successful hardware support.
- OpenCV DirectShow source: https://raw.githubusercontent.com/opencv/opencv/4.x/modules/videoio/src/cap_dshow.cpp
  CAP_PROP_AUTO_EXPOSURE checks rounded value == 1 for automatic exposure; the prototype requests 0 for manual exposure.
- OpenCV CLAHE tutorial: https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html
  CLAHE provides local contrast enhancement with contrast limiting. This does not establish improved accuracy in this user's lighting, and cannot reconstruct clipped image information.

Implementation changes: per-user two-pose pinch calibration; default normalized close/open thresholds .35/.55 and 25 ms confirmation; minimum 90 ms normal click hold; adaptive pointer smoothing; anchored drag with gain 2 and release-position preservation; brightness heuristic and optional manual exposure/CLAHE. These are proposed interaction improvements, not experimentally measured performance gains. Mocked tests verify event ordering, calibration rejection and pointer continuity; the user still needs to validate live gameplay.

## Architecture and fine-tuning audit

- Original paper: https://arxiv.org/abs/2006.10214 and https://arxiv.org/html/2006.10214v1
  Describes palm detection plus landmark regression; includes BlazePalm detector description. Historical paper is background, not proof of exact current layer graph.
- Official task docs: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
  Two packaged models, input sizes 192x192 and 224x224, 21 keypoints; video tracking reuses landmark-derived hand regions when tracking succeeds.
- Official model card: https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20(Lite_Full)%20with%20Fairness%20Oct%202021.pdf
  Describes a CNN single-shot detector and CNN regression model. Avoid claiming this is a Transformer or YOLO implementation.
- Local task ZIP contains hand_detector.tflite and hand_landmarks_detector.tflite. Current application loads the pretrained model, runs inference and then geometric/temporal control logic. No optimizer, backpropagation, trainable gesture head or fine-tuned checkpoint has been implemented. Pinch calibration changes scalar control thresholds only; the model file remains unchanged.
- The assignment PDF does not explicitly mandate training from scratch or fine-tuning. Its requested dataset, optimization and quantitative comparisons motivate adding a trained detector; do not state fine-tuning is an explicit requirement or guaranteed source of higher grades.
