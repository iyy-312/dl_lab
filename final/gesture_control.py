"""Webcam interaction prototype for Windows. Starts disarmed; preview is default."""
import argparse
import ctypes as C
from ctypes import wintypes as W
import math
import os
import json
from pathlib import Path
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

from gesture_core import (PinchState, KeyGestureState, FistKeyGestureState, hand_features,
                          physical_side, DragPointer, PinchCalibration, HandRoleTracker, mouse_hand_hint)
from tools.input_probe import Probe, setup_api, find_windows, process_elevation

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "hand_landmarker.task"
CALIBRATION = ROOT / ".gesture_calibration.json"
WINDOW = "Gesture Control - Preview"
LINKS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
         (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
         (15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
POSE_LABELS = {"E": "V SIGN", "ESC": "OPEN PALM", "neutral": "FIST", "other": "OTHER"}


def client_rect(api, hwnd):
    api.GetClientRect.argtypes = [W.HWND, C.POINTER(W.RECT)]
    api.GetClientRect.restype = W.BOOL
    api.ClientToScreen.argtypes = [W.HWND, C.POINTER(W.POINT)]
    api.ClientToScreen.restype = W.BOOL
    r, p = W.RECT(), W.POINT()
    if not api.GetClientRect(hwnd, C.byref(r)) or not api.ClientToScreen(hwnd, C.byref(p)):
        raise RuntimeError("Cannot read target client rectangle.")
    if r.right <= 0 or r.bottom <= 0:
        raise RuntimeError("Target window is minimized or has no client area.")
    return p.x, p.y, p.x + r.right, p.y + r.bottom


class Output:
    """Serialize owned inputs and release them on focus loss or stalled inference."""
    def __init__(self, probe):
        self.probe = probe
        self.armed = False
        self.reason = "DISARMED"
        self.lock = threading.RLock()
        self.heartbeat = time.monotonic()
        self.key_up_at = 0
        self.mouse_down_at = 0
        self.mouse_up_at = None
        self.mouse_down_count = 0
        self.mouse_up_count = 0
        self.last_key = None
        self.last_key_at = 0
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def stop(self, reason):
        with self.lock:
            self.armed = False
            self.reason = reason
            self.mouse_up_at = None
            try:
                was_held=self.probe.mouse_held
                self.probe.release()
                if was_held and not self.probe.mouse_held: self.mouse_up_count+=1
            except RuntimeError as exc:
                self.reason = f"RELEASE FAILED: {exc}"
                print(self.reason, flush=True)

    def arm(self):
        with self.lock:
            try:
                self.probe.ensure_target()
                client_rect(self.probe.u, self.probe.target)
            except (InterruptedError, RuntimeError) as exc:
                self.stop(str(exc))
                return
            self.probe.release()
            self.heartbeat = time.monotonic()
            self.armed, self.reason = True, "ARMED - open mouse-hand pinch first"
            print(self.reason, flush=True)

    def watch(self):
        while not self.closed.wait(0.02):
            with self.lock:
                now = time.monotonic()
                if self.armed and (now - self.heartbeat > 0.6 or
                        self.probe.u.GetForegroundWindow() != self.probe.target):
                    self.stop("DISARMED: frame timeout or game lost focus")
                try:
                    self.release_due(now)
                except RuntimeError as exc:
                    self.stop(str(exc))

    def release_due(self, now):
        with self.lock:
            if self.mouse_up_at is not None and now >= self.mouse_up_at:
                if self.probe.mouse_held:
                    self.probe.mouse(4)
                    self.probe.mouse_held = False
                    self.mouse_up_count += 1
                    print("MOUSE UP", flush=True)
                self.mouse_up_at = None
            if self.probe.key_held is not None and now >= self.key_up_at:
                self.probe.key(self.probe.key_held, up=True)
                self.probe.key_held = None

    def apply(self, cursor, mouse_event, key_event):
        with self.lock:
            if not self.armed:
                return
            try:
                self.probe.ensure_target()
                # Cursor is already mapped to screen pixels by DragPointer.
                if cursor is not None and self.mouse_up_at is None:
                    self.probe.move(*cursor)
                if mouse_event == "down" and not self.probe.mouse_held:
                    self.probe.mouse_held = True
                    self.probe.mouse(2)
                    self.mouse_down_at = time.monotonic()
                    self.mouse_down_count += 1
                    print("MOUSE DOWN", flush=True)
                    if hasattr(self.probe,'position'):
                        print(f'MOUSE DOWN position={self.probe.position()}',flush=True)
                elif mouse_event == "up" and self.probe.mouse_held:
                    # Preserve a detectable click even when the physical pinch is brief.
                    self.mouse_up_at = max(time.monotonic(), self.mouse_down_at + .09)
                    self.release_due(time.monotonic())
                if key_event and self.probe.key_held is None:
                    self.probe.key_held = 0x45 if key_event == "E" else 0x1B
                    self.key_up_at = time.monotonic() + 0.10
                    self.probe.key(self.probe.key_held)
                    self.last_key = key_event
                    self.last_key_at = time.monotonic()
                    print(f"KEY {key_event}", flush=True)
            except (InterruptedError, RuntimeError) as exc:
                self.stop(str(exc))

    def close(self):
        self.closed.set()
        self.thread.join(timeout=1)
        self.stop("EXITED")


def create_landmarker(path):
    return mp.tasks.vision.HandLandmarker.create_from_options(
        mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6))


def open_camera(index):
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return camera
        camera.release()
    raise RuntimeError(f"Cannot open camera {index}; close other camera apps or try --camera 1.")


def configure_exposure(camera, value):
    previous = (camera.get(cv2.CAP_PROP_AUTO_EXPOSURE), camera.get(cv2.CAP_PROP_EXPOSURE))
    auto_ok = camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
    exposure_ok = camera.set(cv2.CAP_PROP_EXPOSURE, value)
    print(f"Manual exposure requested={value}; auto-off accepted={auto_ok}; "
          f"exposure accepted={exposure_ok}; readback={camera.get(cv2.CAP_PROP_EXPOSURE)}", flush=True)
    return previous


def brightness_hint(frame, hand=None):
    height, width = frame.shape[:2]
    if hand:
        xs, ys = [p.x for p in hand], [p.y for p in hand]
        x1, x2 = max(0, int((min(xs) - .03) * width)), min(width, int((max(xs) + .03) * width))
        y1, y2 = max(0, int((min(ys) - .03) * height)), min(height, int((max(ys) + .03) * height))
        roi = frame[y1:y2, x1:x2]
        area = "hand"
    else:
        roi = frame[int(height*.15):int(height*.85), int(width*.15):int(width*.85)]
        area = "center"
    clipped = float(np.mean(np.min(roi, axis=2) >= 245)) if roi.size else 0
    return f"Light ({area}): bright pixels {clipped:.0%}" + (" - reduce exposure/light" if clipped > .15 else "")


def annotate(frame, result, mouse_hand="Right", swap=False, stable_sides=None,
             pinch_ratio=None, pinch_close=.35,closed_state=None):
    height, width = frame.shape[:2]
    for i, (hand, side) in enumerate(zip(result.hand_landmarks, result.handedness)):
        name = stable_sides[i] if stable_sides is not None else (physical_side(side[0].category_name, swap) if side else None)
        role = "MOUSE" if name == mouse_hand else "KEYS" if name else "PENDING"
        color = ((40, 210, 255) if role == "MOUSE" else
                 (255, 130, 210) if role == "KEYS" else (150, 150, 150))
        points = [(int(p.x * width), int(p.y * height)) for p in hand]
        for a, b in LINKS:
            cv2.line(frame, points[a], points[b], color, 2)
        for point in points:
            cv2.circle(frame, point, 3, (40, 180, 255), -1)
        if role == "MOUSE":
            closed=(pinch_ratio is not None and pinch_ratio <= pinch_close) if closed_state is None else closed_state
            pinch_color = (70, 230, 100) if closed else (60, 90, 255)
            cv2.line(frame, points[4], points[8], pinch_color, 3)
            for tip in (4, 8):
                cv2.circle(frame, points[tip], 7, pinch_color, 2)
        label_position = (max(0, min(width - 195, points[0][0])),
                          max(20, min(height - 8, points[0][1])))
        cv2.putText(frame, f"{name or '?'} [{role}]", label_position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true", help="Allow arming game input; still starts disarmed")
    parser.add_argument("--gesture-backend",choices=("rules","yolo"),default="rules")
    parser.add_argument("--weights",type=Path,default=ROOT/'experiments/runs/yolo11n_augmented_seed42/weights/best.pt')
    parser.add_argument("--detector-device",default="0")
    parser.add_argument("--target-title", default="明日方舟")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mouse-hand", choices=("Right", "Left"), default="Right")
    parser.add_argument("--swap-hands", action="store_true", help="Swap model handedness labels and control routing together")
    parser.add_argument("--pinch-close", type=float, help="Override saved/default pinch-down threshold")
    parser.add_argument("--pinch-open", type=float, help="Override saved/default pinch-up threshold")
    parser.add_argument("--drag-gain", type=float, default=2.0, help="Drag movement gain (1-4; default 2)")
    parser.add_argument("--active-margin", type=float, default=.2,
                        help="Camera border margin mapped to game edges (.05-.4; default .2)")
    parser.add_argument("--exposure", type=float, help="Optional manual webcam exposure; camera support varies")
    parser.add_argument("--contrast", action="store_true", help="Try mild CLAHE contrast enhancement before inference")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--check", action="store_true", help="Test model on blank image; no camera or input")
    parser.add_argument("--check-camera", action="store_true", help="Read one camera frame and infer; no input or recording")
    args = parser.parse_args()
    saved = {}
    if CALIBRATION.is_file():
        try:
            candidate = json.loads(CALIBRATION.read_text(encoding="utf-8"))
            if (isinstance(candidate, dict) and candidate.get("mouse_hand") == args.mouse_hand
                    and candidate.get("contrast", False) == args.contrast
                    and isinstance(candidate.get("close"), (int, float))
                    and isinstance(candidate.get("open"), (int, float))
                    and .05 <= candidate["close"] < candidate["open"] <= 2):
                saved = candidate
        except (OSError, ValueError):
            print("Could not read saved calibration; using defaults.", flush=True)
    args.pinch_close = args.pinch_close if args.pinch_close is not None else saved.get("close", .35)
    args.pinch_open = args.pinch_open if args.pinch_open is not None else saved.get("open", .55)
    if not .05 <= args.pinch_close < args.pinch_open <= 2:
        parser.error("Require .05 <= --pinch-close < --pinch-open <= 2")
    if not 1 <= args.drag_gain <= 4:
        parser.error("--drag-gain must be between 1 and 4")
    if not .05 <= args.active_margin <= .4:
        parser.error("--active-margin must be between .05 and .4")
    if args.exposure is not None and not math.isfinite(args.exposure):
        parser.error("--exposure must be finite")
    api = setup_api()
    if not args.model.is_file():
        parser.error("Missing model. Run tools/download_model.py first.")
    camera, output = None, None
    detector = None
    camera_settings = None
    try:
        with create_landmarker(args.model) as landmarker:
            if args.check or args.check_camera:
                if args.check_camera:
                    camera = open_camera(args.camera)
                    if args.exposure is not None:
                        camera_settings = configure_exposure(camera, args.exposure)
                    frame = None
                    for _ in range(20):
                        ok, frame = camera.read()
                        if ok and frame is not None:
                            break
                    if frame is None:
                        raise RuntimeError("Camera opened but returned no frame.")
                else:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                result = landmarker.detect_for_video(mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), 0)
                print(f"PASS: model inference, frame={frame.shape}, hands={len(result.hand_landmarks)}. "
                      "No desktop input sent; no image saved.")
                return
            if args.gesture_backend=='yolo':
                from live_detector import LiveDetector,match_gesture,click_status,fused_pinch_ratio
                detector=LiveDetector(args.weights,args.detector_device)
                print(f'LIVE DETECTOR: {args.weights}; device={args.detector_device}',flush=True)
            probe = Probe(api)
            if args.control:
                matches = find_windows(api, args.target_title)
                if len(matches) != 1:
                    parser.error(f"Expected one game window, found {len(matches)}. Check --target-title.")
                probe.bind(matches[0][0])
                print(f"Probe elevated={process_elevation(os.getpid())}. "
                      "Game input previously worked with administrator privileges.", flush=True)
            output = Output(probe)
            camera = open_camera(args.camera)
            if args.exposure is not None:
                camera_settings = configure_exposure(camera, args.exposure)
            pinch = PinchState(close=args.pinch_close, open=args.pinch_open,
                               preserve_ready_on_loss=detector is not None)
            keys = FistKeyGestureState() if detector else KeyGestureState()
            pointer, last = DragPointer(args.drag_gain, args.active_margin), time.monotonic()
            tracker = HandRoleTracker()
            enhancer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if args.contrast else None
            pending_arm = None
            calibration = None
            previous_keys = {}
            failures, fps = 0, 0.0
            last_model_log = 0
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            print(f"Preview ready. Mouse hand: {args.mouse_hand}. Swap labels: {args.swap_hands}.\n"
                  + ("Other hand: fist 0.2s to unlock one key, then V / open palm 0.3s for E / ESC.\n" if detector else
                     "Other hand: fist to unlock, V for E, open palm for ESC.\n")
                  + "S in preview: correct reversed handedness labels and pause input.\n"
                  "C in preview: calibrate OPEN fingers for 4s, then PINCH for 4s.\n"
                  f"Pinch close/open: {args.pinch_close}/{args.pinch_open}; drag gain: {args.drag_gain}.\n"
                  "A in preview: arm after 3 seconds (switch to game). F8: toggle arm.\n"
                  "F10: disarm. F11 or Q in preview: quit. No video is recorded.", flush=True)
            while True:
                now = time.monotonic()
                with output.lock:
                    output.heartbeat = now
                pressed = {}
                for vk in (0x77, 0x79, 0x7A):
                    state = bool(api.GetAsyncKeyState(vk) & 0x8000)
                    pressed[vk] = state and not previous_keys.get(vk, False)
                    previous_keys[vk] = state
                if pressed[0x7A]:
                    break
                if pressed[0x79]:
                    pending_arm = None
                    calibration = None
                    output.stop("DISARMED: F10")
                if args.control and pressed[0x77] and calibration is None:
                    pending_arm = None
                    if output.armed:
                        output.stop("DISARMED: F8")
                    else:
                        output.arm()
                    pinch.reset()
                    keys.reset()
                    pointer.reset()
                if pending_arm is not None and now >= pending_arm:
                    pending_arm = None
                    output.arm()
                    pinch.reset()
                    keys.reset()
                    pointer.reset()
                ok, frame = camera.read()
                if not ok or frame is None:
                    output.stop("DISARMED: camera read failed")
                    failures += 1
                    if failures >= 10:
                        raise RuntimeError("Camera stopped returning frames.")
                    continue
                failures = 0
                frame = cv2.flip(frame, 1)
                inference_frame = frame
                if enhancer is not None:
                    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                    enhanced = enhancer.apply(lab[:, :, 0])
                    lab[:, :, 0] = cv2.addWeighted(lab[:, :, 0], .5, enhanced, .5, 0)
                    inference_frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
                rgb = cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
                detection=detector.infer(inference_frame) if detector else None
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                                     time.monotonic_ns() // 1_000_000)
                current = time.monotonic()
                dt, last = current - last, current
                fps = 0.9 * fps + 0.1 / max(dt, 0.001)
                height, width = frame.shape[:2]
                selected, stable_sides = tracker.update(result.hand_landmarks, result.handedness,
                                                        current, args.swap_hands)
                mouse = selected.get(args.mouse_hand)
                key_side = "Left" if args.mouse_hand == "Right" else "Right"
                key_hand = selected.get(key_side)
                cursor, ratio, key_gesture = None, None, None
                if mouse:
                    cursor, ratio, _ = hand_features(mouse[0], width, height)
                if key_hand:
                    _, _, key_gesture = hand_features(key_hand[0], width, height)
                decision_ratio=ratio
                model_status='RULES backend'
                if detection is not None:
                    mouse_match=match_gesture(mouse[0] if mouse else None,detection['boxes'])
                    key_match=match_gesture(key_hand[0] if key_hand else None,detection['boxes'])
                    from research.common import CLASSES
                    mouse_class=CLASSES[mouse_match['cls']] if mouse_match else None
                    decision_ratio=fused_pinch_ratio(ratio,mouse_match,pinch.close,pinch.open,pinch.held)
                    key_gesture={0:'other',1:'ESC',2:'neutral',3:'E'}.get(key_match['cls']) if key_match else None
                    gap=f'{ratio:.2f}' if ratio is not None else '-'
                    model_status=f"YOLO + gap {gap} | DOWN <= {pinch.close:.2f} | UP >= {pinch.open:.2f}"
                if calibration is not None:
                    output.reason = calibration.instruction(current)
                    try:
                        calibrated = calibration.update(ratio, current)
                        if calibrated is not None:
                            pinch.close, pinch.open = calibrated
                            args.pinch_close, args.pinch_open = calibrated
                            output.reason = f"CALIBRATED: {pinch.close:.2f}/{pinch.open:.2f}; re-arm to test"
                            print(output.reason, flush=True)
                            try:
                                CALIBRATION.write_text(json.dumps({
                                    "mouse_hand": args.mouse_hand, "contrast": args.contrast,
                                    "close": pinch.close, "open": pinch.open}, indent=2), encoding="utf-8")
                            except OSError as exc:
                                print(f"Calibration works this session but could not save it: {exc}", flush=True)
                            calibration = None
                    except ValueError as exc:
                        output.reason = f"CALIBRATION FAILED: {exc}"
                        print(output.reason, flush=True)
                        calibration = None
                if output.mouse_up_at is not None:
                    # Finish the previous minimum-duration click before accepting another.
                    pinch.candidate = None
                    mouse_event = None
                else:
                    mouse_event = pinch.update(decision_ratio, current)
                key_event = keys.update(key_gesture, current)
                if output.armed:
                    try:
                        screen_cursor = pointer.update(cursor, client_rect(api, probe.target), current, mouse_event)
                        output.apply(screen_cursor, mouse_event, key_event)
                    except RuntimeError as exc:
                        output.stop(str(exc))
                else:
                    pinch.reset()
                    keys.reset()
                    pointer.reset()
                light_status = brightness_hint(frame, mouse[0] if mouse else None)
                hint = (click_status(output.armed,mouse is not None,mouse_match,pinch.ready,probe.mouse_held,
                                     ratio,pinch.close,pinch.open) if detection is not None
                        else mouse_hand_hint(mouse[0] if mouse else None, ratio, pinch))
                if detection is not None and pinch.release_required and output.armed:
                    hint='TRACK LOST DURING DRAG: release pinch once before a new press'
                if detection is not None and current-last_model_log>=1:
                    print('MODEL STATE '+json.dumps({'armed':output.armed,'mouse_visible':mouse is not None,
                        'class':mouse_class,'score':mouse_match['conf'] if mouse_match else None,
                        'finger_gap':ratio,'close_threshold':pinch.close,'open_threshold':pinch.open,
                        'key_class':CLASSES[key_match['cls']] if key_match else None,
                        'key_score':key_match['conf'] if key_match else None,'key_ready':keys.ready,
                        'last_key_sent':output.last_key,
                        'ready':pinch.ready,'button_down':probe.mouse_held,'down_count':output.mouse_down_count,
                        'up_count':output.mouse_up_count,'status':hint}),flush=True)
                    last_model_log=current
                annotate(frame, result, args.mouse_hand, args.swap_hands, stable_sides, decision_ratio,
                         pinch.close,probe.mouse_held if detector else None)
                if detection is not None:
                    for box in detection['boxes']:
                        x1,y1,x2,y2=box['xyxy']
                        cv2.rectangle(frame,(int(x1*width),int(y1*height)),(int(x2*width),int(y2*height)),(80,220,120),1)
                        cv2.putText(frame,f"{CLASSES[box['cls']]} {box['conf']:.2f}",(max(0,int(x1*width)),max(18,int(y1*height))),cv2.FONT_HERSHEY_SIMPLEX,.5,(80,220,120),1)
                margin = args.active_margin
                cv2.rectangle(frame, (int(width * margin), int(height * margin)),
                              (int(width * (1 - margin)), int(height * (1 - margin))), (190, 190, 190), 1)
                canvas = np.zeros((height + 395, width, 3), dtype=np.uint8)
                canvas[:height] = frame
                status = ("PREVIEW ONLY" if not args.control else
                          f"ARM IN {max(0, math.ceil(pending_arm - current))}s - focus game"
                          if pending_arm is not None else "ARMED" if output.armed else "DISARMED")
                last_key = (f"{output.last_key} ({max(0, current - output.last_key_at):.1f}s ago)"
                            if output.last_key else "NONE")
                lines = [f"{status} | FPS {fps:.1f}",model_status,
                         (f"Mouse {args.mouse_hand} | MODEL {mouse_class or '-'} | score {mouse_match['conf']:.2f}" if mouse_match else f"Mouse {args.mouse_hand} | MODEL: no matching detection") if detection is not None else
                         (f"Mouse: {args.mouse_hand}  pinch: {ratio:.2f}/{args.pinch_close:.2f}  ready: {pinch.ready}" if ratio is not None else "Mouse hand not visible"),
                         hint,
                         f"Mouse events: DOWN {output.mouse_down_count} / UP {output.mouse_up_count}",
                         (f"Key {key_side} | {CLASSES[key_match['cls']] if key_match else 'NO MATCH'} | "
                          + ('PAUSED' if not output.armed else 'READY: V / palm 0.3s' if keys.ready else 'FIST 0.2s to unlock')) if detector else
                         f"Key hand: {key_side} | pose: {POSE_LABELS.get(key_gesture, 'NOT VISIBLE')} | {'READY' if keys.ready else 'LOCKED'}",
                         f"Left button: {'DOWN' if probe.mouse_held else 'UP'} | Last key SENT: {last_key}",
                         light_status,
                         (f"C: calibrate gap | drag gain {args.drag_gain:.1f} | range {1 - 2 * margin:.0%}" if detector else
                          calibration.instruction(current) if calibration else f"C: calibrate | drag gain {args.drag_gain:.1f} | range {1 - 2 * margin:.0%}"),
                         f"Mirror preview | labels: {'SWAPPED' if args.swap_hands else 'DEFAULT'} | S: correct labels",
                         "A: arm in 3s | F8: arm toggle | F10: disarm",
                         ("F11 / Q: quit | fist -> V(E) / palm(ESC)" if detector else
                          "F11 / Q: quit | key hand: fist -> V(E) / palm(ESC)"),
                         output.reason[:78]]
                for i, line in enumerate(lines):
                    cv2.putText(canvas, line, (12, height + 25 + i * 29), cv2.FONT_HERSHEY_SIMPLEX,
                                0.49, (70, 230, 100) if i == 0 and output.armed else (225, 225, 225), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord('a'), ord('A')) and args.control and calibration is None:
                    output.stop("ARM COUNTDOWN")
                    pending_arm = time.monotonic() + 3
                if key in (ord('s'), ord('S')):
                    output.stop("DISARMED: hand labels corrected; re-arm when ready")
                    pending_arm = None
                    calibration = None
                    args.swap_hands = not args.swap_hands
                    tracker.reset()
                    pinch.reset()
                    keys.reset()
                    pointer.reset()
                    print(f"Hand labels: {'SWAPPED' if args.swap_hands else 'DEFAULT'}. "
                          f"Physical {args.mouse_hand} controls mouse. "
                          + ("Use --swap-hands on next launch to keep this setting."
                             if args.swap_hands else "Launch without --swap-hands for this setting."), flush=True)
                if key in (ord('c'), ord('C')):
                    output.stop("CALIBRATING - no game input")
                    pending_arm = None
                    calibration = PinchCalibration(time.monotonic())
                    pinch.reset()
                    keys.reset()
                    pointer.reset()
                    print("Calibration: OPEN thumb/index for 4 seconds, then PINCH for 4 seconds. "
                          "Watch the preview countdown. Other hand can stay out of view.", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if output:
            output.close()
        if detector:
            detector.close()
        if camera:
            if camera_settings is not None:
                camera.set(cv2.CAP_PROP_EXPOSURE, camera_settings[1])
                camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, camera_settings[0])
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
