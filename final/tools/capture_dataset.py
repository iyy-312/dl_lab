"""Guided local recording. Saves proposed labels separately; all need human review."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import mediapipe as mp
import numpy as np
from gesture_control import create_landmarker, open_camera, MODEL
from research.common import ROOT, CLASSES, landmark_box, format_labels, write_json

PROMPTS=["PINCH thumb + index; keep other fingers clearly separate from a fist",
         "OPEN PALM: extend fingers", "FIST: fold fingers", "V SIGN: index + middle extended",
         "BACKGROUND: remove both hands"]


def read_frame(camera, attempts=10):
    """Allow a transient empty frame while a webcam driver starts or recovers."""
    for attempt in range(attempts):
        ok, frame = camera.read()
        if ok and frame is not None and frame.size:
            return frame
        time.sleep(.05)
    return None


def open_capture_camera(index):
    for backend in ("default", "msmf"):
        camera = None
        try:
            if backend == "default":
                camera = open_camera(index)
            else:
                camera = cv2.VideoCapture(index, cv2.CAP_MSMF)
                if not camera.isOpened():
                    camera.release()
                    continue
                camera.set(cv2.CAP_PROP_FRAME_WIDTH,640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
                camera.set(cv2.CAP_PROP_FPS,30)
            frame = read_frame(camera, attempts=40)
            if frame is not None:
                print(f"Camera ready ({backend}), frame={frame.shape}.",flush=True)
                return camera, frame
        except (RuntimeError, cv2.error) as exc:
            print(f"Camera startup retry: {exc}",flush=True)
        if camera is not None:
            camera.release()
        time.sleep(.4)
    raise RuntimeError("Camera did not return valid frames after warm-up. Close other camera apps and retry.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session",required=True,help="Unique physical capture batch, e.g. s01")
    p.add_argument("--person",default="p01")
    p.add_argument("--condition",choices=("normal","bright","dim","mixed"),default="normal")
    p.add_argument("--split",choices=("train","val","test"),required=True)
    p.add_argument("--camera",type=int,default=0)
    p.add_argument("--seconds",type=float,default=10)
    p.add_argument("--sample-hz",type=float,default=2)
    p.add_argument("--resume",action="store_true",help="Append safely to an existing session; restart the guided poses")
    a=p.parse_args()
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+",v) for v in (a.session,a.person)):
        p.error("session/person must use letters, digits, underscore or hyphen")
    if not 3<=a.seconds<=120 or not .2<=a.sample_hz<=5: p.error("seconds 3-120; sample-hz .2-5")
    folder=ROOT/"data/raw"/a.session
    stamp=datetime.now(timezone.utc).isoformat()
    if folder.exists():
        if not a.resume: p.error("Session already exists; use --resume to append safely, or choose a new session.")
        metadata=json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
        if any(metadata.get(k)!=v for k,v in {"session":a.session,"person":a.person,"condition":a.condition,
                                               "split":a.split,"classes":CLASSES}.items()):
            p.error("Cannot change person/split/condition/classes when resuming a session")
    else:
        folder.mkdir(parents=True)
        metadata={"session":a.session,"person":a.person,"condition":a.condition,
            "split":a.split,"mirrored":True,"classes":CLASSES,"sample_hz":a.sample_hz,"created_utc":stamp,
            "proposal_source":"guided prompt plus MediaPipe box; not ground truth; human review required"}
    for child in ("images","proposals","labels"): (folder/child).mkdir(exist_ok=True)
    metadata.setdefault("capture_runs",[]).append({"started_utc":stamp,"seconds_per_pose":a.seconds,"sample_hz":a.sample_hz})
    write_json(folder/"metadata.json",metadata)
    first_index=max((int(v.stem) for v in (folder/"images").glob("*.jpg") if v.stem.isdigit()),default=-1)+1
    camera=None
    try:
        camera,pending_frame=open_capture_camera(a.camera)
        with create_landmarker(MODEL) as detector, (folder/"frames.jsonl").open("a",encoding="utf-8") as log:
            phase,count=0,first_index
            completed=False
            deadline=None
            last_saved=0
            cv2.namedWindow("Dataset Capture",cv2.WINDOW_AUTOSIZE)
            print("Press SPACE to start a guided batch (4 gestures + background). Q stops. "
                  "Only this program saves data; it sends no game input.",flush=True)
            while phase<5:
                raw=pending_frame if pending_frame is not None else read_frame(camera)
                pending_frame=None
                if raw is None: raise RuntimeError("Camera stopped returning frames after retries")
                raw=cv2.flip(raw,1)
                now=time.monotonic()
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)),time.monotonic_ns()//1_000_000)
                if deadline is not None and now>=deadline+a.seconds:
                    phase+=1
                    if phase==5:
                        completed=True
                        break
                    deadline=now+3
                if deadline is not None and now>=deadline and now-last_saved>=1/a.sample_hz:
                    name=f"{count:06d}.jpg"
                    if not cv2.imwrite(str(folder/"images"/name),raw): raise RuntimeError("Could not save image")
                    boxes=[]
                    if phase<4 and len(result.hand_landmarks)==1:
                        bbox=landmark_box(result.hand_landmarks[0])
                        if bbox: boxes=[{"cls":phase,"xyxy":bbox}]
                    (folder/"proposals"/Path(name).with_suffix(".txt")).write_text(format_labels(boxes),encoding="utf-8")
                    log.write(json.dumps({"image":name,"prompt":CLASSES[phase] if phase<4 else "background",
                        "captured_utc":datetime.now(timezone.utc).isoformat(),"hands_found":len(result.hand_landmarks),
                        "proposal_only":True})+"\n")
                    log.flush(); count+=1; last_saved=now
                height,width=raw.shape[:2]
                display=np.zeros((height+150,width,3),np.uint8); display[:height]=raw
                state="SPACE: start / pause" if deadline is None else (
                    f"PREPARE {max(0,deadline-now):.1f}s" if now<deadline else f"RECORDING {max(0,deadline+a.seconds-now):.1f}s")
                lines=[f"{a.session} | {a.split} | {a.condition} | saved {count}",
                       f"{phase+1}/5 {PROMPTS[phase]}",state,
                       "Move slowly: center, corners, near/far. Keep ONE hand visible.",
                       "SPACE: restart current pose countdown | Q: finish partial batch"]
                for i,line in enumerate(lines):
                    cv2.putText(display,line,(8,height+22+i*27),cv2.FONT_HERSHEY_SIMPLEX,.43,(230,230,230),1,cv2.LINE_AA)
                cv2.imshow("Dataset Capture",display)
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27) or cv2.getWindowProperty("Dataset Capture",cv2.WND_PROP_VISIBLE)<1: break
                if key==32: deadline=now+3 if deadline is None else None
        if completed:
            write_json(folder/"capture_complete.json",{"completed_utc":datetime.now(timezone.utc).isoformat(),
                "run_started_utc":stamp,"new_images":count-first_index,"five_phases_finished":True})
        print(f"Saved {count} candidate frames to {folder}. None are ground truth until reviewed.")
    finally:
        if camera: camera.release()
        cv2.destroyAllWindows()


if __name__=="__main__": main()
