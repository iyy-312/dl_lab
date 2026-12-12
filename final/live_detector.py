"""Use the isolated CUDA environment without changing the camera environment."""
from pathlib import Path
import json
import queue
import struct
import subprocess
import threading
import math
from research.common import CLASSES,iou,landmark_box

ROOT=Path(__file__).resolve().parent


def fused_pinch_ratio(ratio,match,close,release,held):
    """The model grants a new press; measured fingertip separation always releases."""
    if ratio is None or not math.isfinite(ratio): return None
    if held or ratio>=release: return ratio
    if match is not None and match['cls']==0: return ratio
    return max(ratio,close+.01)


def click_status(armed,visible,match,ready,held,ratio=None,close=.35,release=.55):
    if not armed: return 'PAUSED: A / F8 to enable game control'
    if not visible: return 'NO MOUSE HAND: check Right/Left role'
    if not ready: return 'UNLOCK: separate thumb/index briefly before pinching'
    if held:
        return ('RELEASING: fingers separated, confirming mouse up' if ratio is not None and ratio>=release else
                'BUTTON DOWN: keep tips together to drag, separate to release')
    if match is None: return 'NO MATCH: model has no confident box for this hand'
    if match['cls']!=0: return f"WAIT: model sees {CLASSES[match['cls']]}, need pinch"
    if ratio is not None and ratio>close: return 'FINGERS APART: model says pinch, but distance blocks DOWN'
    return 'PINCH recognized: confirming mouse press'


def match_gesture(hand,boxes):
    if hand is None: return None
    bounds=landmark_box(hand)
    if bounds is None: return None
    candidates=sorted([(iou(bounds,b['xyxy']),i) for i,b in enumerate(boxes)],reverse=True)
    if not candidates or candidates[0][0]<.25: return None
    if len(candidates)>1 and candidates[0][0]-candidates[1][0]<.05: return None
    return boxes[candidates[0][1]]


class LiveDetector:
    def __init__(self,weights,device='0',conf=.5):
        self.messages=queue.Queue()
        (ROOT/'tmp').mkdir(exist_ok=True)
        self.log=(ROOT/'tmp/detector_worker.log').open('a',encoding='utf-8')
        self.process=subprocess.Popen([str(ROOT/'.venv-train/Scripts/python.exe'),'-u',
            str(ROOT/'tools/detector_worker.py'),'--weights',str(weights),'--device',device,'--conf',str(conf)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        def read():
            for line in self.process.stdout:
                try: self.messages.put(json.loads(line))
                except ValueError: continue
            self.messages.put({'error':'Detector worker exited'})
        threading.Thread(target=read,daemon=True).start()
        try:
            info=self.receive(60)
            if not info.get('ready'): raise RuntimeError('Detector not ready')
        except Exception:
            self.close();raise

    def receive(self,timeout):
        try: value=self.messages.get(timeout=timeout)
        except queue.Empty: raise RuntimeError('Detector timed out; input must remain disarmed')
        if value.get('error'): raise RuntimeError(value['error'])
        return value

    def infer(self,frame):
        height,width=frame.shape[:2]
        body=frame.tobytes()
        self.process.stdin.write(struct.pack('<III',width,height,len(body)))
        self.process.stdin.write(body);self.process.stdin.flush()
        return self.receive(.5)

    def close(self):
        try:
            if self.process.stdin: self.process.stdin.close()
            self.process.wait(timeout=2)
        except (OSError,subprocess.TimeoutExpired):
            self.process.kill();self.process.wait(timeout=2)
        self.log.close()
