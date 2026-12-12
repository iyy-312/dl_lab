"""GPU inference worker. Raw frames enter stdin; JSON detections leave stdout."""
import argparse
import contextlib
import json
import struct
import sys
import time


def exact(stream,size):
    chunks=bytearray()
    while len(chunks)<size:
        part=stream.read(size-len(chunks))
        if not part: raise EOFError
        chunks.extend(part)
    return chunks


def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',required=True)
    p.add_argument('--device',default='0');p.add_argument('--conf',type=float,default=.5)
    a=p.parse_args()
    channel=sys.stdout
    def reply(value): channel.write(json.dumps(value)+'\n');channel.flush()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import numpy as np
            import torch
            from ultralytics import YOLO
            if a.device!='cpu' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
            model=YOLO(a.weights)
            names=[model.names[i] for i in range(len(model.names))]
            if names!=['pinch','open_palm','fist','victory']: raise RuntimeError('Not a four-class gesture checkpoint')
            model.predict(np.zeros((480,640,3),np.uint8),device=a.device,conf=a.conf,verbose=False)
        reply({'ready':True,'device':a.device,'classes':names})
        while True:
            header=exact(sys.stdin.buffer,12)
            width,height,size=struct.unpack('<III',header)
            if not 0<width<=4096 or not 0<height<=4096 or size!=width*height*3: raise ValueError('Invalid frame dimensions')
            frame=np.frombuffer(exact(sys.stdin.buffer,size),np.uint8).reshape(height,width,3)
            start=time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                result=model.predict(frame,imgsz=640,conf=a.conf,device=a.device,verbose=False)[0]
                boxes=[]
                for cls,score,coords in zip(result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.xyxyn.cpu().tolist()):
                    boxes.append({'cls':int(cls),'conf':float(score),'xyxy':coords})
            reply({'boxes':boxes,'inference_ms':(time.perf_counter()-start)*1000})
    except EOFError: pass
    except Exception as exc:
        reply({'error':str(exc)})
        raise


if __name__=='__main__': main()
