"""Review every box/class; explicitly approve positives or verified empty images."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from research.common import ROOT,CLASSES,parse_labels,format_labels,read_json,write_json,digest,review_progress


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--session",required=True)
    p.add_argument("--all",action="store_true",help="Revisit already approved/excluded images too")
    a=p.parse_args(); folder=ROOT/"data/raw"/a.session
    if folder.resolve().parent!=(ROOT/"data/raw").resolve(): p.error("Invalid session path")
    if not (folder/"metadata.json").exists(): p.error("Unknown capture session")
    images=sorted((folder/"images").glob("*.jpg"))
    if not images: p.error("No captured images")
    reviews=read_json(folder/"reviews.json") if (folder/"reviews.json").exists() else {}
    excluded=read_json(folder/"excluded.json") if (folder/"excluded.json").exists() else {}
    progress=review_progress(folder)
    decided=set(progress["approved"]+progress["excluded"])
    if not a.all and not progress["pending"]:
        print(f"{a.session}: all images already reviewed or excluded.",flush=True)
        return
    index=0 if a.all else next(i for i,v in enumerate(images) if v.name not in decided)
    state={"boxes":[],"start":None,"drag":None,"cls":0,"negative":False,"shape":None,"selected":None}
    def mouse(event,x,y,flags,unused):
        if state["shape"] is None: return
        h,w=state["shape"]
        if y>=h and event==cv2.EVENT_LBUTTONDOWN: return
        x,y=max(0,min(w-1,x)),max(0,min(h-1,y))
        if event==cv2.EVENT_LBUTTONDOWN: state["start"]=(x,y)
        elif event==cv2.EVENT_MOUSEMOVE and state["start"]: state["drag"]=(x,y)
        elif event==cv2.EVENT_LBUTTONUP and state["start"]:
            sx,sy=state["start"]; state["start"]=state["drag"]=None
            if abs(x-sx)>4 and abs(y-sy)>4:
                state["boxes"].append({"cls":state["cls"],"xyxy":[min(x,sx)/w,min(y,sy)/h,max(x,sx)/w,max(y,sy)/h]})
                state["selected"]=len(state["boxes"])-1
                state["negative"]=False
            else:
                hits=[((b['xyxy'][2]-b['xyxy'][0])*(b['xyxy'][3]-b['xyxy'][1]),i)
                      for i,b in enumerate(state['boxes'])
                      if b['xyxy'][0]<=x/w<=b['xyxy'][2] and b['xyxy'][1]<=y/h<=b['xyxy'][3]]
                state['selected']=min(hits)[1] if hits else None
                if state['selected'] is not None: state['cls']=state['boxes'][state['selected']]['cls']
    cv2.namedWindow("Review Labels",cv2.WINDOW_AUTOSIZE); cv2.setMouseCallback("Review Labels",mouse)
    loaded=None
    try:
        while 0<=index<len(images):
            image=images[index]
            if loaded!=index:
                raw=cv2.imread(str(image))
                if raw is None: raise RuntimeError(f"Cannot read {image}")
                h,w=raw.shape[:2]; state["shape"]=(h,w)
                label=folder/"labels"/image.with_suffix(".txt").name
                proposal=folder/"proposals"/label.name
                state["boxes"]=parse_labels((label if label.exists() else proposal).read_text(encoding="utf-8")) if label.exists() or proposal.exists() else []
                state["negative"]=bool(reviews.get(image.name,{}).get("negative"))
                state["selected"]=0 if len(state["boxes"])==1 else None
                if state["selected"] is not None: state["cls"]=state["boxes"][0]["cls"]
                state["start"]=state["drag"]=None; loaded=index
            frame=raw.copy()
            for i,b in enumerate(state["boxes"]):
                x1,y1,x2,y2=b["xyxy"]
                color=(80,230,100) if i==state['selected'] else (40,210,255)
                cv2.rectangle(frame,(int(x1*w),int(y1*h)),(int(x2*w),int(y2*h)),color,2)
                cv2.putText(frame,CLASSES[b["cls"]],(int(x1*w),max(15,int(y1*h))),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1)
            if state["start"] and state["drag"]: cv2.rectangle(frame,state["start"],state["drag"],(255,180,80),1)
            view=np.zeros((h+160,w,3),np.uint8); view[:h]=frame
            status=('APPROVED' if image.name in decided and image.name in reviews else
                    'EXCLUDED' if image.name in decided and image.name in excluded else 'PENDING')
            lines=[f"{a.session} {index+1}/{len(images)} {image.name} | {status}",
                   "1 pinch | 2 palm | 3 fist | 4 victory | click: SELECT box",
                   f"Class: {CLASSES[state['cls']]} | boxes {len(state['boxes'])} | drag: ADD box",
                   "X: clear/redraw | U: undo box | 0: confirm NO target gestures",
                   "ENTER/S: approve | N: EXCLUDE unusable | B: previous | Q: quit",
                   "Check ALL hands/classes. Proposals are NOT ground truth."]
            for i,line in enumerate(lines): cv2.putText(view,line,(8,h+22+i*25),cv2.FONT_HERSHEY_SIMPLEX,.43,(230,230,230),1,cv2.LINE_AA)
            cv2.imshow("Review Labels",view); key=cv2.waitKey(20)&255
            if key in (ord('q'),27) or cv2.getWindowProperty("Review Labels",cv2.WND_PROP_VISIBLE)<1: break
            if ord('1')<=key<=ord('4'):
                state["cls"]=key-ord('1')
                if state['selected'] is not None: state['boxes'][state['selected']]['cls']=state['cls']
            if key==ord('x'): state["boxes"]=[]; state["negative"]=False; state['selected']=None
            if key==ord('u') and state["boxes"]: state["boxes"].pop(); state['selected']=None
            if key==ord('0'): state["boxes"]=[]; state["negative"]=True; state['selected']=None
            if key in (13,10,ord('s')):
                if not state["boxes"] and not state["negative"]:
                    print("No boxes: draw every visible target hand, or press 0 only if no target gesture is present.",flush=True)
                    continue
                label.parent.mkdir(exist_ok=True)
                label.write_text(format_labels(state["boxes"]),encoding="utf-8")
                reviews[image.name]={"approved_utc":datetime.now(timezone.utc).isoformat(),"negative":not state["boxes"],
                    "image_sha256":digest(image),"label_sha256":digest(label)}
                excluded.pop(image.name,None)
                write_json(folder/"reviews.json",reviews); write_json(folder/"excluded.json",excluded)
                decided.add(image.name); index+=1
                if not a.all:
                    while index<len(images) and images[index].name in decided: index+=1
            elif key==ord('n'):
                excluded[image.name]={"excluded_utc":datetime.now(timezone.utc).isoformat(),
                    "image_sha256":digest(image),"reason":"user excluded after visual review"}
                reviews.pop(image.name,None)
                write_json(folder/"excluded.json",excluded); write_json(folder/"reviews.json",reviews)
                decided.add(image.name); index+=1
                if not a.all:
                    while index<len(images) and images[index].name in decided: index+=1
            elif key==ord('b'): index=max(0,index-1)
    finally: cv2.destroyAllWindows()
    print(f"Approved {len(reviews)}, excluded {len(excluded)}, total {len(images)} in {a.session}.",flush=True)


if __name__=="__main__": main()
