"""Read-only train/validation label audit. Geometry flags are not new labels."""
from pathlib import Path
import sys,json,csv,collections
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import mediapipe as mp
from research.common import ROOT,read_json,write_json,digest,iou,landmark_box
from gesture_core import hand_features
from gesture_control import MODEL

OUT=ROOT/'experiments/pinch_audit_v1'


def render_extra_sheets():
    """Render all pinch labels plus representative non-pinch examples."""
    import math
    audit=read_json(OUT/'audit.json')
    manifest=read_json(ROOT/'data/gesture_v1/manifest.json')
    flagged=[r for r in audit['rows'] if r['class']=='pinch' and (r['ratio'] is None or r['ratio']>.7056)]
    groups=[(f'flagged_{i//18+1}',flagged[i:i+18]) for i in range(0,len(flagged),18)]
    for label in ('open_palm','fist','victory'):
        examples=[r for r in audit['rows'] if r['class']==label]
        groups.append((label+'_examples',[examples[int(i)] for i in np.linspace(0,len(examples)-1,9)]))
    negatives=[s for s in manifest['samples'] if s['split']!='test' and not s['boxes']]
    groups.append(('background_examples',[dict(s,box=[0,0,1,1],ratio=None) for s in
        [negatives[int(i)] for i in np.linspace(0,len(negatives)-1,9)]]))
    for title,selected in groups:
        canvas=np.full((math.ceil(len(selected)/3)*260,720,3),245,np.uint8)
        for i,row in enumerate(selected):
            source=ROOT/'data/gesture_v1/images'/row['split']/row['name']
            frame=cv2.imread(str(source));h,w=frame.shape[:2]
            x1,y1,x2,y2=row['box']
            left=max(0,int(x1*w)-15);top=max(0,int(y1*h)-15)
            crop=frame[top:min(h,int(y2*h)+15),left:min(w,int(x2*w)+15)].copy()
            if 'thumb' in row:
                cv2.line(crop,tuple(int(v-o) for v,o in zip(row['thumb'],(left,top))),
                    tuple(int(v-o) for v,o in zip(row['index'],(left,top))),(255,0,255),2)
            scale=min(230/crop.shape[1],214/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale)
            y=(i//3)*260;x=(i%3)*240
            canvas[y:y+crop.shape[0],x:x+crop.shape[1]]=crop
            cv2.putText(canvas,row['name'],(x+3,y+232),cv2.FONT_HERSHEY_SIMPLEX,.35,(20,20,20),1)
            ratio=row.get('ratio')
            text=(f'gap/palm={ratio:.2f}' if ratio is not None else
                  'background / no gesture boxes' if title=='background_examples' else 'no matched landmarks')
            cv2.putText(canvas,text,(x+3,y+252),cv2.FONT_HERSHEY_SIMPLEX,.43,(20,20,20),1)
        cv2.imwrite(str(OUT/(title+'.jpg')),canvas)
    sampled=set()
    for session in sorted({r['session'] for r in audit['rows']}):
        rows=[r for r in audit['rows'] if r['class']=='pinch' and r['session']==session]
        sampled.update(rows[int(i)]['name'] for i in np.linspace(0,len(rows)-1,min(6,len(rows))))
    # The remaining sheets complete visual coverage, rather than extrapolating from flags.
    seen=sampled|{r['name'] for r in flagged}
    remaining=[r for r in audit['rows'] if r['class']=='pinch' and r['name'] not in seen]
    for start in range(0,len(remaining),18):
        selected=remaining[start:start+18]
        canvas=np.full((math.ceil(len(selected)/3)*260,720,3),245,np.uint8)
        for i,row in enumerate(selected):
            frame=cv2.imread(str(ROOT/'data/gesture_v1/images'/row['split']/row['name']))
            h,w=frame.shape[:2];x1,y1,x2,y2=row['box']
            left=max(0,int(x1*w)-15);top=max(0,int(y1*h)-15)
            crop=frame[top:min(h,int(y2*h)+15),left:min(w,int(x2*w)+15)].copy()
            scale=min(230/crop.shape[1],214/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale)
            y=(i//3)*260;x=(i%3)*240
            canvas[y:y+crop.shape[0],x:x+crop.shape[1]]=crop
            cv2.putText(canvas,row['name'],(x+3,y+232),cv2.FONT_HERSHEY_SIMPLEX,.35,(20,20,20),1)
            cv2.putText(canvas,'pinch label / no overlay',(x+3,y+252),cv2.FONT_HERSHEY_SIMPLEX,.43,(20,20,20),1)
        cv2.imwrite(str(OUT/f'remaining_{start//18+1}.jpg'),canvas)
    write_json(OUT/'visual_review_scope.json',{'flagged':[r['name'] for r in flagged],
        'evenly_spaced_pinch':sorted(sampled),'initial_review_union':len(seen),
        'remaining_pinch':[r['name'] for r in remaining],
        'total_pinch_rendered':len(seen)+len(remaining),
        'other_class_examples':27,'background_examples':9})
    print('Rendered',len(groups)+math.ceil(len(remaining)/18),'additional sheets; total pinch coverage:',len(seen)+len(remaining))


def main():
    if OUT.exists(): raise SystemExit('Audit exists; preserve prior results and inspect it.')
    manifest=ROOT/'data/gesture_v1/manifest.json'
    fingerprint=digest(manifest)
    data=read_json(manifest)
    rows=[]
    config=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        num_hands=2,min_hand_detection_confidence=.6,min_hand_presence_confidence=.6)
    with mp.tasks.vision.HandLandmarker.create_from_options(config) as detector:
        for sample in data['samples']:
            if sample['split']=='test' or not sample['boxes']: continue
            path=ROOT/'data/gesture_v1/images'/sample['split']/sample['name']
            assert digest(path)==sample['image_sha256']
            image=cv2.imread(str(path));h,w=image.shape[:2]
            result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
            for gt in sample['boxes']:
                row={'name':sample['name'],'split':sample['split'],'session':sample['session'],'condition':sample['condition'],
                     'class':data['classes'][gt['cls']],'box':gt['xyxy'],'ratio':None,'gap_px':None,'palm_px':None,'match_iou':0}
                candidates=[(iou(gt['xyxy'],landmark_box(hand)),j) for j,hand in enumerate(result.hand_landmarks) if landmark_box(hand)]
                overlap,j=max(candidates,default=(0,-1))
                if overlap>=.3:
                    hand=result.hand_landmarks[j]
                    _,ratio,_=hand_features(hand,w,h)
                    tip=lambda k:[hand[k].x*w,hand[k].y*h]
                    row.update(ratio=ratio,gap_px=float(np.linalg.norm(np.array(tip(4))-tip(8))),
                        palm_px=float(np.linalg.norm(np.array(tip(5))-tip(17))),match_iou=overlap,thumb=tip(4),index=tip(8))
                rows.append(row)
            if len(rows)%50==0:print(f'Audited {len(rows)} hand labels',flush=True)
    groups={}
    for label in data['classes']:
        group=[r for r in rows if r['class']==label]
        values=[r['ratio'] for r in group if r['ratio'] is not None]
        groups[label]={'labels':len(group),'matched':len(values),
            'percentiles':dict(zip(('min','q25','median','q75','max'),map(float,np.percentile(values,[0,25,50,75,100])))),
            'above_0_5':sum(v>.5 for v in values),'above_0_7056':sum(v>.7056 for v in values)}
    write_json(OUT/'audit.json',{'scope':'train/val only; geometry candidates need visual review; no labels changed',
        'dataset_manifest_sha256':fingerprint,'stats':groups,'rows':rows})
    candidates=[r for r in rows if r['class']=='pinch' and (r['ratio'] is None or r['ratio']>.7056)]
    with (OUT/'review_candidates.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['name','split','session','condition','ratio','gap_px','palm_px','match_iou'])
        writer.writeheader();writer.writerows({k:r.get(k) for k in writer.fieldnames} for r in candidates)
    for session in sorted({r['session'] for r in rows}):
        group=[r for r in rows if r['session']==session and r['class']=='pinch']
        if not group:continue
        # Six evenly spaced frames avoid selecting only the most suspicious samples.
        selected=[group[int(i)] for i in np.linspace(0,len(group)-1,min(6,len(group)))]
        canvas=np.full((2*276,3*240,3),245,np.uint8)
        for i,row in enumerate(selected):
            image=cv2.imread(str(ROOT/'data/gesture_v1/images'/row['split']/row['name']))
            h,w=image.shape[:2];x1,y1,x2,y2=row['box']
            left=max(0,int(x1*w)-15);top=max(0,int(y1*h)-15)
            right=min(w,int(x2*w)+15);bottom=min(h,int(y2*h)+15)
            crop=image[top:bottom,left:right].copy()
            if row['ratio'] is not None:
                cv2.line(crop,tuple(int(v-o) for v,o in zip(row['thumb'],(left,top))),
                         tuple(int(v-o) for v,o in zip(row['index'],(left,top))),(255,0,255),2)
            scale=min(228/crop.shape[1],224/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale)
            y=(i//3)*276;x=(i%3)*240
            canvas[y:y+crop.shape[0],x:x+crop.shape[1]]=crop
            cv2.putText(canvas,row['name'],(x+3,y+242),cv2.FONT_HERSHEY_SIMPLEX,.35,(20,20,20),1)
            text=f"gap/palm={row['ratio']:.2f}" if row['ratio'] is not None else 'landmarks unmatched'
            cv2.putText(canvas,text,(x+3,y+263),cv2.FONT_HERSHEY_SIMPLEX,.45,(20,20,20),1)
        cv2.imwrite(str(OUT/(session+'_pinch.jpg')),canvas)
    assert digest(manifest)==fingerprint
    print(json.dumps(groups,indent=2))
    print('Pinch review candidates:',len(candidates),'Audit:',OUT)


if __name__=='__main__':
    if '--render-only' in sys.argv:render_extra_sheets()
    else:main()
