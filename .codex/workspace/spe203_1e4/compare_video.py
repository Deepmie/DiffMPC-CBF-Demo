"""Quantitatively compare decoded number panels against the supplied MP4."""
import cv2
import numpy as np
import csv
from pathlib import Path
from check import read,psi

def measure():
    video=Path('log/ct-br-spe/eval/demo.mp4')
    src=cv2.VideoCapture(str(Path('../../..')/video))
    ours=cv2.VideoCapture(str(video))
    assert int(src.get(cv2.CAP_PROP_FRAME_COUNT))==200
    rows=[]
    trace=read('render')
    for i in range(200):
        ok,x=src.read()
        ok2,y=ours.read()
        assert ok and ok2
        # Compare dark text on light backgrounds independently of compression artifacts.
        x,y=[cv2.cvtColor(frame[:,800:],cv2.COLOR_BGR2GRAY) for frame in [x,y]]
        a,b=x<130,y<130
        iou=(a&b).sum()/(a|b).sum()
        p,q=psi(trace[i])
        rows.append(dict(k=i,text_iou=iou,panel_mae=cv2.absdiff(x,y).mean(),
                         psi1_veh0=p[0,0],psi2_veh0=q[0,0],status=trace[i]['status']))
    with open('video.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('frames',len(rows),'min & mean text IoU',min(r['text_iou'] for r in rows), np.mean([r['text_iou'] for r in rows]))
    print('max MAE',max(r['panel_mae'] for r in rows))
if __name__=='__main__':measure()
