import cv2,numpy as np
from pathlib import Path
vs=sorted(Path('../../../log/ct-br-spe/eval').glob('eval*.mp4'))
panels=[]
for v in vs:
 c=cv2.VideoCapture(str(v)); n=int(c.get(7));c.set(1,n-1);ok,frame=c.read();assert ok
 cv2.putText(frame,v.stem,(15,55),cv2.FONT_HERSHEY_SIMPLEX,1.6,(0,0,220),4)
 panels.append(cv2.resize(frame,(680,340),interpolation=cv2.INTER_AREA))
 c.release()
cv2.imwrite('end.jpg',np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
