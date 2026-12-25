"""Compare video panels with recomputed HOCBF values at sampled times."""
from analysis import *
import cv2
from mle.trace import render_data_panel
def main():
    records=[]
    for seed,seq in sorted(read('base').items()):
        cap=cv2.VideoCapture(f'../../../log/ct-br-spe/eval/eval{seed}.mp4')
        n=int(cap.get(7))
        points={0,56,57,60,65,70,75,80,n-10,n-5,n-2,n-1,*range(100,n,25)}
        for k in sorted(points):
            if k>=min(n,len(seq)):continue
            row=seq[k]
            cap.set(1,k)
            ok,frame=cap.read()
            assert ok
            expected=render_data_panel(k,np.array(row['psi_curr']),np.array(row['g'])[0],800,800)
            a=cv2.cvtColor(frame[:,800:],cv2.COLOR_BGR2GRAY)<155
            b=cv2.cvtColor(expected,cv2.COLOR_RGB2GRAY)<155
            records.append(dict(seed=seed,frames=n,steps=len(seq),k=k,IoU=float((a&b).sum()/(a|b).sum())))
        cap.release()
        print(seed,n,len(seq),round(min(x['IoU'] for x in records if x['seed']==seed),4))
    write('video_check',records)
if __name__=='__main__':main()
