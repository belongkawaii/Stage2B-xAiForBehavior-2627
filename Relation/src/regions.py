"""Optional manual regions. Geometric proximity only."""
from math import hypot
import video_5318 as v

NEAR_RATIO = .10
MIN_POINTS = 3

def ellipse_gap(a,b):
    """Scale the ellipse to a unit circle. Report excess radius in head diameters."""
    cx,cy=(a[0]+a[2])/2,(a[1]+a[3])/2
    dx=max(0,b[0]-cx,cx-b[2])
    dy=max(0,b[1]-cy,cy-b[3])
    return max(0,hypot(dx/(a[2]-a[0]),dy/(a[3]-a[1]))-.5)

def observe(video, head, support):
    """Propagate two manually selected F0 boxes through independent sets of sparse LK points."""
    import cv2 as cv
    import numpy as np
    video=Path(video)
    w,h,times=v.probe(video)
    for x,y,r,b in (head,support):
        if not 0<=x<r<=w or not 0<=y<b<=h:raise ValueError("Use original frame pixel coordinates")
    if head==support:raise ValueError("Select distinct regions")
    state={}
    rows=[]
    old=None
    for i,t,buf in v.decode(video,w,h,times):
        gray=cv.cvtColor(np.frombuffer(buf,np.uint8).reshape(h,w,3),cv.COLOR_RGB2GRAY)
        row=dict(frame_idx=i,time_ms=t)
        for name,box,other in (("head",head,support),("support",support,head)):
            if i==0:
                mask=np.zeros_like(gray)
                x,y,r,b=box
                mask[y:b,x:r]=255
                x,y,r,b=other
                # In a hand-on-cheek pose the hand may lie entirely inside the head box.
                # Give shared pixels to the marked support and never track them twice.
                if name=="head":mask[y:b,x:r]=0
                pts=cv.goodFeaturesToTrack(gray,60,.01,4,mask=mask)
                if pts is not None:state[name]=(pts,pts.copy())
            elif name in state:
                first,pts=state[name]
                q,s,err=cv.calcOpticalFlowPyrLK(old,gray,pts,None,winSize=(11,11),maxLevel=2)
                back,ok,_=cv.calcOpticalFlowPyrLK(gray,old,q,None,winSize=(11,11),maxLevel=2)
                keep=((s[:,0]==1)&(ok[:,0]==1)&(err[:,0]<=18)&
                      (np.linalg.norm((back-pts)[:,0],axis=1)<=1.5)&
                      (q[:,0,0]>=0)&(q[:,0,0]<w)&(q[:,0,1]>=0)&(q[:,0,1]<h))
                state[name]=(first[keep],q[keep])
            row[name]=None
            row[name+"_points"]=0
            if name in state:
                first,pts=state[name]
                row[name+"_points"]=len(pts)
                if len(pts)<MIN_POINTS:
                    del state[name]
                else:
                    dx,dy=map(float,np.median((pts-first)[:,0],axis=0))
                    row[name]=[round(n+d,3) for n,d in zip(box,(dx,dy,dx,dy))]
        rows.append(row)
        old=gray
    return dict(video_sha256=v.sha(video),image_size=[w,h],head=head,support=support,frames=rows)
