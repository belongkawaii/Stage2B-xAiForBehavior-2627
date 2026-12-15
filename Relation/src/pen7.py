"""Optional page and pen initialization on a chosen frame, in original pixels."""
from math import dist
import video_5318 as v

def track_tip(video,seed):
    import cv2 as cv
    import numpy as np
    w,h,ts=v.probe(video)
    x1,y1,x2,y2=seed["page"]
    a=seed["frame"]
    x,y=seed["tip"]
    if not (0<=x1<x2<=w and 0<=y1<y2<=h and 0<=a<len(ts)
            and 0<=x<w and 0<=y<h and seed["hand"] in ("left","right")):
        raise ValueError("Check page, frame, hand and tip in raw pixels")
    result={}
    p=np.array([[[x,y]]],np.float32)
    prev=None
    for i,t,buf in v.decode(video,w,h,ts):
        if i<a:continue
        gray=cv.cvtColor(np.frombuffer(buf,np.uint8).reshape(h,w,3),cv.COLOR_RGB2GRAY)
        if prev is not None:
            if ts[i]-ts[i-1]>100:break
            q,s,e=cv.calcOpticalFlowPyrLK(prev,gray,p,None,winSize=(11,11),maxLevel=2)
            if not s.item() or not e.item()<=18:break
            back,s,_=cv.calcOpticalFlowPyrLK(gray,prev,q,None,winSize=(11,11),maxLevel=2)
            if not s.item() or not dist(back[0,0],p[0,0])<=1.5:break
            if dist(q[0,0],p[0,0])>.08*max(w,h):break
            p=q
        x,y=map(float,p[0,0])
        if not (0<=x<w and 0<=y<h):break
        result[i]=[round(x,3),round(y,3)]
        prev=gray
    return result
