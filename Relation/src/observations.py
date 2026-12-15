"""Relation 7. Video evidence -> independent predicates -> events and Motion keys."""
from pathlib import Path
from collections import defaultdict,Counter
from math import dist
import json
import video_5318 as v
import vision7,pen7
from track_5318 import visible,center,track_detections,HANDS
from near_525 import distance,finger_data,decide

U = "Unknown"
S = "student_1"


def read(path):
    import csv
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))

def tri(x):
    return U if x is None else str(bool(x))

def near(hand,pose,box,w,h):
    p=pose["landmarks"].get(hand["hand"]+"_wrist")
    s=pose["body_scale_px"]
    if not s or not p or not visible(p,w,h):return U
    wrist=p["xy"]
    info=finger_data(hand,wrist,box,s)
    return decide(distance(wrist,box)/s,[val for k,val in info.items() if k.endswith("_d") and val is not None],"hand")

def head(pose,faces,w,h):
    p=pose["landmarks"].get("nose")
    if not p or not visible(p,w,h):return None
    picks=sorted((dist(f["nose"],p["xy"])/f["span"],i) for i,f in enumerate(faces))
    if not picks or picks[0][0]>.65 or (len(picks)>1 and picks[1][0]-picks[0][0]<.2):return None
    return faces[picks[0][1]]

def orientation(f):
    yaw=f["yaw"]
    return "left" if yaw<-.16 else "right" if yaw>.16 else "front"

def facing(f,target,device=False):
    if not f or max(f["blink"])>=.5:return U
    dx,dy=[(x-y)/f["span"] for x,y in zip(target,f["nose"])]
    if device and dy<.25:return U
    if abs(dx)<.70:side=abs(f["yaw"])<.25
    else:side=dx*f["yaw"]>0 and abs(f["yaw"])>.08
    return tri(side and (not device or f["pitch"]>=.48))

def window(history,t,ms):
    while history and history[0][0]<t-ms-100:history.pop(0)
    return [a for _,a in history] if history and t-history[0][0]>=ms and len(history)>2 else []

def devices(rows,w,h):
    # Keep stationary screens. A TV is not automatically a computer monitor.
    out=defaultdict(list)
    groups=track_detections(rows,w,h)
    for g in groups:
        if g["class"] not in ("laptop","cell phone") or not g["confirmed"]:continue
        obs=g["observations"]
        if sum(d["score"]>=.25 for d in obs.values())<3:continue
        for i,d in obs.items():
            if d["score"]>=.15:
                out[i].append((g["class"],g["track_id"],d["bbox_xyxy"],d["score"]))
    return out

def evidence(clip,pose,extra,hands,scene,tips):
    w,h=pose["image_size"]
    dev=devices(extra,w,h)
    direction=scene.get("teaching")
    if direction not in (None,"left","front","right"):raise ValueError("teaching must be left/front/right or None")
    screen=scene.get("screen")
    if screen and not (0<=screen[0]<screen[2]<=w and 0<=screen[1]<screen[3]<=h):raise ValueError("screen outside image")
    pen=scene.get("pen")
    history,stroke=[],[]
    peers=[]
    for r in extra:
        peers.append(dict(frame_idx=r["frame_idx"],time_ms=r["time_ms"],detections=[
            {"class":"peer","score":1,"bbox_xyxy":[x-d,y-d,x+d,y+d],"face":j}
            for j,f in enumerate(r["faces"]) for x,y in [f["nose"]] for d in [f["span"]*.65]]))
    peer_ids={(i,d["face"]):g["track_id"] for g in track_detections(peers,w,h) if g["confirmed"]
              for i,d in g["observations"].items()}
    for i,(p,r) in enumerate(zip(pose["frames"],extra,strict=True)):
        t=p["time_ms"]
        if r["time_ms"]!=t or p["frame_idx"]!=i or r["frame_idx"]!=i:raise ValueError("Unaligned streams")
        def row(cls,oid,hand="",ctx="",**signals):
            return dict(video=clip,subject_id=S,frame_idx=i,time_ms=t,object_class=cls,object_track_id=oid,
                        hand=hand,context_id=ctx,**signals)
        f=head(p,r["faces"],w,h)
        if not f or (history and (t-history[-1][0]>100 or dist(f["nose"],history[-1][1]["nose"])>.5*f["span"])):
            history.clear()
        if f:history.append((t,f))
        recent=window(history,t,300)
        closed=resting=still=opened=speaking=U
        if f:
            closed=tri(min(f["blink"])>=.65)
            opened=tri(max(f["blink"])<=.35)
            resting=tri(abs(f["roll"])>=25 or f["pitch"]>=.68)
        if recent:
            still=tri(max(dist(f["nose"],a["nose"]) for a in recent)<=.12*f["span"])
            jaws=[a["jaw"] for a in recent]
            speaking=tri(max(jaws)-min(jaws)>=.1)
        yield row("self",S,eyes_closed=closed,resting_posture=resting,low_head_motion=still)
        if direction:
            yield row("teaching_zone","zone_"+direction,zone_visible="True",eyes_open=opened,
                      facing_teaching_zone=tri(orientation(f)==direction and f["pitch"]<.55) if f else U)
        if f:
            for j,other in enumerate(r["faces"]):
                if other is f or (i,j) not in peer_ids:continue
                if not .5<=other["span"]/f["span"]<=2:continue
                yield row("peer","peer_"+peer_ids[i,j],peer_visible="True",speech_activity=speaking,
                          addressing_peer=tri(abs(f["yaw"])>.16 and f["yaw"]*(other["nose"][0]-f["nose"][0])>0))
        if screen:dev[i].append(("monitor","screen_roi",screen,1))
        for cls,oid,box,score in dev[i]:
            if cls=="cell phone":
                for side in HANDS:
                    yield row(cls,oid,side,target_supported="True",near_hand=near(hands[i,side],p,box,w,h),
                              looking_at_phone=facing(f,center(box),True),touch_or_swipe=U,bbox=box,score=score)
            else:
                yield row(cls,oid,screen_visible="True",looking_at_screen=facing(f,center(box),True),bbox=box,score=score)
        if pen and i in tips:
            point=tips[i]
            x,y=point
            a,b,c,d=pen["page"]
            side=pen["hand"]
            stroke.append((t,point))
            seq=window(stroke,t,300)
            delta=sum(dist(l,m) for l,m in zip(seq,seq[1:]))
            s=p["body_scale_px"]
            active=tri(.035<=delta/s<=.65) if seq and s else U
            yield row("pen","pen_1",side,"page_1",target_supported="True",tip_on_page=tri(a<=x<=c and b<=y<=d),
                      near_hand=near(hands[i,side],p,[x,y,x,y],w,h),stroke_activity=active,bbox=[x,y,x,y])

def prepare(video,clip,base,extra,scene=None):
    scene=scene or {}
    src=base/"vision"/clip
    raw=load(base/"inputs"/(clip+".json"))
    pose=load(src/"observations.json")
    if not (v.sha(video)==raw["video_sha256"]==pose["video_sha256"]==extra["video_sha256"]
            and raw["image_size"]==extra["image_size"]==pose["image_size"]
            and raw["times"]==[r["time_ms"] for r in extra["frames"]]):
        raise ValueError("Different videos or timelines")
    hands={(int(a["frame_idx"]),a["hand"]):a for a in read(src/"hands.csv")}
    if any(int(hands[i,h]["time_ms"])!=t for i,t in enumerate(raw["times"]) for h in HANDS):
        raise ValueError("Wrong hand timestamp")
    tips=pen7.track_tip(video,scene["pen"]) if scene.get("pen") else {}
    rows=list(evidence(clip,pose,extra["frames"],hands,scene,tips))
    return dict(drink=raw,rows=rows,scene=scene,tips=tips)

def extract(video,out,models,scene=None,clip="V01",cup=False):
    video,out,models=map(lambda p:Path(p).resolve(),(video,out,models))
    v.process(video,clip,out,models,classes=("bottle","cup") if cup else ("bottle",))
    extra=vision7.measure(video,models,out/clip/"measurements.json")
    data=prepare(video,clip,out,extra,scene)
    v.dump(out/clip/"features.json",data)
    return data

def motion_index(folder):
    result={}
    seen=set()
    for split in ("train","val","test"):
        for i,r in enumerate(read(Path(folder)/(split+"_motion_index.csv"))):
            key=r["relative_path"]
            if key in result or r["sample_id"] in seen:raise ValueError("Duplicate Motion key")
            seen.add(r["sample_id"])
            result[key]=dict(relative_path=key,sample_id=r["sample_id"],split=split,motion_row=i,
                             has_valid_pose_label=r.get("has_valid_pose_label"))
    return result
