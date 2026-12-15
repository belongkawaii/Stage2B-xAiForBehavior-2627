"""Offline hand-to-track association for one person. 5.2.5 Near is the only candidate gate."""
import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import dist
from pathlib import Path
from statistics import median
import quality_523 as q
from holding_candidate import write_csv

@dataclass(frozen=True)
class Policy:
    history_ms:int=200
    max_offset:float=.15
    min_support:int=3
    scale_score:float=.05
    min_detector:float=.05
    threshold:float=.60
    margin:float=.10

DEFAULT=Policy()
FIELDS=("video","frame_idx","time_ms","hand")
def xy(r):
    return tuple(float(r[k]) for k in q.COORDS)

def group_key(r):
    return int(r["frame_idx"]),r["hand"]

def load_frames(folder):
    frames=json.loads((folder/"observations.json").read_text(encoding="utf-8"))["frames"]
    scores={}
    times={}
    for f in frames:
        i=f["frame_idx"]
        if i in times or (times and f["time_ms"]<=times[i-1]):
            raise ValueError("Need consecutive frames and increasing time")
        times[i]=f["time_ms"]
        for d in f["detections"]:
            key=(i,d["class"],tuple(d["bbox_xyxy"]))
            s=float(d["score"])
            if not 0<=s<=1:
                raise ValueError("Bad detector score")
            scores[key]=max(s,scores.get(key,0))
    return times,scores

def features(r,pose,score,times,history,cfg=DEFAULT):
    i,hand=group_key(r)
    scale=float(r["scale"])
    wrist=float(r["wrist_x"]),float(r["wrist_y"])
    center=q.center(xy(r))
    fingers=[tuple(float(pose[k+"_"+a]) for a in "xy")
             for k in ("index","thumb","pinky") if r[k+"_status"]=="ok"]
    anchor=tuple(map(median,zip(*fingers))) if len(fingers)>=2 else wrist
    center_d=dist(anchor,center)/scale
    offset=(center[0]-wrist[0],center[1]-wrist[1])
    # Compare each earlier offset with the current one, never with a selected ID.
    n=support=0
    j=i-1
    while j in times and times[i]-times[j]<=cfg.history_ms:
        n+=1
        earlier=history.get((j,hand,r["object_track_id"]))
        if earlier is not None and dist(earlier,offset)<=cfg.max_offset*scale:
            support+=1
        j-=1
    history[i,hand,r["object_track_id"]]=offset
    temporal=support/max(n,cfg.min_support)
    spatial=1/(1+center_d/.35)
    detector=score/(score+cfg.scale_score)
    value=(temporal+spatial+detector)/3
    return {**{k:r[k] for k in (*FIELDS,"object_track_id","object_class",*q.COORDS,"wrist_x","wrist_y",
            "scale","wrist_d","votes","stable_hand")}, "det_score":score,"anchor_x":anchor[0],
            "anchor_y":anchor[1],"anchor_source":"fingers" if len(fingers)>=2 else "wrist",
            "center_d":center_d,"prior_frames":n,"support":support,"temporal":temporal,
            "spatial":spatial,"detector":detector,"score":value}

def decide(candidates,cfg=DEFAULT):
    """Abstain at ties or weak evidence. Baseline forced choices use track ID only to break ties."""
    order=sorted(candidates,key=lambda a:(-a["score"],a["object_track_id"]))
    if not order:
        return "no_near",None,None
    a=order[0]
    if len(order)==1:
        return "single",a,None
    gap=a["score"]-order[1]["score"]
    if a["det_score"]<cfg.min_detector:
        return "weak_detector",None,gap
    if a["support"]<cfg.min_support:
        return "short_history",None,gap
    if a["score"]<cfg.threshold:
        return "low_score",None,gap
    if gap+1e-12<cfg.margin or gap<=1e-12:
        return "ambiguous",None,gap
    return "selected",a,gap

def resolve(group,meta,cfg=DEFAULT):
    reason,winner,gap=decide(group,cfg)
    ordered=sorted(group,key=lambda c:(-c["score"],c["object_track_id"]))
    selected=winner["object_track_id"] if winner else ""
    def first(field,sign):
        return min(group,key=lambda c:(sign*float(c[field]),c["object_track_id"]))["object_track_id"] if group else ""
    for rank,c in enumerate(ordered,1):
        c.update(rank=rank,near_count=len(group),selected=int(c["object_track_id"]==selected),decision=reason)
    return dict(**meta,near_count=len(group),
        max_iou=max((q.iou(xy(a),xy(b)) for a,b in combinations(group,2)),default=None),
        nearest=first("wrist_d",1),highest_detector=first("det_score",-1),closest_center=first("center_d",1),
        top=first("score",-1),top_score=ordered[0]["score"] if group else None,
        runner_up=ordered[1]["object_track_id"] if len(group)>1 else "",margin=gap,
        decision=reason,selected=selected,holding_before=sum(c["stable_hand"]=="True" for c in group),
        holding_selected=winner["stable_hand"] if winner else "Unknown")

def spans(rows):
    for side in ("left","right"):
        current=None
        for r in rows:
            if r["hand"]!=side:
                continue
            if current and (r["selected"]!=current["track"] or r["frame_idx"]!=current["end_frame"]+1):
                yield current
                current=None
            if not r["selected"]:
                continue
            if current is None:
                current=dict(video=r["video"],hand=side,track=r["selected"],start_frame=r["frame_idx"],
                             start_ms=r["time_ms"],disputed_frames=0)
            current.update(end_frame=r["frame_idx"],end_ms=r["time_ms"])
            current["disputed_frames"]+=int(r["near_count"]>1)
        if current:
            yield current

def run(folder,pose_folder,out,cfg=DEFAULT):
    if out.resolve() in (folder.resolve(),pose_folder.resolve(),(pose_folder/"observed").resolve()):
        raise ValueError("Use a separate output directory")
    times,scores=load_frames(folder)
    poses=q.read(pose_folder/"hands.csv")
    hands={group_key(p):p for p in poses}
    if len(hands)!=len(poses) or set(hands)!={(i,h) for i in times for h in ("left","right")}:
        raise ValueError("Missing or duplicate hand frame")
    raw=q.read(pose_folder/"observed/frames.csv")
    name=raw[0]["video"]
    groups=defaultdict(list)
    history={}
    seen=set()
    for r in sorted(raw,key=group_key):
        i,hand=group_key(r)
        k=(i,hand,r["object_track_id"])
        if k in seen or r["video"]!=name or times[i]!=float(r["time_ms"]) or times[i]!=float(hands[i,hand]["time_ms"]):
            raise ValueError("Duplicate track or frame mismatch")
        seen.add(k)
        if r["near_hand"]!="True":
            continue
        if r["pair_source"]!="observed":
            raise ValueError("Expected observed data only")
        s=scores[i,r["object_class"],xy(r)]
        groups[i,hand].append(features(r,hands[i,hand],s,times,history,cfg))
    result=[]
    candidates=[]
    for (i,h) in sorted(hands):
        group=groups[i,h]
        result.append(resolve(group,dict(video=name,frame_idx=i,time_ms=times[i],hand=h),cfg))
        candidates.extend(sorted(group,key=lambda c:c["rank"]))
    out.mkdir(parents=True,exist_ok=True)
    q.save(out/"assignments.csv",result)
    if candidates:
        q.save(out/"candidates.csv",candidates)
    else:
        write_csv(out/"candidates.csv",(*FIELDS,"object_track_id","score","selected"),[])
    write_csv(out/"segments.csv",("video","hand","track","start_frame","start_ms","disputed_frames",
                                 "end_frame","end_ms"),spans(result))
    return result,candidates
