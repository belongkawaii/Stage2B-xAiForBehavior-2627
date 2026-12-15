"""Offline reliability checks on one subject per clip. Input = notebook output directory."""
import argparse
import csv
import json
from math import dist, hypot, isfinite
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass
import holding_candidate as base
from holding_trajectory import evaluate, segments, SEG_FIELDS

@dataclass(frozen=True)
class Rules:
    confidence: float = .5
    weak: float = .75
    short: float = .25
    jump: float = .30
    return_distance: float = .25
    max_dt: float = 60
    area_fraction: float = .25
    short_side: float = 1.5
    outer_iou: float = .5
    middle_iou: float = .20
    area_change: float = 3
    center_change: float = .5

DEFAULT = Rules()
COORDS = ("xmin","ymin","xmax","ymax")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def score(point):
    return min(point["visibility"],point["presence"]) if point else None


def visible(p, size, cfg):
    return bool(p and isfinite(score(p)) and score(p)>=cfg.confidence and
                all(0<=v<=max_v for v,max_v in zip(p["xy"],size,strict=True)))


def bracket(mapping, idx, times, cfg):
    if idx-1 not in mapping or idx+1 not in mapping:
        return None
    t0,t,t1=times[idx-1],times[idx],times[idx+1]
    if not (0<t-t0<=cfg.max_dt and 0<t1-t<=cfg.max_dt):
        return None
    return mapping[idx-1],mapping[idx+1],(t-t0)/(t1-t0)


def wrist_checks(frames,size,times,cfg=DEFAULT):
    result={}
    for hand in ("left","right"):
        points={i:f["landmarks"].get(hand+"_wrist") for i,f in frames.items()}
        valid={i:p["xy"] for i,p in points.items() if visible(p,size,cfg)}
        for i,p in points.items():
            elbow=frames[i]["landmarks"].get(hand+"_elbow")
            scale=frames[i].get("body_scale_px")
            forearm=residual=back=None
            reasons=[]
            if i in valid and scale and scale>0 and isfinite(scale):
                if visible(elbow,size,cfg):
                    forearm=dist(valid[i],elbow["xy"])/scale
                    if forearm<cfg.short and score(p)<cfg.weak:
                        reasons.append("short_and_weak")
                around=bracket(valid,i,times,cfg)
                if around:
                    before,after,a=around
                    predicted=[x+a*(y-x) for x,y in zip(before,after)]
                    residual=dist(valid[i],predicted)/scale
                    back=dist(before,after)/scale
                    if residual>cfg.jump and back<=cfg.return_distance:
                        reasons.append("wrist_spike")
            result[i,hand]=dict(frame_idx=i,time_ms=times[i],hand=hand,
                wrist_x=p["xy"][0] if p else None,wrist_y=p["xy"][1] if p else None,
                score=score(p),elbow_score=score(elbow),scale_px=scale,
                forearm_norm=forearm,residual_norm=residual,outer_step_norm=back,
                status=("missing" if i not in valid else "flag" if reasons else "keep"),
                reason="+".join(reasons) if i in valid else "invalid_pose")
    return result


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def center(b):
    return ((b[0]+b[2])/2,(b[1]+b[3])/2)


def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return w*h/(area(a)+area(b)-w*h)


def box_check(box,cls,size,scale,neighbors,cfg=DEFAULT):
    stats=dict(area_fraction=None,short_side_norm=None,outer_iou=None,
               prev_iou=None,next_iou=None,area_ratio=None,center_residual=None)
    if box is None:
        return dict(**stats,status="missing",reason="lost")
    l,t,r,b=box
    if not (0<=l<r<=size[0] and 0<=t<b<=size[1]):
        return dict(**stats,status="flag",reason="bad_geometry")
    reasons=[]
    stats["area_fraction"]=area(box)/(size[0]*size[1])
    if scale and scale>0:
        stats["short_side_norm"]=min(r-l,b-t)/scale
        if (cls in ("bottle","cell phone") and stats["area_fraction"]>cfg.area_fraction
                and stats["short_side_norm"]>cfg.short_side):
            reasons.append("oversized")
    if neighbors:
        a,c,weight=neighbors
        pred=[u+weight*(v-u) for u,v in zip(a,c)]
        ratio=max(area(pred),area(box))/min(area(pred),area(box))
        delta=dist(center(box),center(pred))/hypot(pred[2]-pred[0],pred[3]-pred[1])
        ac,ab,bc=iou(a,c),iou(a,box),iou(box,c)
        stats.update(outer_iou=ac,prev_iou=ab,next_iou=bc,area_ratio=ratio,center_residual=delta)
        if (ac>=cfg.outer_iou and max(ab,bc)<cfg.middle_iou
                and (ratio>=cfg.area_change or delta>cfg.center_change)):
            reasons.append("box_spike")
    return dict(**stats,status="flag" if reasons else "keep",reason="+".join(reasons))


def examine(folder, target=None, cfg=DEFAULT):
    data=json.loads((folder/"observations.json").read_text(encoding="utf-8"))
    size=data["image_size"]
    frames={r["frame_idx"]:r for r in data["frames"]}
    times={i:f["time_ms"] for i,f in frames.items()}
    if len(frames)!=len(data["frames"]):
        raise ValueError("Duplicate pose frame")
    wrists=wrist_checks(frames,size,times,cfg)
    raw=[r for r in read(folder/"relation_input.csv") if not target or r["object_class"]==target]
    if not raw:
        raise ValueError("No rows for chosen class")
    tracks=defaultdict(dict)
    classes={}
    for r in raw:
        i,tid=int(r["frame_idx"]),r["object_track_id"]
        if times.get(i)!=float(r["time_ms"]):
            raise ValueError(f"Time mismatch at {i}")
        if classes.setdefault(tid,r["object_class"])!=r["object_class"]:
            raise ValueError(f"Class changes within {tid}")
        if r["hand_valid"]=="1":
            point=wrists[i,r["hand"]]
            if point["wrist_x"] is None or dist((point["wrist_x"],point["wrist_y"]),
                    (float(r["hand_x"]),float(r["hand_y"])))>.01:
                raise ValueError(f"Pose CSV disagrees with observations at {i}")
        box=tuple(float(r[k]) for k in COORDS) if r["object_valid"]=="1" else None
        if tracks[tid].setdefault(i,box)!=box:
            raise ValueError(f"Conflicting boxes for {tid} at {i}")
    boxes={}
    for tid,obs in tracks.items():
        valid={i:b for i,b in obs.items() if b and 0<=b[0]<b[2]<=size[0] and 0<=b[1]<b[3]<=size[1]}
        for i,b in obs.items():
            checks=box_check(b,classes[tid],size,frames[i]["body_scale_px"],
                             bracket(valid,i,times,cfg),cfg)
            boxes[i,tid]=dict(frame_idx=i,time_ms=times[i],object_track_id=tid,
                object_class=classes[tid],**dict(zip(COORDS,b or [None]*4)),**checks)
    return raw,wrists,boxes


def mask(rows,wrists,boxes):
    for old in rows:
        r=old.copy()
        i=int(r["frame_idx"])
        w,b=wrists[i,r["hand"]],boxes[i,r["object_track_id"]]
        if w["status"]!="keep":
            r["hand_valid"]="0"
            r["hand_x"]=r["hand_y"]=""
        if b["status"]!="keep":
            r["object_valid"]="0"
            for col in COORDS:
                r[col]=""
        if "0" in (r["hand_valid"],r["object_valid"]):
            r["distance_px"]=""
        r.update(hand_check=w["status"],hand_reason=w["reason"],box_check=b["status"],box_reason=b["reason"])
        yield r


def label(rows,video):
    grouped=defaultdict(list)
    for row in rows:
        key=(row["object_track_id"],row["hand"])
        grouped[key].append(base.Frame(int(row["frame_idx"]),float(row["time_ms"]),
                                       row["object_class"],base.read_evidence(row)))
    return [r for key,frames in grouped.items() for r in evaluate(video,"automatic",key,frames)]


def save(path,rows):
    base.write_csv(path,list(rows[0]),rows)


def run(folder,out,video,target=None,cfg=DEFAULT):
    if folder.resolve()==out.resolve():
        raise ValueError("Use a separate output folder")
    raw,wrists,boxes=examine(folder,target,cfg)
    filtered=list(mask(raw,wrists,boxes))
    before,after=label(raw,video),label(filtered,video)
    out.mkdir(parents=True,exist_ok=True)
    save(out/"wrists.csv",list(wrists.values()))
    save(out/"boxes.csv",list(boxes.values()))
    save(out/"filtered_input.csv",filtered)
    save(out/"frames_after.csv",after)
    base.write_csv(out/"segments_after.csv",SEG_FIELDS,segments(after))
    return raw,wrists,boxes,before,after
