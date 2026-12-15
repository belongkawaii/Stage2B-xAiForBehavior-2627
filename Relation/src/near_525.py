"""Hand proximity experiment. Read existing 5.2.3 or 5.2.4 outputs, keep motion fixed."""
import argparse
from collections import defaultdict
from math import dist, hypot, isfinite
from pathlib import Path
import quality_523 as q
import holding_candidate as base
from holding_trajectory import conjunction


FINGERS = ("index","thumb","pinky")
RADIUS = base.NEAR_DISTANCE
MAX_REACH = .35
MIN_SCORE = .75
MAX_LENGTH = .50
VARIANTS = ("wrist","wide20","wide35","one_vote","tight","hand","unanimous")

def key(r):
    return (r["object_track_id"],r["hand"],int(r["frame_idx"]))


def distance(point,box):
    x,y = point
    l,t,r,b = box
    return hypot(max(l-x,0,x-r),max(t-y,0,y-b))

def finger_data(pose, wrist, box, scale):
    info={}
    for name in FINGERS:
        x,y,vis,pres = (float(pose[name+"_"+k] or "nan") for k in ("x","y","visibility","presence"))
        score=min(vis,pres)
        reason="ok"
        if not all(map(isfinite,(x,y,vis,pres))) or not (0<=x<float(pose["width"]) and 0<=y<float(pose["height"])):
            reason="missing_or_out"
        elif score<MIN_SCORE:
            reason="weak"
        elif dist(wrist,(x,y))>MAX_LENGTH*scale:
            reason="long"
        info[name+"_status"]=reason
        info[name+"_d"]=distance((x,y),box)/scale if reason=="ok" else None
    return info

def decide(d,distances,variant):
    if d is None:
        return "Unknown"
    if variant=="wrist":
        return str(d<=RADIUS)
    if variant in ("wide20","wide35"):
        return str(d<=(.20 if variant=="wide20" else MAX_REACH))
    required={"hand":2,"tight":2,"one_vote":1,"unanimous":3}[variant]
    radius=.10 if variant=="tight" else RADIUS
    return str(d<=RADIUS or (d<=MAX_REACH and sum(v<=radius for v in distances)>=required))

def measure(row,old,pose):
    if float(row["time_ms"])!=float(old["time_ms"]) or float(pose["time_ms"])!=float(old["time_ms"]):
        raise ValueError("Mismatched timestamps")
    if old["object_class"]!=row["object_class"] or float(pose["wrist_replay_error_px"] or 0)>.01:
        raise ValueError("Pose or class mismatch")
    obs=base.read_evidence(row)
    d=obs.d_norm if obs else None
    source=row.get("pair_source","observed" if obs else "missing")
    details=dict(video=old["video"],frame_idx=int(row["frame_idx"]),time_ms=row["time_ms"],
                 object_track_id=row["object_track_id"],object_class=row["object_class"],hand=row["hand"],
                 pair_source=source,hand_source=row.get("hand_source","observed" if row["hand_valid"]=="1" else "missing"),
                 box_source=row.get("box_source","observed" if row["object_valid"]=="1" else "missing"),
                 wrist_x=row["hand_x"],wrist_y=row["hand_y"],scale=row["body_scale_px"],
                 **{k:row[k] for k in q.COORDS},wrist_d=d)
    info={k+suffix:v for k in FINGERS for suffix,v in (("_status","not_used"),("_d",None))}
    if obs:
        box=tuple(float(row[k]) for k in q.COORDS)
        if abs(distance(obs.hand,box)-float(row["distance_px"]))>.002:
            raise ValueError("Mismatch with wrist distance")
        if details["hand_source"]=="observed":
            if dist(obs.hand,tuple(float(pose["wrist_"+c]) for c in "xy"))>.01:
                raise ValueError("Wrist not aligned")
            info=finger_data(pose,obs.hand,box,obs.body_scale)
    ds=[info[k+"_d"] for k in FINGERS if info[k+"_d"] is not None]
    labels={v:decide(d,ds,v) for v in VARIANTS}
    if labels["wrist"]!=old["near"]:
        raise ValueError("Wrist baseline mismatch")
    reason=("no_geometry" if d is None else "wrist" if d<=RADIUS else "outside_gate" if d>MAX_REACH
            else "finger_support" if labels["hand"]=="True" else "insufficient_points" if len(ds)<2 else "few_votes")
    details.update(info,valid_fingers=len(ds),votes=sum(x<=RADIUS for x in ds),reason=reason,
                   samples=int(old["samples"]),stable_motion=old["stable_motion"],motion_reason=old["motion_reason"])
    for v in VARIANTS:
        details["near_"+v]=labels[v]
    return details

def classify(rows,old):
    # Preserve the original 500 ms window and motion result. Change only Near and its fraction.
    for i,r in enumerate(rows):
        n=r["samples"]
        window=rows[i+1-n:i+1] if n else []
        if n and (len(window)!=n or window[0]["frame_idx"]!=r["frame_idx"]-n+1
                  or any(t["wrist_d"] is None for t in window)):
            raise ValueError("Incomplete baseline window")
        for v in VARIANTS:
            name="near_"+v
            frac=sum(t[name]=="True" for t in window)/n if n else None
            persistent=str(frac>=base.MIN_NEAR_FRACTION) if n else "Unknown"
            r["stable_"+v]=conjunction(r[name],persistent,r["stable_motion"])
            if v in ("wrist","hand"):
                r["fraction_"+v]=frac
                r["persistent_"+v]=persistent
        reference=old[key(r)]
        if (r["stable_wrist"],r["persistent_wrist"])!=(reference["stable"],reference["persistent"]):
            raise ValueError("Baseline mismatch for Holding")
        r["change_near"]=int(r["near_wrist"]!=r["near_hand"])
        r["change_stable"]=int(r["stable_wrist"]!=r["stable_hand"])

def segments(rows):
    for v in ("wrist","hand"):
        for predicate in ("near","stable"):
            run=None
            for r in rows:
                active=r[predicate+"_"+v]=="True"
                if run and (not active or run["end_frame"]+1!=r["frame_idx"]):
                    yield run
                    run=None
                if not active:
                    continue
                if run is None:
                    run=dict(video=r["video"],object_track_id=r["object_track_id"],object_class=r["object_class"],
                             hand=r["hand"],variant=v,predicate=predicate,start_frame=r["frame_idx"],start_ms=r["time_ms"])
                run.update(end_frame=r["frame_idx"],end_ms=r["time_ms"])
            if run:
                yield run

def run(folder,hands,out,recovered=False):
    if folder.resolve()==out.resolve():
        raise ValueError("Keep input separate")
    pairs=q.read(folder/("recovered_input.csv" if recovered else "filtered_input.csv"))
    refs=q.read(folder/("frames.csv" if recovered else "frames_after.csv"))
    old={key(r):r for r in refs}
    poses=q.read(hands)
    landmarks={(r["hand"],int(r["frame_idx"])):r for r in poses}
    if len(landmarks)!=len(poses) or len(old)!=len(refs) or len(pairs)!=len(old) or {key(r) for r in pairs}!=old.keys():
        raise ValueError("Duplicate or missing keys")
    groups=defaultdict(list)
    for row in pairs:
        k=key(row)
        groups[k[:2]].append(measure(row,old[k],landmarks[k[1:]]))
    rows,spans=[],[]
    for seq in groups.values():
        seq.sort(key=lambda r:r["frame_idx"])
        classify(seq,old)
        rows.extend(seq)
        spans.extend(segments(seq))
    out.mkdir(exist_ok=True,parents=True)
    q.save(out/"frames.csv",rows)
    base.write_csv(out/"segments.csv",("video","object_track_id","object_class","hand","variant","predicate",
                                        "start_frame","start_ms","end_frame","end_ms"),spans)
    return rows
