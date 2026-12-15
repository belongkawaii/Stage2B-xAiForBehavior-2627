"""Compare three holding candidate rules on a single-subject, single-clip tracking CSV."""
import argparse
from dataclasses import dataclass
from itertools import combinations
from math import acos, ceil, degrees, dist, hypot
from pathlib import Path
from statistics import median

import holding_candidate as base


@dataclass(frozen=True)
class Settings:
    min_travel: float = 0.06
    max_angle: float = 30.0
    min_ratio: float = 0.50
    max_spread: float = 0.50


DEFAULT = Settings()
UNKNOWN = "Unknown"
METRICS = ("scale_px", "wrist_dx", "wrist_dy", "box_dx", "box_dy",
           "wrist_travel", "box_travel", "angle_deg", "length_ratio",
           "offset_p80_px", "spread")
ARMS = ("baseline", "trend", "stable")


def trend(times, points):
    """Axis-wise Theil-Sen slopes times elapsed ms. Output in pixels."""
    duration = times[-1] - times[0]
    return tuple(duration * median((axis[j] - axis[i]) / (times[j] - times[i])
                                   for i, j in combinations(range(len(times)), 2))
                 for axis in zip(*points))


def metrics(times, window):
    wrist = [e.hand for e in window]
    box = [e.object_center for e in window]
    u, v = trend(times, wrist), trend(times, box)
    m, n = hypot(*u), hypot(*v)
    scale = median(e.body_scale for e in window)
    big = max(m, n)
    angle = None
    if m and n:
        cosine = sum(x*y for x,y in zip(u,v)) / (m*n)
        angle = degrees(acos(min(1., max(-1., cosine))))
    offsets = [(x-a, y-b) for (a,b),(x,y) in zip(wrist, box)]
    center = tuple(median(axis) for axis in zip(*offsets))
    p80 = sorted(dist(p,center) for p in offsets)[ceil(0.80*len(offsets))-1]
    return dict(zip(METRICS, (scale, *u, *v, m/scale, n/scale, angle,
                              min(m,n)/big if big else None, p80,
                              p80/big if big else None), strict=True))


def motion(r, cfg=DEFAULT):
    """Return two motion predicates and the reason for the stricter decision."""
    if r["window_issue"]:
        return UNKNOWN, UNKNOWN, r["window_issue"]
    a, b = r["wrist_travel"], r["box_travel"]
    if max(a,b) < cfg.min_travel:
        return UNKNOWN, UNKNOWN, "low_net_motion"
    if min(a,b) < cfg.min_travel:
        return "False", "False", "only_one_moves"
    if r["angle_deg"] > cfg.max_angle + 1e-9:
        return "False", "False", "direction"
    if r["length_ratio"] < cfg.min_ratio:
        return "False", "False", "length_ratio"
    if r["spread"] > cfg.max_spread:
        return "True", "False", "offset_unstable"
    return "True", "True", "consistent"


def conjunction(*values):
    return "False" if "False" in values else UNKNOWN if UNKNOWN in values else "True"


def evaluate(video, source, key, frames):
    frames = sorted(frames, key=lambda f: f.index)
    if len({f.object_class for f in frames}) > 1:
        raise ValueError(f"Object class changed within track {key}")
    for old, (f,times,window) in zip(base.label_pair(*key,frames),
                                     base.evidence_windows(*key,frames), strict=True):
        issue = ""
        if not window:
            issue = "no_evidence" if f.evidence is None else "incomplete_window"
        elif len(times) < 6 or any(b-a > base.MOTION_STEP_MS for a,b in zip(times,times[1:])):
            issue = "sparse_samples"
        moving, agreeing = base.motion_counts(times,window) if window else (None,None)
        e = f.evidence
        r = dict(video=video,source=source,**old)
        r["baseline_motion"] = r.pop("motion_agreement")
        r["baseline"] = r.pop("holding_candidate")
        r.update(wrist_x=e.hand[0] if e else None, wrist_y=e.hand[1] if e else None,
                 box_x=e.object_center[0] if e else None, box_y=e.object_center[1] if e else None,
                 window_start_ms=times[0] if times else None, samples=len(times), window_issue=issue,
                 near_fraction=base.proximity_fraction(window) if window else None,
                 moving_steps=moving, agreeing_steps=agreeing)
        r.update(dict.fromkeys(METRICS) if issue else metrics(times,window))
        r["trend_motion"], r["stable_motion"], r["motion_reason"] = motion(r)
        for name in ARMS[1:]:
            r[name] = conjunction(r["near"], r["persistent"], r[name+"_motion"])
        yield r


SEG_FIELDS = ("video","source","object_track_id","object_class","hand","rule",
              "start_frame","end_frame","start_ms","end_ms","frames")


def segments(rows):
    """Run lengths of positives. End time is the last positive sample."""
    for arm in ARMS:
        current = None
        for r in rows:
            key = {k:r[k] for k in SEG_FIELDS[:5]}
            if current and (r[arm] != "True" or any(current[k]!=v for k,v in key.items())
                            or r["frame_idx"] != current["end_frame"]+1):
                yield current
                current = None
            if r[arm] != "True":
                continue
            if current is None:
                current = dict(**key,rule=arm,start_frame=r["frame_idx"],start_ms=r["time_ms"],frames=0)
            current.update(end_frame=r["frame_idx"],end_ms=r["time_ms"],frames=current["frames"]+1)
        if current:
            yield current


def save_results(folder, rows):
    if not rows:
        raise ValueError("No hand-object pairs in input")
    folder.mkdir(parents=True, exist_ok=True)
    base.write_csv(folder/"frames.csv", list(rows[0]), rows)
    base.write_csv(folder/"segments.csv", SEG_FIELDS, segments(rows))
