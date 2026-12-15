"""Tracking and pair geometry exported from relation_tung_buoc.ipynb."""
import math
from collections import Counter
HANDS=("right","left")
INTERIOR_SCORE=.05
LANDMARKS = {"nose": 0, "left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13,
             "right_elbow": 14, "left_wrist": 15, "right_wrist": 16}

def visible(point,W,H):
    x, y = point["xy"]
    return min(point["visibility"], point["presence"]) >= 0.5 and 0 <= x <= W and 0 <= y <= H

def subject_geometry(points,W,H):
    shoulders = [points.get(side + "_shoulder") for side in ("left", "right")]
    if not all(p and visible(p,W,H) for p in shoulders):
        return None, None
    scale = math.dist(*(p["xy"] for p in shoulders))
    if scale < 1:
        return None, None
    upper = [p["xy"] for p in points.values() if visible(p,W,H)]
    mid_x, mid_y = (sum(values) / 2 for values in zip(*(p["xy"] for p in shoulders)))
    x, y = zip(*upper)
    region = (max(0, min(min(x), mid_x - scale) - 0.4 * scale),
              max(0, min(min(y), mid_y - scale) - 0.4 * scale),
              min(W, max(max(x), mid_x + scale) + 0.4 * scale),
              min(H, max(max(y), mid_y + scale) + 0.4 * scale))
    return round(scale, 4), region


from math import ceil, dist, hypot
from statistics import median

def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

def box_iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = w * h
    return overlap / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap)

def near_edge(box, width, height, fraction=0.04):
    return min(box[0], box[1], width - box[2], height - box[3]) <= fraction * min(width, height)

def association_cost(track, detection, time_ms, diagonal):
    if track["class"] != detection["class"]:
        return None
    last = track["last_box"]
    current = detection["bbox_xyxy"]
    vx, vy = track["velocity"]
    elapsed = time_ms - track["last_ms"]
    dt = min(elapsed, 120)
    forecast = [last[0]+vx*dt, last[1]+vy*dt, last[2]+vx*dt, last[3]+vy*dt]
    overlap = max(box_iou(forecast, current), box_iou(last, current))
    difference = dist(center(forecast), center(current))
    size = max(last[2]-last[0], last[3]-last[1], current[2]-current[0], current[3]-current[1])
    gate = max(0.035 * diagonal, 0.55 * size) + 0.00008 * elapsed * diagonal
    if overlap < 0.08 and difference > gate:
        return None
    return 0.60 * min(difference / gate, 1) + 0.40 * (1-overlap)

def track_detections(rows, width, height, *, edge_fraction=0.04, edge_score=0.02,
                     interior_score=0.05, continue_score=0.025, confirm_ms=160, max_gap_ms=360):
    diagonal = hypot(width, height)
    tracks, active = [], []
    for row in rows:
        index, ms = row["frame_idx"], row["time_ms"]
        candidates = []
        for det in sorted(row["detections"], key=lambda item: item["score"], reverse=True):
            border = near_edge(det["bbox_xyxy"], width, height, edge_fraction)
            if det["score"] < (edge_score if border else min(interior_score, continue_score)):
                continue
            if not any(other["class"] == det["class"] and box_iou(other["bbox_xyxy"], det["bbox_xyxy"]) > 0.55
                       for other, _ in candidates):
                candidates.append((det, border))
        active = [t for t in active
                  if ms - t["last_ms"] <= (max_gap_ms if t["confirmed"] else confirm_ms)]
        options = []
        for ti, track in enumerate(active):
            for di, (det, _) in enumerate(candidates):
                cost = association_cost(track, det, ms, diagonal)
                if cost is not None:
                    options.append((cost, not track["confirmed"], -det["score"], ti, di))
        matched_tracks, matched_detections = set(), set()
        for _, _, _, ti, di in sorted(options):
            if ti in matched_tracks or di in matched_detections:
                continue
            track, det = active[ti], candidates[di][0]
            before, after = center(track["last_box"]), center(det["bbox_xyxy"])
            dt = ms - track["last_ms"]
            track["velocity"] = tuple((a - b) / dt for a, b in zip(after, before))
            track["last_box"] = det["bbox_xyxy"]
            track["last_ms"] = ms
            track["observations"][index] = det
            track["confirmed"] = True
            matched_tracks.add(ti)
            matched_detections.add(di)

        for di, (det, border) in enumerate(candidates):
            if di in matched_detections or det["score"] < (edge_score if border else interior_score):
                continue
            track = {"track_id": f"track_{len(tracks)+1:04d}", "class": det["class"],
                     "confirmed": False, "started_at_edge": border, "last_ms": ms,
                     "last_box": det["bbox_xyxy"], "velocity": (0, 0), "observations": {index: det}}
            tracks.append(track)
            active.append(track)
    return tracks

def is_background(track, rows, width, height):
    detections = list(track["observations"].items())
    if not track["confirmed"] or len(detections) < 5:
        return False
    first, last = detections[0][0], detections[-1][0]
    if rows[last]["time_ms"] - rows[first]["time_ms"] < 480:
        return False
    centers = [center(det["bbox_xyxy"]) for _, det in detections]
    middle = tuple(median(axis) for axis in zip(*centers))
    radius = 0.045 * hypot(width, height)
    if sum(dist(point, middle) <= radius for point in centers) < ceil(0.9 * len(centers)):
        return False

    comparisons = []
    for (index, _), (x, y) in zip(detections, centers):
        frame = rows[index]
        region = frame["subject_region"]
        if region is None:
            continue
        x1, y1, x2, y2 = region
        inside = x1 <= x <= x2 and y1 <= y <= y2
        if "landmarks" in frame:
            reliable = [p["xy"] for p in frame["landmarks"].values()
                        if min(p["presence"], p["visibility"]) >= 0.5]
            # Tránh coi các góc trống trong hình chữ nhật lớn là gần người.
            scale = frame["body_scale_px"]
            inside = inside and any(dist((x, y), p) <= 0.52 * scale for p in reliable)
        comparisons.append(inside)
    return len(comparisons) >= ceil(0.6 * len(detections)) and sum(comparisons) / len(comparisons) <= 0.12
def relation_rows(kept,observations,W,H):
    for track in kept:
        measured = track["observations"]
        for i in range(min(measured), max(measured) + 1):
            frame = observations[i]
            detection = measured.get(i)
            box = detection["bbox_xyxy"] if detection else [None] * 4
            x1, y1, x2, y2 = box
            for hand in HANDS:
                wrist = frame["landmarks"].get(hand + "_wrist")
                use_hand = wrist and visible(wrist,W,H)
                x, y = wrist["xy"] if use_hand else (None, None)
                distance = None
                if detection and use_hand:
                    distance = round(math.hypot(max(x1-x,0,x-x2), max(y1-y,0,y-y2)), 4)
                yield dict(frame_idx=i, time_ms=frame["time_ms"], object_track_id=track["track_id"],
                           object_class=track["class"], hand=hand, hand_x=x, hand_y=y,
                           xmin=x1, ymin=y1, xmax=x2, ymax=y2, distance_px=distance,
                           body_scale_px=frame["body_scale_px"], hand_valid=int(bool(use_hand)),
                           object_valid=int(bool(detection)))


def track(observations,W,H):
    tracks=track_detections(observations,W,H)
    timestamps=[x["time_ms"] for x in observations]
    audit=[]

    kept = []
    for track in tracks:
        scores = [detection["score"] for detection in track["observations"].values()]
        strong_enough = max(scores) >= INTERIOR_SCORE or sum(s >= 0.7 * INTERIOR_SCORE for s in scores) >= 3
        if not track["confirmed"]:
            state = "tentative"
        elif is_background(track, observations, W, H):
            state = "background"
        elif not strong_enough:
            state = "weak"
        else:
            state = "kept"
        track["status"] = state
        if state == "kept":
            kept.append(track)
        indices = list(track["observations"])
        audit.append({"track_id": track["track_id"], "class": track["class"], "status": state,
                      "started_at_edge": int(track["started_at_edge"]),
                      "start_ms": timestamps[indices[0]], "end_ms": timestamps[indices[-1]],
                      "observed_frames": len(indices)})
    return audit,kept
