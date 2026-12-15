"""Ground relations from tracked pairs and contiguous image measurements."""
from collections import defaultdict
from math import dist
from pathlib import Path

HERE = Path(__file__).resolve().parent
import holding_trajectory as motion
from holding_candidate import Evidence, MOTION_STEP_MS
from near_525 import RADIUS, MAX_REACH, distance, finger_data
from track_5318 import center, visible
from video_5318 import mouth
from observations import load, read
from regions import MIN_POINTS, NEAR_RATIO, ellipse_gap

CATALOG = load(HERE / "catalog.json")
RULES = {x["id"]: x for x in CATALOG["predicates"]}
T, F, U = CATALOG["states"]
# Pilot profile from drinking_5317.check_lift. Symmetric distance test is experimental.
WINDOW_MS, MIN_SAMPLES, CHANGE = 300, 6, .06
MOUTH_RADIUS = .15
# Bounds from relation7.evidence. The page is assumed fixed in image coordinates.
MIN_PATH, MAX_PATH = .035, .65


def near_hand(d, votes, count):
    """Three possible votes. Missing votes cannot be counted as negative."""
    if d is None:
        return U, "missing_geometry"
    if d <= RADIUS:
        return T, "wrist_near"
    if d > MAX_REACH:
        return F, "outside_reach"
    if votes >= 2:
        return T, "finger_support"
    if votes + (3 - count) >= 2:
        return U, "incomplete_finger_votes"
    return F, "insufficient_near_votes"


def window(history, row):
    """Keep a continuous history ending now. No interpolation or ID stitching."""
    if history and (row["i"] != history[-1]["i"] + 1 or
                    not 0 < row["t"] - history[-1]["t"] <= MOTION_STEP_MS):
        history.clear()
    history.append(row)
    while len(history) > 1 and row["t"] - history[1]["t"] >= WINDOW_MS:
        history.pop(0)
    if len(history) < MIN_SAMPLES or row["t"] - history[0]["t"] < WINDOW_MS:
        return []
    return history


def change_tests(delta):
    return str(delta <= -CHANGE), str(delta >= CHANGE)


def holding(near, sustained, together, assigned):
    if near == F:
        return F, "currently_far"
    if U in (near, sustained, together):
        return U, "insufficient_evidence"
    if not assigned:
        return U, "assignment_not_confirmed"
    if F in (sustained, together):
        return F, "motion_or_proximity_failed"
    return T, "continuous_assignment_and_motion"


def add(rows, i, a, b, rule, state, why, start=None, **facts):
    if state not in CATALOG["states"] or rule not in RULES:
        raise ValueError("Unknown predicate or status")
    rows.append(dict(frame_idx=i, subject=a, predicate=rule, object=b, status=state,
                     reason=why, evidence_start_frame=i if start is None else start,
                     evidence=facts))


def persistent(seq):
    states = [p["near"] for p in seq]
    return U if not seq or U in states else str(F not in states)


def measure_pair(rows, history, x, a, b, point_a, point_b, hand):
    i = x["i"]
    add(rows, i, a, b, "near", x["near"], x["reason"], **x["facts"])
    seq = window(history, x)
    start = history[0]["i"]
    stay = persistent(seq)
    add(rows, i, a, b, "stays_near", stay,
        "incomplete_near_history" if stay == U else "continuous_near_test", start)
    valid = seq and all(p["point"] and p["center"] and p["s"] for p in seq)
    facts = {}
    earlier = later = U
    if valid:
        d0, d1 = (dist(p["point"], p["center"]) for p in (seq[0], seq[-1]))
        delta = (d1 - d0) / x["s"]
        facts = dict(start_px=d0, end_px=d1, scale_px=x["s"], delta=delta)
        earlier, later = change_tests(delta)
    for key, status in (("approaching", earlier), ("moving_away_from", later)):
        add(rows, i, point_a, point_b, key, status,
            "net_change" if valid else "incomplete_geometry", start, **facts)
    if not hand:
        return
    together, why, measures = U, "incomplete_geometry", {}
    if valid:
        samples = [Evidence(p["point"], p["center"], 0, p["s"]) for p in seq]
        measures = motion.metrics([p["t"] for p in seq], samples)
        _, together, why = motion.motion(dict(measures, window_issue=""))
    add(rows, i, point_a, point_b, "co_moving_with", together, why, start, **measures)
    assigned = bool(seq) and all(p["selected"] for p in seq)
    status, why = holding(x["near"], stay, together, assigned)
    add(rows, i, a, b, "holding", status, why, start, stays_near=stay,
        co_moving_with=together, near=x["near"], assigned=assigned)


def bottle_pairs(rows, source, times, selected, hands, pose, clip):
    histories = defaultdict(list)
    mouth_seen = set()
    for r in read(source / "bottle/observed/frames.csv"):
        i, side, track = int(r["frame_idx"]), r["hand"], r["object_track_id"]
        if (r["video"], int(r["time_ms"]), r["object_class"]) != (clip, times[i], "bottle"):
            raise ValueError("Mismatched pair stream")
        obj = "bottle/" + track
        hand = "student_1/" + side + "_hand"
        wrist = "student_1/" + side + "_wrist"
        box = [float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")] if r["xmin"] else None
        scale = pose[i]["body_scale_px"]
        d = float(r["wrist_d"]) if r["wrist_d"] else None
        point = [float(r["wrist_x"]), float(r["wrist_y"])] if d is not None else None
        if point and (not box or not scale or abs(distance(point, box) / scale - d) > .001):
            raise ValueError("Mismatched geometry")
        votes, count = int(r["votes"]), int(r["valid_fingers"])
        state, why = near_hand(d, votes, count)
        sample = dict(i=i, t=times[i], center=center(box) if box else None, s=scale)
        x = dict(sample, point=point, near=state, reason=why, selected=(i, side, track) in selected,
                 facts=dict(wrist_gap=d, votes=votes, valid_fingers=count))
        measure_pair(rows, histories[hand, obj], x, hand, obj, wrist, obj+"/center", True)
        # The bottle–mouth relation is independent of both hands.
        if (i, obj) in mouth_seen:
            continue
        mouth_seen.add((i, obj))
        m = mouth(hands, i)
        gap = distance(m, box) / scale if m and box and scale else None
        x = dict(sample, point=m, near=U if gap is None else str(gap <= MOUTH_RADIUS),
                 reason="missing_geometry" if gap is None else "mouth_box_gap",
                 facts=dict(mouth_gap=gap))
        measure_pair(rows, histories[obj, "mouth"], x, obj, "student_1/mouth",
                     obj+"/center", "student_1/mouth", False)


def other_pairs(rows, obs, poses, hands):
    seen = set()
    times = obs["drink"]["times"]
    w, h = obs["drink"]["image_size"]
    cue = {"cell phone": "looking_at_phone", "laptop": "looking_at_screen",
           "monitor": "looking_at_screen", "peer": "addressing_peer",
           "teaching_zone": "facing_teaching_zone"}
    for r in obs["rows"]:
        i, name, side = r["frame_idx"], r["object_class"], r["hand"]
        if (r["subject_id"], r["video"], r["time_ms"]) != ("student_1", obs["drink"]["clip"], times[i]):
            raise ValueError("Mismatched face/device stream")
        if name not in cue:
            continue
        target = name.replace(" ", "_") + "/" + r["object_track_id"]
        if (i, target) not in seen:
            seen.add((i, target))
            add(rows, i, "student_1/head", target, "facing", r[cue[name]], "direction_proxy",
                source_signal=cue[name])
        if name != "cell phone":
            continue
        s = poses[i]["body_scale_px"]
        point = poses[i]["landmarks"].get(side+"_wrist")
        d, fingers = None, []
        if s and point and visible(point, w, h):
            d = distance(point["xy"], r["bbox"]) / s
            info = finger_data(hands[i, side], point["xy"], r["bbox"], s)
            fingers = [v for k,v in info.items() if k.endswith("_d") and v is not None]
        votes = sum(v <= RADIUS for v in fingers)
        state, why = near_hand(d, votes, len(fingers))
        add(rows, i, "student_1/"+side+"_hand", target, "near", state, why,
            wrist_gap=d, votes=votes, valid_fingers=len(fingers))


def tip_pairs(rows, obs, poses):
    history = []
    a, b, c, d = obs["scene"]["pen"]["page"]
    for i, t in enumerate(obs["drink"]["times"]):
        point = obs["tips"].get(str(i))
        valid = str(a <= point[0] <= c and b <= point[1] <= d) if point else U
        pair = ("pen_1/tip", "page_1")
        add(rows, i, *pair, "inside_region", valid, "seeded_point" if point else "lost_point",
            point_xy=point, page_xyxy=[a,b,c,d])
        seq = window(history, dict(i=i, t=t, p=point, inside=valid))
        state, why, length = U, "incomplete_geometry", None
        s = poses[i]["body_scale_px"]
        if seq and s and all(x["p"] for x in seq):
            length = sum(dist(x["p"],y["p"]) for x,y in zip(seq, seq[1:])) / s
            if length > MAX_PATH:
                why = "possible_tracking_jump"
            else:
                state = str(length >= MIN_PATH and all(x["inside"] == T for x in seq))
                why = "path_and_containment"
        add(rows, i, *pair, "moving_over", state, why, history[0]["i"], path_in_shoulders=length)


def head_pairs(rows, data):
    """Use marked regions only. Never infer support force, eye closure or sleep."""
    history = []
    for r in data["frames"]:
        i = r["frame_idx"]
        valid = all(r[k] and r[k+"_points"] >= MIN_POINTS for k in ("head", "support"))
        gap = ellipse_gap(r["head"], r["support"]) if valid else None
        state = str(gap <= NEAR_RATIO) if valid else U
        pair = ("student_1/head", "marked_region_1")
        add(rows, i, *pair, "near", state, "ellipse_gap" if valid else "lost_points",
            gap_in_head_diameters=gap)
        seq = window(history, dict(i=i, t=r["time_ms"], near=state))
        stay = persistent(seq)
        add(rows, i, *pair, "stays_near", stay,
            "incomplete_near_history" if stay == U else "continuous_near_test", history[0]["i"])


def noun(key):
    if key.startswith("student_1/"):
        return "student's " + key.split("/")[1].replace("_"," ")
    if key.endswith("/center"):
        return "bottle center"
    kind = key.split("/")[0]
    return {"marked_region_1": "marked region", "pen_1": "tracked pen tip",
            "page_1": "page region", "cell_phone": "phone",
            "teaching_zone": "teaching area", "peer": "other person"}.get(kind, kind)


def segments(rows, times):
    """Decision time is separate from the preceding evidence window."""
    latest = {}
    output = []
    seen = set()
    for r in sorted(rows, key=lambda r:r["frame_idx"]):
        i, a, k, b = (r[key] for key in ("frame_idx", "subject", "predicate", "object"))
        key = (a, k, b)
        if (key, i) in seen:
            raise ValueError("Duplicate evaluation")
        seen.add((key, i))
        if r["status"] != T:
            latest.pop(key, None)
            continue
        old = latest.get(key)
        if old and i == old["end_frame"] + 1 and times[i] - old["end_ms"] <= MOTION_STEP_MS:
            old.update(end_frame=i, end_ms=times[i])
            continue
        spec = RULES[k]
        start = r["evidence_start_frame"]
        segment = dict(subject=a, predicate=k, object=b, status=T, scope=spec["scope"],
                       start_frame=i, end_frame=i, start_ms=times[i], end_ms=times[i],
                       evidence_start_frame=start, evidence_start_ms=times[start],
                       phrase_en=spec["phrase_en"], text_en=spec["template_en"].format(a=noun(a), b=noun(b)))
        output.append(segment)
        latest[key] = segment
    return output
