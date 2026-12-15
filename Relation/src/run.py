"""Run an offline demo or extract relation evidence from one local video."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

import observations
import predicates as rules
import regions

ROOT = Path(__file__).resolve().parent.parent


def check_models(folder, download=False):
    manifest = observations.load(ROOT / "src/models.json")
    for name, spec in manifest.items():
        dest = folder / name
        if not dest.exists():
            if not download:
                raise FileNotFoundError(f"{name} missing. Use --download-models or --models.")
            folder.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(spec["url"], timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != spec["sha256"]:
                raise ValueError(f"Unexpected download for {name}")
            dest.write_bytes(data)
        if observations.v.sha(dest) != spec["sha256"]:
            raise ValueError(f"Check model checksum for {name}")


def demo():
    """Synthetic coordinates, 25 FPS. One hand and one selected bottle moving up."""
    rows, history = [], []
    times = list(range(0, 360, 40))
    for i, t in enumerate(times):
        y = 140 - 3*i
        item = dict(i=i, t=t, center=(70,y), point=(76,y), s=80, near=rules.near_hand(0,0,0)[0],
                    reason="wrist_inside_synthetic_box", selected=True,
                    facts=dict(wrist_xy=[76,y], bbox_xyxy=[60,y-15,80,y+15], scale_px=80))
        rules.measure_pair(rows, history, item, "student_1/left_hand", "bottle/demo",
                           "student_1/left_wrist", "bottle/demo/center", True)
    return rows, times


def evaluate(obs, source, marked=None):
    """Use measurements only. Track IDs are scoped to one video."""
    raw = obs["drink"]
    times = raw["times"]
    pose = observations.load(source / "observations.json")
    if (pose["video_sha256"] != raw["video_sha256"] or pose["image_size"] != raw["image_size"]
            or list(enumerate(times)) != [(x["frame_idx"], x["time_ms"]) for x in pose["frames"]]
            or any(t >= u for t,u in zip(times,times[1:]))):
        raise ValueError("Mismatched video or timeline")
    hands = {(int(x["frame_idx"]), x["hand"]):x for x in observations.read(source / "hands.csv")}
    if any(int(hands[i,h]["time_ms"]) != t for i,t in enumerate(times) for h in ("left","right")):
        raise ValueError("Mismatched hand timestamps")
    rows = []
    if (source / "bottle/observed/frames.csv").is_file():
        selected = {(r["i"],r["hand"],r["track"]) for r in raw["near"] if r["selected"]}
        rules.bottle_pairs(rows, source, times, selected, hands, pose["frames"], raw["clip"])
    elif raw["tracks"]:
        raise ValueError("Missing bottle measurements")
    rules.other_pairs(rows, obs, pose["frames"], hands)
    if obs["scene"].get("pen"):
        rules.tip_pairs(rows, obs, pose["frames"])
    if marked is not None:
        if (marked["video_sha256"] != raw["video_sha256"] or marked["image_size"] != raw["image_size"]
                or list(enumerate(times)) != [(x["frame_idx"],x["time_ms"]) for x in marked["frames"]]):
            raise ValueError("Mismatched marked regions")
        rules.head_pairs(rows, marked)
    return rows, times


def output(folder, rows, times, metadata):
    events = rules.segments(rows, times)
    result = dict(metadata, version=rules.CATALOG["version"], subject_id="student_1",
                  frames=len(times), relations=events,
                  empty_reason=None if events else ("no_positive_rule" if rows else "no_supported_pairs"))
    with (folder/"frames.jsonl").open("w",encoding="utf8") as stream:
        for r in sorted(rows,key=lambda x:x["frame_idx"]):
            stream.write(json.dumps(dict(r,time_ms=times[r["frame_idx"]]),allow_nan=False)+"\n")
    (folder/"relations.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, help="Local MP4. Omit for a synthetic example.")
    p.add_argument("--scene", type=Path, help="Optional region and landmark seeds in JSON")
    p.add_argument("--models", type=Path, default=ROOT/"models")
    p.add_argument("--download-models", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT/"outputs", help="Parent of a new run folder")
    p.add_argument("--motion-index", type=Path)
    p.add_argument("--dataset-root", type=Path)
    args = p.parse_args()
    if bool(args.motion_index) != bool(args.dataset_root):
        p.error("Supply --motion-index and --dataset-root together")
    if not args.video and (args.motion_index or args.scene or args.download_models):
        p.error("Provide --video to use these options")
    args.out.mkdir(parents=True,exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run_",dir=args.out.resolve()))
    meta = dict(split=None,sample_id=None,relative_path=None,alignment="unlinked",mode="synthetic")
    if not args.video:
        rows,times = demo()
    else:
        video = args.video.resolve(strict=True)
        if args.motion_index:
            rel = video.relative_to(args.dataset_root.resolve()).as_posix()
            item = observations.motion_index(args.motion_index)[rel]
            meta.update({key:item[key] for key in ("split","sample_id","relative_path")})
            meta["alignment"] = "clip_only"
        scene = observations.load(args.scene) if args.scene else {}
        if set(scene) - {"pen","teaching","screen","regions"}:
            p.error("Unexpected scene key")
        check_models(args.models, args.download_models)
        observations.extract(video,folder,args.models.resolve(),scene)
        obs = observations.load(folder/"V01/features.json")
        meta.update(mode="assisted" if scene else "automatic", video_sha256=obs["drink"]["video_sha256"])
        marked = None
        if "regions" in scene:
            marked = regions.observe(video,**scene["regions"])
            observations.v.dump(folder/"V01/regions.json",marked)
        rows,times = evaluate(obs,folder/"vision/V01",marked)
    result = output(folder,rows,times,meta)
    for r in result["relations"][:10]:
        print(f'{r["start_ms"]}-{r["end_ms"]} ms | {r["predicate"]} | {r["text_en"]}')
    print("Segments:",len(result["relations"]),result["empty_reason"] or "")
    print(folder/"relations.json")


if __name__ == "__main__":
    main()
