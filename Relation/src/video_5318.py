"""Run MediaPipe on MP4, align, track, filter and export 5317 observations. Single subject."""
from pathlib import Path
import json,hashlib,os,subprocess,csv
from contextlib import chdir
from tempfile import gettempdir
import track_5318 as track
from holding_candidate import INPUT_FIELDS
import quality_523 as quality
import near_525
import associate_526

MODELS=Path(os.environ.get("RELATION_MODELS",Path(__file__).resolve().parent/"models")).resolve()


def mouth(poses,i):
    sides=[poses[i,h] for h in ("left","right")]
    for r in sides:
        if not r["mouth_x"] or min(float(r["mouth_presence"]),float(r["mouth_visibility"]))<.5:
            return None
        if not (0<=float(r["mouth_x"])<float(r["width"]) and 0<=float(r["mouth_y"])<float(r["height"])):
            return None
    return tuple(sum(float(r["mouth_"+a]) for r in sides)/2 for a in "xy")


def box(r):
    return tuple(float(r[k]) for k in quality.COORDS)


def dump(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,separators=(",",":")),encoding="utf-8")


def table(path,rows,cols=()):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys() if rows else cols)
        w.writeheader()
        w.writerows(rows)


def sha(file):
    with file.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def probe(video):
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_frames",
        "-show_entries","frame=best_effort_timestamp_time,width,height","-of","json",str(video)]))
    frames=meta["frames"]
    if not frames or len({(r["width"],r["height"]) for r in frames})!=1:
        raise ValueError("Empty video or varying resolution")
    stamps=[float(r["best_effort_timestamp_time"]) for r in frames]
    times=[round(1000*(s-stamps[0])) for s in stamps]
    if any(t>=u for t,u in zip(times,times[1:])):raise ValueError("Non-increasing timestamps")
    return frames[0]["width"],frames[0]["height"],times


def decode(video,w,h,times):
    cmd=["ffmpeg","-v","error","-noautorotate","-i",str(video),"-map","0:v:0","-fps_mode","passthrough",
         "-pix_fmt","rgb24","-f","rawvideo","pipe:1"]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            for i,t in enumerate(times):
                rgb=proc.stdout.read(w*h*3)
                if len(rgb)!=w*h*3:raise ValueError("Truncated frame")
                yield i,t,rgb
            if proc.stdout.read(1) or proc.wait():raise ValueError("Frame count mismatch")
        finally:
            if proc.poll() is None:proc.kill()


def infer(video,dest,models,classes=("bottle","cup")):
    import numpy as np
    with chdir(gettempdir()):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions,vision
    W,H,times=probe(video)
    pose_file=models/"pose_landmarker_full.task"
    det_file=models/"efficientdet_lite2.tflite"
    opts=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=pose_file.read_bytes()),
              running_mode=vision.RunningMode.VIDEO,num_poses=1)
    det=vision.ObjectDetectorOptions(base_options=BaseOptions(model_asset_buffer=det_file.read_bytes()),
              running_mode=vision.RunningMode.VIDEO,category_allowlist=list(classes),score_threshold=.02)
    obs,hands=[],[]
    with chdir(gettempdir()),vision.PoseLandmarker.create_from_options(opts) as pose,             vision.ObjectDetector.create_from_options(det) as model:
        for i,t,buf in decode(video,W,H,times):
            frame=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.frombuffer(buf,np.uint8).reshape(H,W,3))
            people=pose.detect_for_video(frame,t).pose_landmarks
            points={}
            if people:
                for k,n in track.LANDMARKS.items():
                    p=people[0][n]
                    points[k]=dict(xy=[round(p.x*W,3),round(p.y*H,3)],visibility=round(p.visibility,4),
                                   presence=round(p.presence,4))
            for side,hand in enumerate(("left","right")):
                row=dict(frame_idx=i,time_ms=t,hand=hand,width=W,height=H)
                for name,n in (("wrist",15),("pinky",17),("index",19),("thumb",21),("mouth",9)):
                    p=people[0][n+side] if people else None
                    vals=(round(p.x*W,3),round(p.y*H,3),round(p.visibility,4),round(p.presence,4)) if p else [None]*4
                    for key,val in zip(("x","y","visibility","presence"),vals):row[name+"_"+key]=val
                hands.append(row)
            s,region=track.subject_geometry(points,W,H)
            detections=[]
            for x in model.detect_for_video(frame,t).detections:
                b=x.bounding_box
                left,top=max(0,b.origin_x),max(0,b.origin_y)
                right,bottom=min(W,b.origin_x+b.width),min(H,b.origin_y+b.height)
                if right>left and bottom>top:
                    detections.append({"class":x.categories[0].category_name,"score":round(x.categories[0].score,5),
                                       "bbox_xyxy":[left,top,right,bottom]})
            obs.append(dict(frame_idx=i,time_ms=t,landmarks=points,body_scale_px=s,subject_region=region,detections=detections))
    dump(dest/"observations.json",dict(image_size=[W,H],frames=obs,video_sha256=sha(video),
          classes=classes,mediapipe=mp.__version__,pose_sha256=sha(pose_file),detector_sha256=sha(det_file)))
    table(dest/"hands.csv",hands)


def rgb_grid(buf,b,W,H):
    a,t,x,y=b
    values=[]
    for j in range(4):
        for i in range(4):
            colors=[]
            for u in (.25,.75):
                for v in (.25,.75):
                    px=min(W-1,max(0,int(a+(x-a)*(i+u)/4)))
                    py=min(H-1,max(0,int(t+(y-t)*(j+v)/4)))
                    p=3*(py*W+px)
                    colors.append(buf[p:p+3])
            values.extend(round(sum(ch)/4) for ch in zip(*colors))
    return values


def align(video,c,dest):
    data=json.loads((dest/"observations.json").read_text(encoding="utf-8"))
    if sha(video)!=data["video_sha256"]:raise ValueError("Video hash mismatch")
    W,H=data["image_size"]
    obs=data["frames"]
    times=[r["time_ms"] for r in obs]
    poses={(int(x["frame_idx"]),x["hand"]):x for x in quality.read(dest/"hands.csv")}
    for (i,h),r in poses.items():
        p=obs[i]["landmarks"].get(h+"_wrist")
        if bool(p)!=bool(r["wrist_x"]):raise ValueError("Wrist missing on one side of join")
        r["wrist_replay_error_px"]=track.dist(p["xy"],(float(r["wrist_x"]),float(r["wrist_y"]))) if p else None
    table(dest/"hands.csv",list(poses.values()))
    audit,kept=track.track(obs,W,H)
    table(dest/"track_audit.csv",audit,["track_id","class","status","started_at_edge","start_ms","end_ms","observed_frames"])
    pairs=list(track.relation_rows(kept,obs,W,H))
    table(dest/"relation_input.csv",pairs,INPUT_FIELDS)
    grouped={}
    for cls in sorted({x["class"] for x in kept}):
        stage=dest/cls
        quality.run(dest,stage/"filter",c,cls)
        near_525.run(stage/"filter",dest/"hands.csv",stage/"observed")
        table(stage/"hands.csv",list(poses.values()))
        winners,_=associate_526.run(dest,stage,stage/"assignment")
        selected={(int(r["frame_idx"]),r["hand"]):r["selected"] for r in winners}
        for r in quality.read(stage/"observed/frames.csv"):
            if r["near_hand"]!="True":continue
            i=int(r["frame_idx"])
            grouped.setdefault(i,[]).append(dict(i=i,hand=r["hand"],cls=cls,track=r["object_track_id"],
                    selected=selected[i,r["hand"]]==r["object_track_id"],s=float(r["scale"]),box=box(r),
                    w=[float(r["wrist_x"]),float(r["wrist_y"])],m=mouth(poses,i)))
    rows=[]
    for i,t,buf in decode(video,W,H,times):
        for r in grouped.get(i,()):
            rows.append(dict(r,rgb=rgb_grid(buf,r["box"],W,H)))
    return dict(clip=c,times=times,near=rows,video_sha256=data["video_sha256"],
                image_size=[W,H],tracks=len(kept),pairs=len(pairs))


def process(video,c,out,models=MODELS,reuse=False,classes=("bottle","cup")):
    video=video.resolve()
    dest=out/"vision"/c
    if not reuse:infer(video,dest,models.resolve(),classes)
    result=align(video,c,dest)
    dump(out/"inputs"/(c+".json"),result)
    print(c,len(result["times"]),"frames",result["tracks"],"tracks",len(result["near"]),"Near",flush=True)
    return result
