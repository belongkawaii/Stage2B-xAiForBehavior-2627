"""Image measurements for the six non-drinking rules. No filename features."""
from contextlib import chdir
from tempfile import gettempdir
from pathlib import Path
import math
import video_5318 as v

def face_info(points,scores,w,h):
    def pt(i):
        return (points[i].x*w,points[i].y*h)
    left,right=pt(33),pt(263)
    span=math.dist(left,right)
    if span<10:return
    x,y=pt(1)
    dx,dy=[(a-b)/span for a,b in zip(right,left)]
    u=x-(left[0]+right[0])/2
    z=y-(left[1]+right[1])/2
    d={x.category_name:x.score for x in scores}
    return dict(nose=[round(x,2),round(y,2)],span=round(span,2),
        yaw=round((u*dx+z*dy)/span,3),pitch=round((z*dx-u*dy)/span,3),
        roll=round(math.degrees(math.atan2(dy,dx)),2),
        blink=[round(d[k],3) for k in ("eyeBlinkLeft","eyeBlinkRight")],
        jaw=round(d["jawOpen"],3))

def measure(video,models,out):
    import numpy as np
    video=video.resolve()
    w,h,times=v.probe(video)
    face=models/"face_landmarker.task"
    det=models/"efficientdet_lite2.tflite"
    rows=[]
    with chdir(gettempdir()):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions,vision
        opts=vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=face.read_bytes()),
            num_faces=3,output_face_blendshapes=True,min_face_detection_confidence=.35)
        obj=vision.ObjectDetectorOptions(base_options=BaseOptions(model_asset_buffer=det.read_bytes()),
            category_allowlist=["cell phone","laptop","tv","book"],score_threshold=.10)
        with vision.FaceLandmarker.create_from_options(opts) as faces, vision.ObjectDetector.create_from_options(obj) as device:
            for i,t,buf in v.decode(video,w,h,times):
                frame=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.frombuffer(buf,np.uint8).reshape(h,w,3))
                fs=faces.detect(frame)
                people=[face_info(p,b,w,h) for p,b in zip(fs.face_landmarks,fs.face_blendshapes)]
                dets=[]
                for d in device.detect(frame).detections:
                    b=d.bounding_box
                    box=[max(0,b.origin_x),max(0,b.origin_y),min(w,b.origin_x+b.width),min(h,b.origin_y+b.height)]
                    if box[2]>box[0] and box[3]>box[1]:
                        dets.append(dict(bbox_xyxy=box,score=round(d.categories[0].score,4),
                            **{"class":d.categories[0].category_name}))
                rows.append(dict(frame_idx=i,time_ms=t,faces=list(filter(None,people)),detections=dets))
    result=dict(video_sha256=v.sha(video),image_size=[w,h],face_sha256=v.sha(face),detector_sha256=v.sha(det),frames=rows)
    v.dump(out,result)
    return result
