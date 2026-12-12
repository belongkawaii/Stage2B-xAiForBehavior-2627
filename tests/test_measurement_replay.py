"""Replay preserves measured geometry, strips old decisions and rejects drift."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "Evaluation/replay_verified_measurements.py"
SPEC = spec_from_file_location("replay_verified_measurements", SCRIPT)
replay = module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


class MeasurementReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "Results/source"
        self.source.mkdir(parents=True)
        self.folder = self.root / "dataset/action/clip"
        self.folder.mkdir(parents=True)
        for index in (1,2):
            Image.new("RGB", (100,80), (index,5,6)).save(self.folder/f"frame_{index}.png")
        self.candidates = self.root / "candidates.json"
        self.candidates.write_text(json.dumps({"Object":[{"ID":"OBJ_BOTTLE","Concept":"Bottle","detector_labels":["bottle"]}]}), encoding="utf-8")
        config = {
            "detector":"grounded", "dataset":str(self.root/"dataset"), "candidates":str(self.candidates),
            "object_model":str(self.root/"model"), "yolo_deps":str(self.root/"deps"),
            "mediapipe_deps":str(self.root/"legacy"), "clip_model":str(self.root/"clip"),
            "sandbox_root":str(self.root), "output":str(self.source), "video_id":["action/clip"],
            "max_age":8,
        }
        self.manifest = {"status":"completed", "completed_source_count":1,"config":config,
                         "detector":{"backend":"Grounding DINO local text-grounded RGB detection","model_files_sha256":{"model":"original-checksum"},"supported_detector_labels":["person","bottle"]}}
        self.index = {"status":"completed", "object_order":[{"concept_id":"OBJ_BOTTLE"}], "clips":[{
            "video_id":"action/clip", "source":{"path":str(self.folder),"source_type":"frame_folder"},
            "frame_count":2,"frames_file":"frames.jsonl",
        }]}
        self.frames = [{"frame_index":index,"frame_name":f"frame_{index}.png","timestamp_seconds":None,"image_size":[100,80],
                        "subject":{"valid":index==1,"state":"observed" if index==1 else "missing","bbox":[0,0,90,80] if index==1 else None,"detector_score":.8},
                        "objects":[{"valid":True,"state":"observed","bbox":[20,20,40,60],"detector_label":"bottle","detector_score":.7,"grounding_prompt":"a bottle","detector_view":"full","track_id":"OLD_ID","accepted_concept_id":"OBJ_BOTTLE","class":"Bottle","appearance":[1,0]},
                                   {"valid":False,"state":"lost","bbox":None,"detector_label":"bottle","detector_score":None,"track_id":"OLD_LOST"}]} for index in (1,2)]
        self.save()

    def save(self):
        (self.source/"run_manifest.json").write_text(json.dumps(self.manifest),encoding="utf-8")
        (self.source/"object_tracks.json").write_text(json.dumps(self.index),encoding="utf-8")
        (self.source/"frames.jsonl").write_text("".join(json.dumps(frame)+"\n" for frame in self.frames),encoding="utf-8")

    def prepare(self):
        return replay.prepare_replay(self.source,self.root/"Results/replayed",self.root)

    def test_only_raw_observed_measurements_and_current_person_are_replayed(self):
        args,provider=self.prepare()
        self.assertEqual(args.video_id,["action/clip"])
        self.assertIsInstance(args.dataset,Path)
        with provider:
            for index in (1,2):
                with Image.open(self.folder/f"frame_{index}.png") as image:
                    raw=provider.detect(image)
                self.assertEqual(len(raw),2 if index==1 else 1)
                bottle=next(item for item in raw if item["detector_label"]=="bottle")
                self.assertEqual(bottle["bbox"],[20,20,40,60])
                self.assertEqual(set(bottle),replay.MEASUREMENT_KEYS)
                self.assertFalse({"track_id","accepted_concept_id","class","appearance"}&set(bottle))
        metadata=provider.metadata()
        self.assertEqual(metadata["backend"],"verified_detector_measurement_replay")
        self.assertFalse(metadata["fresh_detector_inference"])
        self.assertTrue(metadata["replay_complete"])
        self.assertEqual(metadata["upstream_detector"]["model_files_sha256"],{"model":"original-checksum"})
        self.assertIn(self.source/"frames.jsonl",[Path(path) for path in metadata["source_frames_sha256"]])

    def test_tracker_age_override_is_explicit_and_does_not_mutate_source(self):
        args,provider=replay.prepare_replay(self.source,self.root/"Results/replayed",self.root,max_age=12)
        self.assertEqual(args.max_age,12)
        self.assertEqual(provider.metadata()["applied_config_overrides"],{"max_age":{"source":8,"replay":12}})
        self.assertEqual(json.loads((self.source/"run_manifest.json").read_text())["config"]["max_age"],8)

    def test_changed_image_content_or_size_is_rejected(self):
        for image in (Image.new("RGB",(100,80),"red"),Image.new("RGB",(101,80))):
            _,provider=self.prepare()
            with self.subTest(size=image.size),self.assertRaisesRegex(ValueError,"dimensions/content/order"):
                with provider:provider.detect(image)

    def test_incomplete_and_extra_consumption_are_rejected(self):
        _,provider=self.prepare()
        with self.assertRaisesRegex(RuntimeError,"complete recorded"):
            with provider:
                with Image.open(self.folder/"frame_1.png") as image:provider.detect(image)
        _,provider=self.prepare()
        with self.assertRaisesRegex(RuntimeError,"more frames"):
            with provider:
                for index in (1,2):
                    with Image.open(self.folder/f"frame_{index}.png") as image:provider.detect(image)
                with Image.open(self.folder/"frame_2.png") as image:provider.detect(image)

    def test_failed_runs_expanded_vocabulary_and_frame_drift_are_rejected(self):
        self.manifest["status"]="running";self.save()
        with self.assertRaisesRegex(ValueError,"completed"):self.prepare()
        self.manifest["status"]="completed";self.index["object_order"]=[];self.save()
        with self.assertRaisesRegex(ValueError,"expand"):self.prepare()
        self.index["object_order"]=[{"concept_id":"OBJ_BOTTLE"}];self.frames[1]["frame_index"]=3;self.save()
        with self.assertRaisesRegex(ValueError,"index, name or dimensions"):self.prepare()

    def test_pipeline_runner_receives_current_args_and_injected_provider(self):
        before={path:path.read_bytes() for path in self.source.iterdir() if path.is_file()}
        seen=[]
        def stub(args,*,detector_factory):
            from object_pipeline.sources import open_source
            self.assertEqual(args.output,self.root/"Results/replayed")
            with detector_factory(args.object_model,None) as detector:
                with open_source(self.folder,stride=args.stride,fps=args.fps,max_frames=args.max_frames) as source:
                    for packet in source:
                        try:seen.extend(detector.detect(packet.image))
                        finally:packet.image.close()
            return args.output/"object_tracks.json"
        result=replay.run_replay(self.source,self.root/"Results/replayed",pipeline_runner=stub,workspace_root=self.root)
        self.assertEqual(result.name,"object_tracks.json")
        self.assertEqual(len(seen),3)
        for path,contents in before.items():self.assertEqual(path.read_bytes(),contents)

    def test_output_and_frame_references_cannot_modify_or_escape_source(self):
        with self.assertRaisesRegex(ValueError,"read-only source"):
            replay.prepare_replay(self.source,self.source/"child",self.root)
        self.index["clips"][0]["frames_file"]="../../outside.jsonl";self.save()
        with self.assertRaisesRegex(ValueError,"escapes"):self.prepare()


if __name__=="__main__":unittest.main()
