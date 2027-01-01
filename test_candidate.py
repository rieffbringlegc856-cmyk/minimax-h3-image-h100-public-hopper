import io
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path
from PIL import Image
import candidate
import diagnostics
from h3_state import state_path


class Candidate(unittest.TestCase):
    def test_invalid(self):
        for opts in [dict(user_id="../x"),dict(krea_add_noise=1),dict(mode="vae"),
                     dict(second_pass_steps=81),dict(source_key="foreign")]:
            with self.assertRaises(ValueError):
                candidate.prepare(dict({"user_id":1,"mode":"draft"},**opts))

    @patch.dict(os.environ, IMAGE_S3_BUCKET="gallery",DIAG_S3_BUCKET="private",
                S3_ACCESS_KEY="mock",S3_SECRET_KEY="mock",DIAG_S3_PREFIX="")
    def test_pipeline(self):
        objects={}
        client=Mock()
        def put(**x):
            objects[x["Bucket"],x["Key"]]=x["Body"]
        client.put_object.side_effect=put
        client.get_object.side_effect=lambda Bucket,Key:dict(Body=io.BytesIO(objects[Bucket,Key]))
        mocks={k:Mock() for k in ("torch","runpod","comfy","comfy_kitchen")}
        mocks["comfy.model_patcher"]=mocks["comfy"].model_patcher
        with patch.dict(sys.modules,mocks), tempfile.TemporaryDirectory() as tmp,                 patch("candidate.connect",return_value=client), patch("private_store.connect",return_value=client),                 patch("private_store.anonymous_status",return_value=403),                 patch("diagnostics.measure",side_effect=AssertionError):
            import rp_handler as h
            outputs={}
            def queue(w):
                outputs.clear()
                for k,v in w.items():
                    cls=v["class_type"]
                    if cls=="SaveImage":
                        path=Path(tmp)/v["inputs"]["filename_prefix"]
                        path.parent.mkdir()
                        Image.new("RGB",(16,16)).save(path.parent/"out.png")
                        outputs[k]=dict(images=[dict(filename="out.png")])
                    if cls=="H3DraftSave":
                        state_path(v["inputs"]["run_id"]).write_bytes(b"latent")
                        outputs[k]=dict(frame_index=[0])
                self.assertEqual(sum(v["class_type"]=="SaveImage" for v in w.values()),1)
                self.assertNotIn("DiagnosticVAEReport",[v["class_type"] for v in w.values()])
                self.assertEqual("9835:9823" in w,krea)
                if krea:
                    self.assertEqual(w["9835:9823"]["inputs"]["add_noise"],"enable")
                    self.assertEqual(w["9762"]["inputs"]["Xi"],80)
                return dict(prompt_id="abc")
            h.queue_prompt=queue
            h.get_history=lambda pid:{pid:dict(outputs=outputs,status=dict(status_str="success"))}
            h.COMFY_OUTPUT_DIR=tmp
            def call(mode,user=1,**kwargs):
                return h.handler(dict(input=dict(mode=mode,user_id=user,**kwargs)))
            krea=False
            draft=call("draft",seed=23)
            self.assertEqual(draft["status"],"success",draft)
            self.assertRegex(draft["key"],r"^users/user_1/output/[a-f0-9]{32}\.png$")
            self.assertEqual(draft["url"],draft["image_url"])
            self.assertEqual(draft["images"][0]["s3_key"],draft["key"])
            self.assertEqual(draft["filename"],draft["key"].split("/")[-1])
            did=draft["draft_id"]
            self.assertNotIn(did[5:],draft["key"])
            self.assertEqual(call("final_minimax",2,draft_id=did)["status"],"error")
            final=call("final_minimax",draft_id=did)
            self.assertEqual(final["seed"],23,final)
            self.assertEqual(call("full")["status"],"success")
            krea=True
            self.assertEqual(call("full",enable_krea_refiner=True)["status"],"success")
            self.assertEqual(call("krea",2,source_key=final["key"])["status"],"error")
            self.assertEqual(call("krea",source_key=final["key"])["status"],"success")
            self.assertEqual(call("krea",image_urls=["https://storage.yandexcloud.net/gallery/x.png"])["status"],"success")
            self.assertEqual(sum(b=="gallery" for b,k in objects),6)
            for b,k in objects:
                if b=="gallery":
                    self.assertRegex(k,r"^users/user_1/output/[a-f0-9]{32}\.png$")
            archived="users/user_1/output/01.01.2027 - 23:17 - MiniMax H3 + Krea 2 - 0001.png"
            objects["gallery",archived]=objects.pop(("gallery",final["key"]))
            self.assertEqual(call("krea",source_key=archived)["status"],"success")
            self.assertTrue(any(b=="private" and k.endswith("state.safetensors") for b,k in objects))
