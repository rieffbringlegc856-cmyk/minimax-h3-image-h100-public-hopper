import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from PIL import Image
import diagnostics as d
import private_store as storage


class V2(unittest.TestCase):
    def setUp(self):
        self.wf = json.loads(Path("image_api_ready.json").read_text(encoding="utf8"))
        self.job = dict(diagnostic="vae", pattern="flat", save_private=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.client = Mock()
        self.check = Mock(return_value=403)
        for ctx in (patch.dict(os.environ, dict(DIAG_S3_BUCKET="example", S3_ACCESS_KEY="test",
                                                S3_SECRET_KEY="test"), clear=True),
                    patch.object(storage, "connect", return_value=self.client),
                    patch.object(storage, "anonymous_status", self.check)):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.calls = []

    def queue(self, wf):
        self.calls.append(wf)
        self.outputs = {}
        precision = wf["9749:163"]["inputs"].get("precision", "default")
        dtype = {"default":"bfloat16","bf16":"bfloat16","fp16":"float16","fp32":"float32"}[precision]
        for key, node in wf.items():
            if node["class_type"] == "DiagnosticVAEReport":
                self.outputs[key] = {"precision_report":[json.dumps(dict(vae_dtype="torch."+dtype))]}
            if node["class_type"] == "SaveImage":
                path = self.root / (node["inputs"]["filename_prefix"] + ".png")
                path.parent.mkdir(exist_ok=True)
                Image.new("RGB", (64, 64)).save(path)
                self.outputs[key] = {"images":[{"filename":path.name}]}
        return {"prompt_id":"mock"}

    def execute(self, **changes):
        def history(pid):
            return {pid:dict(outputs=self.outputs, status={"status_str":"success"})}
        return d.run(self.wf, dict(self.job, **changes), self.queue, history, self.root)

    def test_private_sweep(self):
        result = self.execute(vae_precision="all")
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(self.calls), 4)
        for wf in self.calls:
            self.assertNotIn("3", wf)
            self.assertNotIn("9617", wf)
            self.assertNotIn("9835:9823", wf)
            self.assertIn("DiagnosticPattern", [node["class_type"] for node in wf.values()])
        self.assertEqual(self.client.put_object.call_count, 20)
        for call in self.client.put_object.call_args_list:
            obj = call.kwargs
            self.assertTrue(obj["Key"].startswith("image-diagnostics/diag_"))
            self.assertNotIn("ACL", obj)
            if obj["Key"].endswith(".png"):
                with Image.open(io.BytesIO(obj["Body"])) as im:
                    self.assertFalse(im.info)
        self.assertFalse(list(self.root.iterdir()))

    def test_fail_closed(self):
        for status in (200, 404, 302):
            self.check.return_value = status
            self.assertEqual(self.execute()["status"], "error")
        self.assertFalse(self.calls)
        self.assertTrue(all(c.kwargs["Key"].endswith("/privacy-check.png")
                            for c in self.client.put_object.call_args_list))
        del os.environ["DIAG_S3_BUCKET"]
        self.assertEqual(self.execute()["status"], "error")

    def test_no_storage_and_krea_seed(self):
        res = self.execute(diagnostic="krea", pattern=None, save_private=False,
                           image_urls=["https://storage.yandexcloud.net/example/input.png"])
        self.assertEqual(res["seed"], self.wf["9791"]["inputs"]["seed"])
        self.client.put_object.assert_not_called()

    def test_fail_upload(self):
        self.client.put_object.side_effect = [None, Exception("sensitive")]
        res = self.execute(vae_precision="all")
        self.assertEqual(res["status"], "error")
        self.assertNotIn("sensitive", str(res))
        self.assertFalse(list(self.root.iterdir()))
        self.assertEqual(len(self.calls), 1)

    def test_modes_guard(self):
        for opts in [dict(pattern="unknown"), dict(vae_precision="int8"), dict(save_private="true"),
                     dict(pattern="gradient", image_urls=["https://storage.yandexcloud.net/a/b"])]:
            with self.assertRaises(ValueError):
                self.execute(**opts)
        self.assertFalse(self.calls)

    def test_nodes(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch not installed")
        import vae_diagnostic_nodes as n
        for key in ("flat", "gradient"):
            image, = n.DiagnosticPattern().generate(key)
            self.assertEqual(tuple(image.shape), (1, 1536, 640, 3))
        sd = SimpleNamespace(VAE=Mock(side_effect=lambda **kw: SimpleNamespace(
            vae_dtype=kw["dtype"], first_stage_model=torch.nn.Linear(1,1,dtype=kw["dtype"]),device="cpu")))
        utils = SimpleNamespace(load_torch_file=lambda *a,**kw: ({},{}))
        with patch.dict(sys.modules, {"comfy":SimpleNamespace(sd=sd,utils=utils),
                                      "comfy.sd":sd, "comfy.utils":utils,
                                      "folder_paths":SimpleNamespace(get_full_path_or_raise=lambda *a:"test")}):
            for key, target in [("fp32",torch.float32),("bf16",torch.bfloat16),("fp16",torch.float16)]:
                vae, = n.DiagnosticQwenVAE().load(key)
                report = json.loads(n.DiagnosticVAEReport().report(vae, "test")["ui"]["precision_report"][0])
                self.assertEqual(report["weight_dtypes"], [str(target)])
                self.assertEqual(report["vae_dtype"], str(target))
