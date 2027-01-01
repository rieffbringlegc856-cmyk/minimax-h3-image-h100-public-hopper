import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import diagnostics as d


class TestDiagnostics(unittest.TestCase):
    def setUp(self):
        self.source = json.loads(Path("image_api_ready.json").read_text(encoding="utf8"))
        self.job = {"diagnostic": "vae", "image_urls": ["https://storage.yandexcloud.net/example/input.png"]}

    def test_modes(self):
        for mode, count, outputs in [("vae", 0, 3), ("krea", 1, 4), ("stages", 3, 6)]:
            wf, labels = d.graph(self.source, dict(self.job, diagnostic=mode, seed=1), "test")
            self.assertEqual(sum(n["class_type"] == "KSamplerAdvanced" for n in wf.values()), count)
            self.assertEqual(len(labels), outputs)
            self.assertNotIn("8", wf)
            self.assertEqual("9617" in wf, mode == "stages")
            self.assertEqual("9598:9121" in wf, mode == "stages")
            self.assertEqual("9749:164" in wf, mode != "vae")
            if mode == "stages":
                self.assertEqual(wf["7"]["inputs"]["strategy"], "best_quality")
                self.assertEqual(wf[next(iter(labels))]["inputs"]["images"][1], 0)
                self.assertEqual(wf[wf[next(iter(labels))]["inputs"]["images"][0]]["inputs"]["manual_index"], ["7", 2])
        self.assertEqual(self.source["9835:9812"]["inputs"]["image"], ["9644", 0])

    def test_guard(self):
        for change in ({"image_urls": []}, {"crop": [1, 2]}, {"diagnostic": "stages"},
                       {"image_urls": ["http://localhost"]}, {"krea_scale_by": 2}):
            with self.assertRaises(ValueError):
                d.run(self.source, dict(self.job, **change), None, None, ".")

    def test_grid(self):
        y, x = np.indices((128, 128))
        for strength, count in [(0, 0), (3, 4)]:
            im = Image.fromarray((100 + strength * (x % 2 + y % 2)).astype("uint8"))
            self.assertEqual(d.measure(im)["both_over_01"], count)

    def test_outputs(self):
        with tempfile.TemporaryDirectory() as root:
            results = {}
            def queue(wf):
                for k, v in wf.items():
                    if v["class_type"] == "DiagnosticVAEReport":
                        results[k] = {"precision_report": [json.dumps({"vae_dtype":"torch.float32"})]}
                    if v["class_type"] == "SaveImage":
                        path = Path(root, v["inputs"]["filename_prefix"] + ".png")
                        path.parent.mkdir(exist_ok=True)
                        Image.new("RGB", (128, 128)).save(path)
                        results[k] = {"images": [{"filename": path.name}]}
                return {"prompt_id": "1"}
            def history(pid):
                return {pid: {"status": {"status_str": "success"}, "outputs": results}}
            for crop in (None, [0, 0, .5, .5]):
                out = d.run(self.source, dict(self.job, crop=crop), queue, history, root)
                self.assertEqual(out["status"], "success")
                self.assertFalse(list(Path(root).iterdir()))
                for stage in out["stages"].values():
                    self.assertEqual("crop_png_base64" in stage, bool(crop))
                    if crop:
                        with Image.open(io.BytesIO(base64.b64decode(stage["crop_png_base64"]))) as image:
                            self.assertEqual(image.size, (64, 64))


if __name__ == "__main__":
    unittest.main()
