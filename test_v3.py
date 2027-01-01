import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import diagnostics
import drafts
import h3_state
import private_store


class V3(unittest.TestCase):
    def test_graphs(self):
        source = json.loads(Path("image_api_ready.json").read_text(encoding="utf8"))
        for mode, yes, no in [
            ("draft", ["9617","9618","7"], ["9838","9645","9749:164"]),
            ("final_minimax", ["9838","9645","7"], ["9617","3","9598:138","9749:164"]),
            ("krea", ["9835:9823"], ["9617","9645","3"])]:
            job = dict(diagnostic=mode)
            if mode == "krea":
                job["source_key"] = "private"
            wf, labels = diagnostics.graph(source, job, "test")
            for k in yes:
                self.assertIn(k,wf)
            for k in no:
                self.assertNotIn(k,wf)
            self.assertNotIn("8",wf)
            if mode == "final_minimax":
                self.assertEqual(wf["7"]["inputs"]["strategy"],"manual_index")

    def test_scoped_access(self):
        store = object.__new__(private_store.PrivateStore)
        store.prefix = "sub/image-diagnostics/diag_test/"
        store.read = Mock(return_value=b"image")
        for key in ("../../abc", "input/abc.png", "sub/image-diagnostics/diag_test/03_source.png"):
            with self.assertRaises(private_store.StorageError):
                store.png(key)
        self.assertEqual(store.png("sub/image-diagnostics/diag_"+"a"*32+"/03_source.png"),b"image")
        with self.assertRaises(private_store.StorageError):
            drafts.draft_key(store,"../input")

    def test_resume(self):
        try:
            import torch
            import safetensors
        except ImportError:
            self.skipTest("Requires local torch + safetensors")
        class AV:
            is_nested = True
            def __init__(self,t):
                self.t=t
            def unbind(self):
                return self.t
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,
                {"comfy.nested_tensor":SimpleNamespace(NestedTensor=AV)}):
            folder = "diag_"+"b"*32
            path = Path(tmp)/"a"
            video = torch.randn(1,24,2,8,8,dtype=torch.bfloat16)
            audio = torch.randn(1,32,2,8)
            latent = dict(samples=AV((video,audio)), h3_context_frames=5)
            cond = [[audio,dict(minimax_refs=[dict(latent=video)])]]
            h3_state.write_state(path, latent, cond, cond, 3)
            store = object.__new__(private_store.PrivateStore)
            store.prefix = "image-diagnostics/"+folder+"/"
            data = {}
            store.put = lambda name,buf,mime: data.update({store.prefix+name:buf})
            store.read = lambda key,limit: data[key]
            drafts.export_state(dict(seed=123, image_urls=["private"],steps=6),store,path,3,folder)
            job = drafts.restore_job(dict(draft_id=folder,seed=998,second_pass_steps=2),store,Path(tmp)/"b")
            self.assertNotIn("image_urls",job)
            self.assertEqual((job["seed"],job["second_pass_steps"]),(123,2))
            state,pos,neg,index = h3_state.read_state(Path(tmp)/"b")
            self.assertEqual((index,state["h3_context_frames"]),(3,5))
            for x,y in zip(state["samples"].unbind(),(video,audio)):
                self.assertTrue(torch.equal(x,y))
                self.assertEqual(x.dtype,y.dtype)
            self.assertTrue(torch.equal(neg[0][1]["minimax_refs"][0]["latent"],video))
            data[store.prefix+"state.safetensors"] = b"broken"
            with self.assertRaises(private_store.StorageError):
                drafts.restore_job(dict(draft_id=folder),store,path)
