"""Local-only interchange between ComfyUI and the handler. No pickle."""
import json
import re
import tempfile
from pathlib import Path


def state_path(run_id):
    if not re.fullmatch(r"diag_[0-9a-f]{32}", run_id):
        raise ValueError("Invalid transfer ID")
    return Path(tempfile.gettempdir()) / ("h3_" + run_id + ".safetensors")


def write_state(path, latent, positive, negative, frame):
    import torch
    from safetensors.torch import save_file
    tensors = {}

    def pack(x):
        if getattr(x, "is_nested", False):
            return ["av", [pack(t) for t in x.unbind()]]
        if isinstance(x, torch.Tensor):
            key = str(len(tensors))
            tensors[key] = x.detach().cpu().contiguous().clone()
            return ["tensor", key]
        if isinstance(x, dict):
            return ["dict", [[pack(k), pack(v)] for k, v in x.items()]]
        if isinstance(x, (list, tuple)):
            return ["tuple" if isinstance(x, tuple) else "list", [pack(v) for v in x]]
        if x is None or isinstance(x, (int, float, str, bool)):
            return ["value", x]
        raise TypeError("Unsupported conditioning field " + type(x).__name__)

    tree = pack((latent, positive, negative))
    save_file(tensors, str(path), metadata={"tree":json.dumps(tree, allow_nan=False),
                                         "frame":str(int(frame)), "format":"h3-image-v3"})


def read_state(path):
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        def unpack(pair):
            tag, x = pair
            if tag == "tensor":
                return f.get_tensor(x).clone()
            if tag == "av":
                from comfy.nested_tensor import NestedTensor
                return NestedTensor(tuple(map(unpack, x)))
            if tag == "dict":
                return {unpack(k):unpack(v) for k,v in x}
            if tag == "list":
                return list(map(unpack, x))
            if tag == "tuple":
                return tuple(map(unpack, x))
            if tag == "value":
                return x
            raise ValueError("Invalid state")
        meta = f.metadata()
        if meta["format"] != "h3-image-v3":
            raise ValueError("Unsupported draft")
        return (*unpack(json.loads(meta["tree"])), int(meta["frame"]))


class H3DraftSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":dict(run_id=("STRING",), latent=("LATENT",),
                                positive=("CONDITIONING",), negative=("CONDITIONING",),
                                frame=("INT", {"forceInput":True}))}
    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "Diagnostics"

    def save(self, run_id, latent, positive, negative, frame):
        write_state(state_path(run_id), latent, positive, negative, frame)
        return {"ui":{"frame_index":[int(frame)]}}


class H3DraftLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"run_id":("STRING",)}}
    RETURN_TYPES = ("LATENT","CONDITIONING","CONDITIONING","INT")
    FUNCTION = "load"
    CATEGORY = "Diagnostics"

    def load(self, run_id):
        return read_state(state_path(run_id))


class H3PrivatePNG:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"run_id":("STRING",)}}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "Diagnostics"

    def load(self, run_id):
        import numpy as np
        import torch
        from PIL import Image
        with Image.open(state_path(run_id).with_suffix(".png"), formats=["PNG"]) as im:
            if im.width * im.height > 16777216:
                raise ValueError("PNG exceeds 16 Mi pixels")
            return (torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32)/255)[None],)


NODE_CLASS_MAPPINGS = {c.__name__:c for c in (H3DraftSave,H3DraftLoad,H3PrivatePNG)}
