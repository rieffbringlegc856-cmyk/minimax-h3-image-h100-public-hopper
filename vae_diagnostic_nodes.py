"""Nodes loaded inside the ComfyUI process. No global precision changes."""
import json
import torch


class DiagnosticQwenVAE:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"precision": (["fp32", "bf16", "fp16"],)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"
    CATEGORY = "Diagnostics"

    def load(self, precision):
        import comfy.sd
        import comfy.utils
        import folder_paths
        dtype = {"fp32": torch.float32, "fp16": torch.float16,
                 "bf16": torch.bfloat16}[precision]
        path = folder_paths.get_full_path_or_raise("vae", "qwen_image_vae.safetensors")
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        # Re-read the checkpoint for each setting. Never upcast a cached low precision model.
        vae = comfy.sd.VAE(sd=sd, metadata=metadata, dtype=dtype)
        if hasattr(vae, "throw_exception_if_invalid"):
            vae.throw_exception_if_invalid()
        if vae.vae_dtype != dtype:
            raise RuntimeError("Requested VAE dtype not applied")
        return (vae,)


class DiagnosticVAEReport:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",), "run_id": ("STRING",)}}

    RETURN_TYPES = ()
    FUNCTION = "report"
    OUTPUT_NODE = True
    CATEGORY = "Diagnostics"

    def report(self, vae, run_id):
        import importlib.metadata
        try:
            audio_version = importlib.metadata.version("torchaudio")
        except importlib.metadata.PackageNotFoundError:
            audio_version = "absent"
        data = dict(vae_dtype=str(vae.vae_dtype),
                    weight_dtypes=sorted({str(p.dtype) for p in vae.first_stage_model.parameters()}),
                    device=str(vae.device), torch_version=str(torch.__version__),
                    torchaudio_version=audio_version, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                    tf32_cudnn=torch.backends.cudnn.allow_tf32)
        return {"ui": {"precision_report": [json.dumps(data)]}}


class DiagnosticPattern:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pattern": (["flat", "gradient"],)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "Diagnostics"

    def generate(self, pattern):
        if pattern == "flat":
            return (torch.full((1, 1536, 640, 3), 128/255, dtype=torch.float32, device="cpu"),)
        ramp = torch.linspace(32, 224, 640, device="cpu", dtype=torch.float32).round() / 255
        return (ramp.view(1, 1, 640, 1).expand(1, 1536, 640, 3).contiguous(),)


NODE_CLASS_MAPPINGS = {n.__name__: n for n in
                       (DiagnosticQwenVAE, DiagnosticVAEReport, DiagnosticPattern)}
