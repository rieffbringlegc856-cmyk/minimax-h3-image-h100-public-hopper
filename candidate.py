"""RunPod API for a trusted server. Never expose the RunPod credential in a browser."""
import io
import os
import re
import secrets
import time
import uuid
from urllib.parse import quote

from PIL import Image
from drafts import restore_job
from h3_state import state_path
from private_store import ENDPOINT, PrivateStore, StorageError, connect

PROMPT = ("Professional portrait photography, natural human skin texture, subtle visible pores, "
          "realistic individual hair strands, natural soft lighting, accurate skin tones, "
          "preserve facial identity, facial features, tattoos and composition.")


class Gallery(PrivateStore):
    def __init__(self, owner):
        self.bucket = os.getenv("IMAGE_S3_BUCKET", "").strip()
        if (not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", self.bucket)
                or self.bucket == os.getenv("DIAG_S3_BUCKET", "").strip()):
            raise StorageError("Configure IMAGE_S3_BUCKET separately from DIAG_S3_BUCKET")
        self.root = f"users/user_{owner}/"
        self.prefix = self.root + "output/"
        self.client = connect()

    def image(self, name, image):
        # The site's archive_worker_result recognizes only a flat 32-hex PNG.
        # Use a fresh identifier independent of the private draft capability.
        return super().image(uuid.uuid4().hex, image)

    def png(self, key):
        if (not isinstance(key, str) or not key.startswith(self.root + "output/")
                or any(x in ("", ".", "..") for x in key.split("/"))
                or not key.lower().endswith(".png")):
            raise ValueError("Expected own gallery output PNG key")
        data = self.read(key, 64*1024**2)
        with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
            if im.width * im.height > 16*1024**2:
                raise ValueError("PNG exceeds 16 Mi pixels")
            im.verify()
        return data


def prepare(data):
    if not isinstance(data, dict):
        raise ValueError("Expected input object")
    mode = data.get("mode")
    if mode not in ("draft","full","final_minimax","krea"):
        raise ValueError("mode must be draft, final_minimax, full or krea")
    owner = str(data.get("user_id", ""))
    if not re.fullmatch(r"[0-9A-Za-z_-]{1,64}", owner):
        raise ValueError("Trusted user_id required")
    if any(k in data for k in ("diagnostic","crop","pattern","vae_precision","selected_frame")):
        raise ValueError("Diagnostic inputs disabled")
    j = dict(data, diagnostic=mode, save_private=True, _candidate=True)
    j.setdefault("seed", secrets.randbits(53))
    j.setdefault("krea_seed",j["seed"])
    j.setdefault("steps",j.get("first_pass_steps",10))
    j.setdefault("krea_prompt",PROMPT)
    j.setdefault("krea_color_match",0)
    j.setdefault("krea_keep_likeness",False)
    j.setdefault("krea_add_noise",True)
    j.setdefault("enable_krea_refiner", mode=="krea")
    if any(type(j[k]) is not bool for k in ("krea_add_noise","krea_keep_likeness","enable_krea_refiner")):
        raise ValueError("Use JSON booleans")
    if mode!="full" and j["enable_krea_refiner"] != (mode=="krea"):
        raise ValueError("Optional Krea is available in full mode")
    if "source_key" in j and (mode!="krea" or j.get("image_urls")):
        raise ValueError("source_key requires standalone Krea without image_urls")
    if mode=="final_minimax" and j.get("image_urls"):
        raise ValueError("Final uses stored conditioning")
    for prefix in ("second_pass_", "krea_refiner_"):
        d=j.setdefault(prefix+"details",80)
        s=j.setdefault(prefix+"steps",4)
        if type(d)!=int or type(s)!=int or not 1<=s<=d<=100:
            raise ValueError("Expected 1 <= steps <= details <= 100")
    if type(j["steps"])!=int or not 1<=j["steps"]<=50:
        raise ValueError("Invalid first pass steps")
    for k in ("seed","krea_seed"):
        if type(j[k])!=int or not 0<=j[k]<2**53:
            raise ValueError("Expected nonnegative safe integer seed")
    if not 0<=float(j["krea_color_match"])<=1 or not 0<float(j.get("megapixels",4))<=16:
        raise ValueError("Invalid color strength or resolution")
    return owner, j


def serve(event, execute):
    start=time.monotonic()
    run="diag_"+uuid.uuid4().hex
    path=state_path(run)
    try:
        owner,j=prepare(event.get("input"))
        mode=j["diagnostic"]
        gallery=Gallery(owner)
        if mode in ("draft","final_minimax"):
            state=PrivateStore("users/"+owner+"/"+run)
            if mode=="final_minimax":
                j=restore_job(j,state,path)
                j.update(_candidate=True,enable_krea_refiner=False)
            gallery.state=state
        if "source_key" in j:
            path.with_suffix(".png").write_bytes(gallery.png(j["source_key"]))
        result=execute(j,run,gallery)
        if result["status"]!="success":
            return {k:v for k,v in result.items() if k in ("status","message","failed_node","prompt_id")}
        image=next(iter(result["stages"].values()))
        settings={k:v for k,v in j.items() if k in (
            "steps","second_pass_steps","second_pass_details","enable_krea_refiner",
            "krea_refiner_steps","krea_refiner_details","krea_add_noise","krea_keep_likeness",
            "krea_color_match","aspect_ratio","megapixels","sampler_name","scheduler")}
        if mode=="krea":
            settings={k:v for k,v in settings.items() if "krea" in k}
        elif not j["enable_krea_refiner"]:
            settings={k:v for k,v in settings.items() if not k.startswith("krea_")}
        out={k:v for k,v in result.items() if k in (
            "status","prompt_id","draft_id","frame_index","expires_at","krea_seed")}
        if mode=="final_minimax":
            out["expires_at"]=j["expires_at"]
        key=image["key"]
        filename=key.rsplit("/",1)[1]
        url=f"{ENDPOINT}/{gallery.bucket}/{quote(key)}"
        entry=dict(filename=filename,s3_key=key,url=url,upload_error=None)
        return dict(out,mode=mode,seed=j["seed"],settings=settings,
                    elapsed_seconds=round(time.monotonic()-start,2),
                    url=url,image_url=url,filename=filename,s3_key=key,images=[entry],**image)
    except (ValueError,StorageError) as exc:
        return dict(status="error",message=str(exc)[:250])
    except Exception:
        return dict(status="error",message="Check worker configuration, input and S3 permissions")
    finally:
        path.unlink(missing_ok=True)
        path.with_suffix(".png").unlink(missing_ok=True)
