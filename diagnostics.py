"""Diagnostic endpoint only. Optional private export of clean PNGs."""
import base64
import json
from private_store import PrivateStore, StorageError
import io
import shutil
import time
import uuid
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image


def measure(image):
    a = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = a.shape
    n = 64
    if min(h, w) < n:
        raise ValueError("Image too small")
    blocks = a[:h//n*n, :w//n*n].reshape(h//n, n, w//n, n).transpose(0, 2, 1, 3)
    win = np.outer(np.hanning(n), np.hanning(n))
    win /= win.sum()
    values = []
    for row in blocks:
        f = np.fft.fft2((row - row.mean((1, 2), keepdims=True)) * win)
        values.append(np.stack([f[:, 0, 32].real, f[:, 32, 0].real, abs(f[:, 8, 0])]))
    x, y, eight = np.concatenate(values, axis=1)
    return dict(width=w, height=h, blocks=x.size,
                median_x2=float(np.median(abs(x))), median_y2=float(np.median(abs(y))),
                median_y8=float(np.median(eight)),
                both_over_01=int(((abs(x) > .1) & (abs(y) > .1)).sum()),
                luma_p05_p50_p95=np.percentile(a, [5, 50, 95]).tolist())


def graph(source, job, folder):
    wf = deepcopy(source)
    mode = job["diagnostic"]
    if mode not in ("vae", "krea", "stages", "draft", "final_minimax", "full"):
        raise ValueError("Invalid diagnostic mode")
    precision = job.get("vae_precision", "default")
    if precision not in ("default", "fp32", "fp16", "bf16"):
        raise ValueError("Invalid VAE precision")
    if precision != "default":
        wf["9749:163"] = dict(class_type="DiagnosticQwenVAE", inputs={"precision": precision})
    pattern = job.get("pattern")
    if pattern is not None and (mode != "vae" or pattern not in ("flat", "gradient")):
        raise ValueError("Use flat or gradient in vae mode")
    if type(job.get("save_private", False)) is not bool:
        raise ValueError("save_private must be boolean")
    refs = job.get("image_urls", [])
    if not isinstance(refs, list) or len(refs) > 9 or any(
            not isinstance(u, str) or not u.startswith("https://storage.yandexcloud.net/")
            for u in refs):
        raise ValueError("Use a list of up to nine Yandex Object Storage HTTPS URLs")
    if pattern and refs:
        raise ValueError("Choose a pattern or a source PNG")
    if not pattern and mode in ("vae","krea") and "source_key" not in job and len(refs) != 1:
        raise ValueError("Supply exactly one source PNG")
    if mode in ("stages","krea") and job.get("enable_krea_refiner", True) is not True:
        raise ValueError("Krea sampling must be enabled")
    if mode == "stages" and "seed" not in job:
        raise ValueError("A fixed seed is required")
    if job.get("krea_scale_by", 1) != 1:
        raise ValueError("Keep scale at 1 for aligned comparisons")
    labels = {}

    def add(cls, **inputs):
        key = str(20000 + len(wf))
        wf[key] = {"class_type": cls, "inputs": inputs}
        return [key, 0]

    def save(name, images):
        key = add("SaveImage", filename_prefix=folder + "/" + name, images=images)[0]
        labels[key] = name

    def decoded(latent, frame):
        frames = add("H3ImageDecode", samples=latent, vae=wf["6"]["inputs"]["vae"])
        options = dict(wf["7"]["inputs"], frames=frames, strategy="manual_index",
                       manual_index=frame, recommended_index=[frames[0], 3])
        return add("H3ImageFrameSelector", **options)

    if mode in ("draft", "final_minimax"):
        if precision != "default":
            raise ValueError("Qwen precision does not apply to MiniMax")
        if mode == "draft":
            wf["6"]["inputs"]["samples"] = ["9617", 0]
            save("01_first", ["7", 0])
            extra = add("H3DraftSave", run_id=folder, latent=["9617",0],
                        positive=["9618",0], negative=["9621",0], frame=["7",2])[0]
        else:
            wf["9598:143"]["inputs"]["item_1"] = "unused"  # preserve list indices without CLIP
            key = add("H3DraftLoad", run_id=folder)[0]
            wf["9836"]["inputs"]["av_latent"] = [key,0]
            wf["9645"]["inputs"].update(positive=[key,1],negative=[key,2])
            wf["7"]["inputs"].update(strategy="manual_index",manual_index=[key,3])
            save("03_source", ["7",0])
            extra = key
        return connected(wf, labels, extra)
    if mode == "full":
        pixels = ["9644", 0]
    elif mode == "stages":
        # Follow the actual winning index from the second pass in both earlier previews.
        frame = job.get("frame_index")
        if frame is not None:
            if type(frame) is not int or not 0 <= frame <= 4:
                raise ValueError("frame_index must be 0..4")
            wf["7"]["inputs"].update(strategy="manual_index", manual_index=frame)
        index = ["7", 2] if frame is None else frame
        save("01_first", decoded(["9617", 0], index))
        save("02_upscaled", decoded(["9837", 0], index))
        pixels = ["9644", 0]
    else:
        pixels = add("DiagnosticPattern", pattern=pattern) if pattern else ["4", 0]
        if "source_key" in job:
            pixels = add("H3PrivatePNG", run_id=folder)
        for key, field in (("9812", "image"), ("9819", "source_image"), ("9818", "image")):
            wf["9835:" + key]["inputs"][field] = pixels
    if job.get("_candidate"):
        output = pixels
        if job["enable_krea_refiner"]:
            output = ["9835:9814" if job["krea_color_match"] else "9835:9813", 0]
        save("result", output)
        return connected(wf, labels, output[0])
    save("03_source", pixels)
    vae = ["9749:163", 0]
    tiled = ["9835:9822", 0]
    tiled_decode = dict(wf["9835:9813"]["inputs"], samples=tiled)
    save("04_tiled_vae", add("VAEDecodeTiled", **tiled_decode))
    if mode == "vae" or job.get("compare_plain_vae") is True:
        plain = add("VAEEncode", pixels=pixels, vae=vae)
        save("04_plain_vae", add("VAEDecode", samples=plain, vae=vae))
    if mode != "vae":
        save("05_krea_raw", ["9835:9813", 0])
        save("06_color", ["9835:9814", 0])

    return connected(wf, labels, add("DiagnosticVAEReport", vae=vae, run_id=folder)[0])


def connected(wf, labels, extra):
    # Submit only nodes connected to our outputs. In particular, exclude original SaveImage.
    live = {}

    def visit(key):
        if key in live:
            return
        live[key] = wf[key]
        for v in wf[key]["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                visit(v[0])

    visit(extra)
    for key in labels:
        visit(key)
    return live, labels


def run(source, job, queue, history, root, transfer=None, store=None):
    if job.get("vae_precision") != "all":
        return single(source, job, queue, history, root, transfer, store)
    if job["diagnostic"] != "vae" or job.get("crop") is not None:
        raise ValueError("all only supports vae without inline crops")
    runs = {}
    for precision in ("default", "fp32", "bf16", "fp16"):
        result = single(source, dict(job, vae_precision=precision), queue, history, root)
        runs[precision] = result
        if result["status"] != "success":
            return dict(status=result["status"], stopped_at=precision, runs=runs)
    return dict(status="success", runs=runs)


def single(source, job, queue, history, root, transfer=None, store=None):
    folder = transfer or "diag_" + uuid.uuid4().hex
    directory = Path(root).resolve() / folder
    wf, labels = graph(source, job, folder)
    roi = job.get("crop")
    if roi is not None:
        if (not isinstance(roi, list) or len(roi) != 4 or
                any(type(x) not in (int, float) for x in roi) or
                not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
            raise ValueError("crop must be normalized [left, top, right, bottom]")
    start = time.monotonic()
    try:
        store = (store or PrivateStore(folder)) if job.get("save_private") else None
    except StorageError as exc:
        return dict(status="error", message=str(exc))
    try:
        pid = queue(wf)["prompt_id"]
    except Exception:
        return dict(status="error", message="Queue rejected diagnostic workflow")
    while time.monotonic() - start < 1500:
        item = history(pid).get(pid)
        if item is None:
            time.sleep(1)
            continue
        try:
            if item.get("status", {}).get("status_str") != "success":
                messages = item.get("status", {}).get("messages", [])
                failed = [msg[1].get("node_id") for msg in messages if msg[0] == "execution_error"]
                return dict(status="error", prompt_id=pid, message="ComfyUI execution failed",
                            failed_node=wf.get(str(failed[-1]), {}).get("class_type") if failed else None)
            graph_seconds = round(time.monotonic() - start, 2)
            report_id = next((k for k,v in wf.items() if v["class_type"] == "DiagnosticVAEReport"), None)
            runtime = json.loads(item["outputs"][report_id]["precision_report"][0]) if report_id else {}
            precision = job.get("vae_precision", "default")
            expected = {"fp32": "torch.float32", "fp16": "torch.float16", "bf16": "torch.bfloat16"}
            if precision in expected and runtime["vae_dtype"] != expected[precision]:
                return dict(status="error", message="Precision mismatch", runtime=runtime)
            result = {}
            for key, name in labels.items():
                files = item["outputs"][key]["images"]
                if len(files) != 1:
                    raise ValueError("Expected a single selected frame")
                path = (directory / files[0]["filename"]).resolve()
                if path.parent != directory:
                    raise ValueError("Invalid diagnostic output")
                with Image.open(path) as im:
                    if job.get("_candidate"):
                        result[name] = dict(width=im.width, height=im.height)
                    else:
                        result[name] = measure(im)
                    if store:
                        result[name]["key"] = store.image(name, im)
                    if roi:
                        box = [round(v * s) for v, s in zip(roi, im.size * 2)]
                        if box[2] <= box[0] or box[3] <= box[1]:
                            raise ValueError("Empty crop")
                        crop = im.crop(box).convert("RGB")
                        crop.thumbnail((384, 384))
                        crop.info.clear()
                        buf = io.BytesIO()
                        crop.save(buf, format="PNG")
                        result[name]["crop_png_base64"] = base64.b64encode(buf.getvalue()).decode()
            kseed = wf["9791"]["inputs"]["seed"] if "9791" in wf else None
            response = dict(status="success", prompt_id=pid, stages=result,
                            diagnostic=job["diagnostic"], pattern=job.get("pattern"),
                            vae_precision=precision, runtime=runtime,
                            seed=wf["9640"]["inputs"]["seed"] if "9640" in wf else kseed,
                            krea_seed=kseed, graph_and_preflight_seconds=graph_seconds,
                            elapsed_seconds=round(time.monotonic() - start, 2))
            if job["diagnostic"] == "draft":
                from drafts import export_state
                from h3_state import state_path
                key = next(k for k,v in wf.items() if v["class_type"] == "H3DraftSave")
                frame = int(item["outputs"][key]["frame_index"][0])
                response.update(export_state(job, getattr(store, "state", store), state_path(folder), frame, folder))
            if job["diagnostic"] == "final_minimax":
                response.update(draft_id=job["draft_id"], frame_index=job["selected_frame"])
            if store and not job.get("_candidate"):
                response["manifest_key"] = store.manifest(response)
            return response
        except StorageError as exc:
            return dict(status="error", message=str(exc), prefix=store.prefix)
        except (KeyError, OSError, IndexError, json.JSONDecodeError):
            return dict(status="error", message="Missing stage or precision report", prompt_id=pid)
        finally:
            if directory.is_dir() and not directory.is_symlink():
                shutil.rmtree(directory)
    return {"status": "timeout", "prompt_id": pid, "message": "Check worker for pending outputs"}
