"""Diagnostic endpoint only. Stage PNGs are temporary and never sent to S3."""
import base64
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
    if mode not in ("vae", "krea", "stages"):
        raise ValueError("Invalid diagnostic mode")
    refs = job.get("image_urls", [])
    if not isinstance(refs, list) or len(refs) > 9 or any(
            not isinstance(u, str) or not u.startswith("https://storage.yandexcloud.net/")
            for u in refs):
        raise ValueError("Use a list of up to nine Yandex Object Storage HTTPS URLs")
    if mode != "stages" and len(refs) != 1:
        raise ValueError("Supply exactly one source PNG")
    if mode != "vae" and job.get("enable_krea_refiner", True) is not True:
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

    if mode == "stages":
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
        pixels = ["4", 0]
        for key, field in (("9812", "image"), ("9819", "source_image"), ("9818", "image")):
            wf["9835:" + key]["inputs"][field] = pixels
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

    # Submit only nodes connected to our outputs. In particular, exclude original SaveImage.
    live = {}

    def visit(key):
        if key in live:
            return
        live[key] = wf[key]
        for v in wf[key]["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                visit(v[0])

    for key in labels:
        visit(key)
    return live, labels


def run(source, job, queue, history, root):
    folder = "diag_" + uuid.uuid4().hex
    directory = Path(root).resolve() / folder
    wf, labels = graph(source, job, folder)
    roi = job.get("crop")
    if roi is not None:
        if (not isinstance(roi, list) or len(roi) != 4 or
                any(type(x) not in (int, float) for x in roi) or
                not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
            raise ValueError("crop must be normalized [left, top, right, bottom]")
    start = time.monotonic()
    pid = queue(wf)["prompt_id"]
    while time.monotonic() - start < 1500:
        item = history(pid).get(pid)
        if item is None:
            time.sleep(1)
            continue
        try:
            if item.get("status", {}).get("status_str") != "success":
                return {"status": "error", "prompt_id": pid, "message": "ComfyUI execution failed"}
            result = {}
            for key, name in labels.items():
                files = item["outputs"][key]["images"]
                if len(files) != 1:
                    raise ValueError("Expected a single selected frame")
                path = (directory / files[0]["filename"]).resolve()
                if path.parent != directory:
                    raise ValueError("Invalid diagnostic output")
                with Image.open(path) as im:
                    result[name] = measure(im)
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
            return {"status": "success", "prompt_id": pid, "stages": result,
                    "seed": wf["9640"]["inputs"]["seed"] if "9640" in wf else None,
                    "elapsed_seconds": round(time.monotonic() - start, 2)}
        finally:
            if directory.is_dir() and not directory.is_symlink():
                shutil.rmtree(directory)
    return {"status": "timeout", "prompt_id": pid, "message": "Check worker for pending outputs"}
