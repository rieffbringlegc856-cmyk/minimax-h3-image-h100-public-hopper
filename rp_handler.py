import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import runpod
import torch

try:
    import comfy_kitchen
    import torch.nn.functional as F
    comfy_kitchen.int8_attention = lambda q, k, v, *a, **kw: F.scaled_dot_product_attention(q, k, v)
except Exception:
    pass

# Полифил для форматов квантования MXFP8 (Krea 2 Refiner)
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = torch.uint8

# Принудительный подъем точности для Krea 2 Refiner, чтобы убрать эффект "пластиковой" кожи
import comfy.model_patcher
_orig_patch_weight = comfy.model_patcher.ModelPatcher.patch_weight_to_device

def _patched_weight_to_device(self, weight, device=None, inplace_update=False):
    # Если модель относится к Krea 2 и использует эмулированный/усеченный тип, переводим в bfloat16
    m_str = str(getattr(self, "model", "")) + str(type(getattr(self, "model", "")))
    if "Krea" in m_str and weight.dtype in [torch.uint8, torch.int8]:
        weight = weight.to(torch.bfloat16)
    return _orig_patch_weight(self, weight, device=device, inplace_update=inplace_update)

comfy.model_patcher.ModelPatcher.patch_weight_to_device = _patched_weight_to_device

COMFY_URL = "http://127.0.0.1:8188"
LOG_PATH = "/workspace/comfyui.log"
COMFY_OUTPUT_DIR = "/workspace/ComfyUI/output"

def ensure_comfyui_ready():
    print("=== [INIT] Checking models symlink ===", flush=True)
    if os.path.exists("/runpod-volume/ComfyUI/models"):
        os.system("rm -rf /workspace/ComfyUI/models && ln -s /runpod-volume/ComfyUI/models /workspace/ComfyUI/models")
    elif os.path.exists("/runpod-volume/models"):
        os.system("rm -rf /workspace/ComfyUI/models && ln -s /runpod-volume/models /workspace/ComfyUI/models")

    major, minor = torch.cuda.get_device_capability() if torch.cuda.is_available() else (8, 9)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9;9.0"
    os.environ["CUDA_ARCH"] = f"{major}{minor}"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    try:
        req = urllib.request.Request(f"{COMFY_URL}/object_info/easy%20seed")
        with urllib.request.urlopen(req, timeout=2) as resp:
            if resp.status == 200:
                print("=== [INIT] ComfyUI already running! ===", flush=True)
                return
    except Exception:
        pass

    print("=== [INIT] Starting ComfyUI process in background (Fast H100 VRAM mode)... ===", flush=True)
    log_file = open(LOG_PATH, "w", encoding="utf-8")
    proc = subprocess.Popen(
        ["python", "-u", "main.py", "--disable-metadata", "--listen", "127.0.0.1", "--port", "8188"],
        cwd="/workspace/ComfyUI",
        stdout=log_file,
        stderr=subprocess.STDOUT
    )

    for _ in range(150):
        if proc.poll() is not None:
            if os.path.exists(LOG_PATH):
                with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
                    print(f.read()[-3000:], flush=True)
            raise RuntimeError("ComfyUI crashed on startup")

        try:
            req = urllib.request.Request(f"{COMFY_URL}/object_info/easy%20seed")
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    print("=== [INIT] ComfyUI is fully ready! ===", flush=True)
                    return
        except Exception:
            pass
        time.sleep(2)

    raise TimeoutError("ComfyUI startup timed out")

def queue_prompt(prompt_workflow):
    p = {"prompt": prompt_workflow}
    data = json.dumps(p).encode('utf-8')
    req = urllib.request.Request(
        f"{COMFY_URL}/prompt", 
        data=data, 
        headers={'Content-Type': 'application/json'}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        error_body = e.read().decode('utf-8', errors='replace')
        print("=== COMFYUI REJECTED WORKFLOW (400) ===", flush=True)
        raise RuntimeError("ComfyUI rejected diagnostic workflow") from None

def get_history(prompt_id):
    try:
        with urllib.request.urlopen(f"{COMFY_URL}/history/{prompt_id}", timeout=10) as response:
            return json.loads(response.read().decode('utf-8'))
    except Exception:
        return {}

def handler(event):
    job_input = event.get("input", {})
    from h3_state import state_path
    from drafts import restore_job
    from private_store import PrivateStore, StorageError
    import uuid
    job_input = dict(job_input)
    job_input.pop("selected_frame", None)
    mode = job_input.get("diagnostic", job_input.get("mode"))
    if mode == "final_krea":
        mode = "krea"
    job_input["diagnostic"] = mode
    transfer = "diag_" + uuid.uuid4().hex
    path = state_path(transfer)
    store = None
    try:
        if mode in ("draft", "final_minimax") or "source_key" in job_input:
            job_input["save_private"] = True
            store = PrivateStore(transfer)
            if "source_key" in job_input:
                if mode != "krea" or job_input.get("image_urls"):
                    raise ValueError("source_key requires krea without image_urls")
                path.with_suffix(".png").write_bytes(store.png(job_input["source_key"]))
            if mode == "final_minimax":
                job_input = restore_job(job_input, store, path)
            if mode == "draft":
                job_input.setdefault("seed", time.time_ns() % (2**53))
                if not 1 <= int(job_input.get("steps",job_input.get("first_pass_steps",10))) <= 50:
                    raise ValueError("Invalid draft steps")
        return execute_job(job_input, transfer, store)
    except StorageError as exc:
        return dict(status="error", message=str(exc))
    finally:
        path.unlink(missing_ok=True)
        path.with_suffix(".png").unlink(missing_ok=True)


def execute_job(job_input, transfer, store):
    if job_input.get("diagnostic") not in ("vae", "stages", "krea", "draft", "final_minimax"):
        return {"status": "error", "message": "Specify diagnostic: vae, stages, krea, draft or final_minimax"}
    
    with open("image_api_ready.json", "r", encoding="utf-8") as f:
        wf = json.load(f)

    for node_id, node_data in wf.items():
        if "inputs" in node_data:
            for k, v in node_data["inputs"].items():
                if isinstance(v, str) and "\\" in v:
                    node_data["inputs"][k] = v.replace("\\", "/")

    # Параметры задачи
    prompt_text = job_input.get("prompt", "masterpiece, highly detailed")
    seed = int(job_input.get("seed", time.time()))
    aspect_ratio = job_input.get("aspect_ratio", "16:9 (Widescreen)")
    megapixels = float(job_input.get("megapixels", 4.0))
    sampler_name = job_input.get("sampler_name", "euler")
    scheduler = job_input.get("scheduler", "simple")
    ref_fidelity = float(job_input.get("ref_identity_strength", job_input.get("ref_fidelity", 0.9)))
    
    first_pass_steps = int(job_input.get("steps", job_input.get("first_pass_steps", 10)))
    second_pass_details = int(job_input.get("second_pass_details", 20))
    second_pass_steps = int(job_input.get("second_pass_steps", 4))
    
    enable_krea = bool(job_input.get("enable_krea_refiner", True))
    krea_details = int(job_input.get("krea_refiner_details", 24))
    krea_steps = int(job_input.get("krea_refiner_steps", 4))
    krea_seed = int(job_input.get("krea_seed", seed))
    krea_scale_by = float(job_input.get("krea_scale_by", 1.0))
    krea_color_match = float(job_input.get("krea_color_match", 0.3))
    krea_keep_likeness = bool(job_input.get("krea_keep_likeness", False))
    
    # Считываем параметр "LoRA сходства" с фронтенда (любой из возможных ключей)
    raw_krea_lora = job_input.get("krea_lora_strength", 
                    job_input.get("krea_identity_strength", 
                    job_input.get("krea_lora", 
                    job_input.get("lora_likeness", 0.9))))
    krea_lora_strength = float(raw_krea_lora)

    user_id = str(job_input.get("user_id", "1")).strip()
    image_urls = job_input.get("image_urls", [])

    # 1. Промпты
    if "1" in wf and "inputs" in wf["1"]:
        wf["1"]["inputs"]["prompt"] = prompt_text
    if "2" in wf and "inputs" in wf["2"]:
        wf["2"]["inputs"]["edit_instruction"] = prompt_text
    if "9835:9821" in wf and "inputs" in wf["9835:9821"]:
        wf["9835:9821"]["inputs"]["text"] = prompt_text
    if "9835:9818" in wf and "inputs" in wf["9835:9818"]:
        wf["9835:9818"]["inputs"]["prompt"] = prompt_text

    # 2. Сила идентичности референсов
    if "9649" in wf and "inputs" in wf["9649"]:
        wf["9649"]["inputs"]["Xf"] = ref_fidelity
    if "2" in wf and "inputs" in wf["2"]:
        wf["2"]["inputs"]["source_fidelity"] = ref_fidelity

    # 3. Разрешение и соотношение сторон
    aspect_map = {
        "16:9": "16:9 (Widescreen)",
        "9:16": "9:16 (Portrait Widescreen)",
        "1:1": "1:1 (Square)",
        "2:3": "2:3 (Portrait Photo)",
        "3:2": "3:2 (Photo)",
        "4:3": "4:3 (Standard)",
        "3:4": "3:4 (Portrait Standard)",
        "21:9": "21:9 (Ultrawide)"
    }
    clean_ratio = str(aspect_ratio).split()[0] if aspect_ratio else "16:9"
    final_aspect = aspect_map.get(clean_ratio, "16:9 (Widescreen)")

    if "9664:9663" in wf and "inputs" in wf["9664:9663"]:
        wf["9664:9663"]["inputs"]["aspect_ratio"] = final_aspect
        wf["9664:9663"]["inputs"]["megapixels"] = megapixels

    # 4. Семплер и шедулер MiniMax
    if "9658:9360" in wf and "inputs" in wf["9658:9360"]:
        wf["9658:9360"]["inputs"]["sampler_name"] = sampler_name
    if "9658:9361" in wf and "inputs" in wf["9658:9361"]:
        wf["9658:9361"]["inputs"]["scheduler"] = scheduler
    if "9658:9363" in wf and "inputs" in wf["9658:9363"]:
        wf["9658:9363"]["inputs"]["item_0"] = sampler_name
        wf["9658:9363"]["inputs"]["item_1"] = scheduler

    # 5. Шаги первого и второго проходов
    if "9671" in wf and "inputs" in wf["9671"]:
        wf["9671"]["inputs"]["Xi"] = first_pass_steps
        wf["9671"]["inputs"]["Xf"] = first_pass_steps
    if "9669" in wf and "inputs" in wf["9669"]:
        wf["9669"]["inputs"]["Xi"] = second_pass_details
        wf["9669"]["inputs"]["Xf"] = second_pass_details
    if "9670" in wf and "inputs" in wf["9670"]:
        wf["9670"]["inputs"]["Xi"] = second_pass_steps
        wf["9670"]["inputs"]["Xf"] = second_pass_steps

    # 6. Сиды
    if "9640" in wf and "inputs" in wf["9640"]:
        wf["9640"]["inputs"]["seed"] = seed
    if "9639" in wf and "inputs" in wf["9639"]:
        wf["9639"]["inputs"]["seed"] = seed
    if "9791" in wf and "inputs" in wf["9791"]:
        wf["9791"]["inputs"]["seed"] = krea_seed

    # 7. Параметры Krea Refiner
    if "9762" in wf and "inputs" in wf["9762"]:
        wf["9762"]["inputs"]["Xi"] = krea_details
        wf["9762"]["inputs"]["Xf"] = krea_details
    if "9763" in wf and "inputs" in wf["9763"]:
        wf["9763"]["inputs"]["Xi"] = krea_steps
        wf["9763"]["inputs"]["Xf"] = krea_steps

    if "9835:9812" in wf and "inputs" in wf["9835:9812"]:
        wf["9835:9812"]["inputs"]["scale_by"] = krea_scale_by

    if "9835:9814" in wf and "inputs" in wf["9835:9814"]:
        wf["9835:9814"]["inputs"]["strength"] = krea_color_match
    if "9835:9848" in wf and "inputs" in wf["9835:9848"]:
        wf["9835:9848"]["inputs"]["switch"] = krea_keep_likeness
    if "9835:9849" in wf and "inputs" in wf["9835:9849"]:
        wf["9835:9849"]["inputs"]["switch"] = krea_keep_likeness

    # Переключатель выхода: Krea 2 или чистый MiniMax
    if not enable_krea and "8" in wf and "inputs" in wf["8"]:
        wf["8"]["inputs"]["images"] = ["9644", 0]

    # 8. Ссылки на референсы
    if "3" in wf and "inputs" in wf["3"]:
        wf["3"]["inputs"]["image_urls"] = json.dumps(image_urls) if isinstance(image_urls, list) else image_urls

    # 9. Цепочка LoRA для MiniMax H3
    minimax_loras = job_input.get("loras", [])
    DUMMY_LORA = "cinematic_fantasy.safetensors"

    for slot_idx in range(1, 5):
        slot_node_id = f"9657:{slot_idx}"
        if slot_node_id in wf and "inputs" in wf[slot_node_id]:
            if slot_idx <= len(minimax_loras):
                lora_item = minimax_loras[slot_idx - 1]
                lora_name = str(lora_item.get("name") or lora_item.get("file") or "").strip()
                if lora_name and not lora_name.endswith(".safetensors"):
                    lora_name += ".safetensors"
                strength = float(lora_item.get("strength", 0.8))

                wf[slot_node_id]["inputs"]["lora_name"] = lora_name
                wf[slot_node_id]["inputs"]["strength_model"] = strength
            else:
                wf[slot_node_id]["inputs"]["lora_name"] = DUMMY_LORA
                wf[slot_node_id]["inputs"]["strength_model"] = 0.0

    # 10. LoRA для Krea 2 (Параметр "LoRA сходства")
    krea_loras = job_input.get("krea_loras", [])
    if "9787" in wf and "inputs" in wf["9787"]:
        if krea_loras:
            for idx, lora_item in enumerate(krea_loras, start=1):
                lora_name = str(lora_item.get("name") or lora_item.get("file") or "").strip()
                if not lora_name:
                    continue
                if not lora_name.endswith(".safetensors"):
                    lora_name += ".safetensors"
                strength = float(lora_item.get("strength", 0.9))
                wf["9787"]["inputs"][f"lora_{idx}"] = {
                    "on": True,
                    "lora": lora_name,
                    "strength": strength
                }
        else:
            # Активируем базовую LoRA сходства Krea 2 со значением с сайта
            is_active = enable_krea and (krea_lora_strength > 0.0)
            wf["9787"]["inputs"]["lora_1"] = {
                "on": is_active,
                "lora": "Krea2/krea2_identity_edit_v1_2.safetensors",
                "strength": krea_lora_strength
            }

    # 11. Настройка внимания и бэкендов
    if "9598:9121" in wf and "inputs" in wf["9598:9121"]:
        wf["9598:9121"]["inputs"]["sage_attention"] = "auto"

    if "9598:9712" in wf and "inputs" in wf["9598:9712"]:
        wf["9598:9712"]["inputs"]["attention"] = "original"

    if "9749:164" in wf and "inputs" in wf["9749:164"]:
        wf["9749:164"]["inputs"]["sage_attention"] = "disabled"

    if job_input["diagnostic"] in ("krea", "stages"):
        for key, field in (("9821", "text"), ("9818", "prompt")):
            wf["9835:"+key]["inputs"][field] = job_input.get("krea_prompt", prompt_text)
        noise = job_input.get("krea_add_noise", False)
        if type(noise) is not bool:
            raise ValueError("krea_add_noise must be boolean")
        wf["9835:9823"]["inputs"]["add_noise"] = "enable" if noise else "disable"
    from diagnostics import run
    return run(wf, job_input, queue_prompt, get_history, COMFY_OUTPUT_DIR, transfer, store)


if __name__ == "__main__":
    ensure_comfyui_ready()
    runpod.serverless.start({"handler": handler})
