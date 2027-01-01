#!/bin/bash

echo "=== Setting up models directory ==="

if [ -d "/runpod-volume/ComfyUI/models" ]; then
    echo "Found models in /runpod-volume/ComfyUI/models. Creating symlink..."
    rm -rf /workspace/ComfyUI/models
    ln -s /runpod-volume/ComfyUI/models /workspace/ComfyUI/models
elif [ -d "/runpod-volume/models" ]; then
    echo "Found models in /runpod-volume/models. Creating symlink..."
    rm -rf /workspace/ComfyUI/models
    ln -s /runpod-volume/models /workspace/ComfyUI/models
else
    echo "WARNING: Models directory not found in /runpod-volume!"
fi

echo "Models linked status:"
ls -la /workspace/ComfyUI/models || true

# Автоопределение архитектуры GPU (sm89 для L40/L40S/6000 Ada, sm90 для H100)
GPU_ARCH=$(python3 -c 'import torch; c=torch.cuda.get_device_capability(); print(f"{c[0]}.{c[1]}")' 2>/dev/null || echo "8.9")
GPU_SM=$(echo "$GPU_ARCH" | tr -d '.')

export TORCH_CUDA_ARCH_LIST="8.9;9.0"
export CUDA_ARCH="$GPU_SM"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

python3 -c "
path = '/workspace/ComfyUI/custom_nodes/ComfyUI-KJNodes/nodes/ltxv_nodes.py'
try:
    with open(path, 'r', encoding='utf-8') as f:
        code = f.read()
    code = code.replace('if _cuda_archs is None:', 'if False:')
    code = code.replace('_cuda_archs[0]', '\"sm${GPU_SM}\"')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(code)
    print('Successfully patched Kijai SageAttention for sm${GPU_SM}!')
except Exception as e:
    print(f'Patch warning: {e}')
" || true

# 3. Патч для Krea 2 Refiner (MXFP8) и безопасный запуск SageAttention
python3 -c '
ops_path = "/workspace/ComfyUI/comfy/ops.py"
try:
    with open(ops_path, "r", encoding="utf-8") as f:
        code = f.read()
    if "torch.float8_e8m0fnu" in code:
        code = code.replace("torch.float8_e8m0fnu", "getattr(torch, \"float8_e8m0fnu\", torch.uint8)")
    with open(ops_path, "w", encoding="utf-8") as f:
        f.write(code)
    print("Successfully patched comfy/ops.py!")
except Exception as e:
    print(f"Ops patch warning: {e}")

float_path = "/workspace/ComfyUI/comfy/float.py"
try:
    with open(float_path, "r", encoding="utf-8") as f:
        code = f.read()
    if "torch.float8_e8m0fnu" in code:
        code = code.replace("torch.float8_e8m0fnu", "getattr(torch, \"float8_e8m0fnu\", torch.uint8)")
    with open(float_path, "w", encoding="utf-8") as f:
        f.write(code)
    print("Successfully patched comfy/float.py!")
except Exception as e:
    print(f"Float patch warning: {e}")

kitchen_sage = "/usr/local/lib/python3.11/dist-packages/comfy_kitchen/sage_attention.py"
try:
    with open(kitchen_sage, "r", encoding="utf-8") as f:
        code = f.read()

    attn_override = (
        "def int8_attention(query, key, value, *args, **kwargs):\n"
        "    import torch.nn.functional as F\n"
        "    return F.scaled_dot_product_attention(query, key, value)\n\n"
        "def _orig_int8_attention("
    )

    if "def int8_attention(" in code and "_orig_int8_attention" not in code:
        code = code.replace("def int8_attention(", attn_override)
        print("Successfully bypassed int8_attention to PyTorch SDPA in start.sh!")

    with open(kitchen_sage, "w", encoding="utf-8") as f:
        f.write(code)
except Exception as e:
    print(f"Kitchen Sage patch warning: {e}")

site_path = "/usr/local/lib/python3.11/dist-packages/sitecustomize.py"
try:
    with open(site_path, "w", encoding="utf-8") as f:
        f.write("import torch\nif not hasattr(torch, \"float8_e8m0fnu\"):\n    torch.float8_e8m0fnu = torch.uint8\n")
    print("Successfully created sitecustomize.py for PyTorch MXFP8!")
except Exception as e:
    print(f"Sitecustomize warning: {e}")

mp_path = "/workspace/ComfyUI/comfy/model_patcher.py"
try:
    with open(mp_path, "r", encoding="utf-8") as f:
        code = f.read()
    
    target = "class ModelPatcherDynamic(ModelPatcher):"
    replacement = (
        "class ModelPatcherDynamic(ModelPatcher):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__(*args, **kwargs)\n"
        "        m_str = str(getattr(self, \"model\", \"\")) + str(type(getattr(self, \"model\", \"\")))\n"
        "        if \"Krea\" in m_str or \"Flux\" in m_str:\n"
        "            self.is_dynamic = lambda: False\n"
    )
    
    weight_patch_override = (
        "    def patch_weight_to_device(self, weight, device=None, inplace_update=False):\n"
        "        if weight.dtype == torch.uint8:\n"
        "            weight = weight.to(torch.bfloat16)\n"
        "        return super().patch_weight_to_device(weight, device, inplace_update)\n"
    )
    
    if target in code and "self.is_dynamic = lambda: False" not in code:
        code = code.replace(target, replacement, 1)
    
    if "def patch_weight_to_device(" not in code:
        code = code.replace("class ModelPatcher:", "class ModelPatcher:\n" + weight_patch_override, 1)
        
    with open(mp_path, "w", encoding="utf-8") as f:
        f.write(code)
    print("Successfully patched model_patcher for MXFP8 precision!")
except Exception as e:
    print(f"MP patch warning: {e}")
' || true

# 4. Запуск ComfyUI в фоне (БЕЗ --novram, все модели остаются в 80GB VRAM H100)
cd /workspace/ComfyUI
python -u main.py --disable-metadata --listen 127.0.0.1 --port 8188 > /workspace/comfyui.log 2>&1 &
COMFY_PID=$!

echo "Waiting for ComfyUI and custom nodes to initialize (PID: $COMFY_PID)..."
while true; do
    if ! kill -0 $COMFY_PID 2>/dev/null; then
        echo "=========================================="
        echo "ERROR: ComfyUI crashed! Dumping log:"
        echo "=========================================="
        cat /workspace/comfyui.log
        echo "=========================================="
        sleep 60
        exit 1
    fi

    STATUS=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:8188/object_info/easy%20seed")
    if [ "$STATUS" -eq 200 ]; then
        echo "ComfyUI and ComfyUI-Easy-Use are fully loaded and ready on H100!"
        break
    fi
    sleep 2
done

# Выводим в консоль предупреждения и ошибки импорта кастомных нод
echo "=== Checking ComfyUI log for custom node errors ==="
grep -iE "error|failed|cannot import|traceback" /workspace/comfyui.log || echo "No critical import errors found."
echo "==================================================="

# 5. Запуск RunPod Serverless Handler
python -u rp_handler.py
