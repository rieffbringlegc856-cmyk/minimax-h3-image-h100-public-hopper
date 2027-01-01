"""Single-operator diagnostic endpoint. Draft IDs are random capability identifiers."""
import hashlib
import json
import re
import time
from private_store import StorageError

FIELDS = ("prompt seed aspect_ratio megapixels steps first_pass_steps sampler_name scheduler "
          "ref_identity_strength ref_fidelity loras second_pass_steps second_pass_details").split()


def draft_key(store, draft_id):
    if not isinstance(draft_id, str) or not re.fullmatch("diag_[0-9a-f]{32}", draft_id):
        raise StorageError("Invalid draft_id")
    return store.base() + draft_id + "/"


def restore_job(job, store, path):
    base = draft_key(store, job.get("draft_id"))
    meta = json.loads(store.read(base+"draft.json", 1024*1024))
    if meta["schema"] != 3 or time.time() >= meta["expires_at"]:
        raise StorageError("Draft expired or incompatible")
    data = store.read(base+"state.safetensors", 512*1024**2)
    if hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise StorageError("Draft state checksum mismatch")
    path.write_bytes(data)
    recipe = {k:v for k,v in meta["recipe"].items() if k in FIELDS}
    for k in ("second_pass_steps","second_pass_details"):
        if k in job:
            recipe[k] = int(job[k])
    if not 1 <= recipe.get("second_pass_steps",4) <= recipe.get("second_pass_details",20) <= 100:
        raise ValueError("Require 1 <= second_pass_steps <= second_pass_details <= 100")
    return dict(recipe, expires_at=meta["expires_at"], diagnostic="final_minimax", draft_id=job["draft_id"],
                save_private=True, selected_frame=meta["frame"])


def export_state(job, store, path, frame, run_id):
    recipe = {k:job[k] for k in FIELDS if k in job}
    data = path.read_bytes()
    if len(data) > 512*1024**2:
        raise StorageError("Draft exceeds 512 MiB")
    expires = int(time.time()) + 7*86400
    meta = dict(schema=3, frame=frame, recipe=recipe, expires_at=expires,
                sha256=hashlib.sha256(data).hexdigest())
    store.put("state.safetensors", data, "application/octet-stream")
    store.put("draft.json", json.dumps(meta, allow_nan=False).encode(), "application/json")
    return dict(draft_id=run_id, frame_index=frame, state_bytes=len(data), expires_at=expires)
