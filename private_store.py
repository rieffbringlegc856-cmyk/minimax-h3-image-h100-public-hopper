"""Only server-side storage configuration. Never emit credentials or signed links."""
import io
import json
import os
import re
from urllib.parse import quote

ENDPOINT = "https://storage.yandexcloud.net"


class StorageError(Exception):
    pass


def connect():
    import boto3
    from botocore.config import Config
    return boto3.client("s3", endpoint_url=ENDPOINT, region_name="ru-central1",
                        aws_access_key_id=os.environ["S3_ACCESS_KEY"],
                        aws_secret_access_key=os.environ["S3_SECRET_KEY"],
                        config=Config(signature_version="s3v4", connect_timeout=5,
                                      read_timeout=25, retries={"max_attempts": 2},
                                      s3={"addressing_style": "path"}))


def anonymous_status(bucket, key):
    import requests
    with requests.Session() as session:
        session.trust_env = False
        with session.get(f"{ENDPOINT}/{bucket}/{quote(key)}", stream=True,
                         allow_redirects=False, timeout=10) as response:
            return response.status_code


class PrivateStore:
    def __init__(self, run_id):
        self.bucket = os.getenv("DIAG_S3_BUCKET", "").strip()
        prefix = os.getenv("DIAG_S3_PREFIX", "").strip().strip("/")
        if (not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", self.bucket)
                or not all(os.getenv(k) for k in ("S3_ACCESS_KEY", "S3_SECRET_KEY"))
                or (prefix and any(part in ("", ".", "..") for part in prefix.split("/")))):
            raise StorageError("Check DIAG_S3_BUCKET, DIAG_S3_PREFIX and S3 credentials")
        self.prefix = (prefix + "/" if prefix else "") + "image-diagnostics/" + run_id + "/"
        try:
            self.client = connect()
            # No user data before an anonymous read of this non-sensitive test object is denied.
            from PIL import Image
            probe = self.image("privacy-check", Image.new("RGB", (1, 1)))
            if anonymous_status(self.bucket, probe) != 403:
                raise StorageError("Cannot verify private access (expected anonymous HTTP 403)")
        except StorageError:
            raise
        except Exception:
            raise StorageError("Private storage preflight failed") from None

    def put(self, name, data, content_type):
        key = self.prefix + name
        try:
            self.client.put_object(Bucket=self.bucket, Key=key, Body=data,
                                   ContentType=content_type, CacheControl="private, no-store")
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            safe = code if code in ("NoSuchBucket", "AccessDenied", "InvalidAccessKeyId",
                                    "SignatureDoesNotMatch", "RequestTimeTooSkewed") else "upload failed"
            raise StorageError(f"{safe} at {name}") from None
        return key

    def image(self, name, image):
        rgb = image.convert("RGB")
        rgb.info.clear()
        buf = io.BytesIO()
        rgb.save(buf, "PNG")
        return self.put(name + ".png", buf.getvalue(), "image/png")

    def manifest(self, result):
        stages = {name: {k: v for k, v in stage.items() if k != "crop_png_base64"}
                  for name, stage in result["stages"].items()}
        return self.put("manifest.json", json.dumps(dict(result, stages=stages),
                        allow_nan=False, indent=2).encode(), "application/json")

    def read(self, key, limit):
        try:
            obj = self.client.get_object(Bucket=self.bucket, Key=key)
            stream = obj["Body"]
            try:
                data = stream.read(limit+1)
                if len(data) > limit:
                    raise StorageError("Object exceeds size limit")
                return data
            finally:
                stream.close()
        except StorageError:
            raise
        except Exception:
            raise StorageError("Object unavailable. Check key, expiry and GetObject permission") from None

    def base(self):
        return self.prefix.rsplit("/", 2)[0] + "/"

    def png(self, key):
        pattern = re.escape(self.base()) + r"diag_[0-9a-f]{32}/(?:01_first|02_upscaled|03_source|04_plain_vae|04_tiled_vae|05_krea_raw|06_color)\.png"
        if not isinstance(key, str) or not re.fullmatch(pattern, key):
            raise StorageError("Expected a diagnostic PNG key under the configured prefix")
        return self.read(key, 64*1024**2)
