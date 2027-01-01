# Image API candidate
Only a trusted backend may submit RunPod jobs. Derive user_id from the authenticated session and overwrite any browser value. Never share RunPod or storage credentials. Authorize gallery access separately. Public buckets allow anonymous reads of anyone with the URL.

Use the diagnostics Network Volume and S3_ACCESS_KEY, S3_SECRET_KEY, DIAG_S3_BUCKET and optional DIAG_S3_PREFIX. Add IMAGE_S3_BUCKET for permanent PNGs. Credentials need read/write in both locations. Keep the seven-day expiry rule covering image-diagnostics/users/ in the private bucket. No automatic removal in the gallery. Check output.status even on COMPLETED.

Each example below is the input object inside a RunPod request.
- Draft: {"user_id":1,"mode":"draft","prompt":"Studio portrait"}
- Final: {"user_id":1,"mode":"final_minimax","draft_id":"<draft_id>"} uses saved recipe and seed. Override second_pass_steps and second_pass_details if needed.
- Full: {"user_id":1,"mode":"full","prompt":"Studio portrait","enable_krea_refiner":false} runs both passes and optionally Krea without storing latent state.
- Krea: {"user_id":1,"mode":"krea","source_key":"<key>","krea_keep_likeness":true} accepts own output PNG or instead image_urls with one Yandex Storage HTTPS image. Prior diagnostic IDs are isolated.

Defaults: first pass 10 steps, MiniMax and Krea 80 details / 4 steps, Krea add noise on, keep likeness off, color match 0. Supply krea_prompt to override the portrait preset. Results include key, url, width, height, seed, settings and elapsed_seconds. Draft expiry is Unix seconds. The returned URL is unsigned.

## Gallery numbering
The backend owns the UTC sequence per user, date and model label. Every mode writes users/user_<id>/output/<32 lowercase hex>.png and returns image_url and images[0].url alongside key and url. On saving the message the site runs archive_worker_result and reserves the final name in its database. Use the archived key for later Krea jobs because the temporary object is removed. Direct RunPod tests leave the UUID filename and do not consume a site number.
