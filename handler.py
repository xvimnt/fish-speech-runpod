import base64
import io
import os
import traceback

import runpod
import soundfile as sf
import torch

os.chdir("/app/fish-speech")

from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
from fish_speech.models.vqgan.inference import load_model as load_decoder_model
from fish_speech.utils.schema import ServeTTSRequest

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PRECISION = torch.half if DEVICE == "cuda" else torch.float32
SUPPORTED_LANGS = ("es", "en", "fr")

print(f"[fish-speech-runpod] Booting on device={DEVICE}, precision={PRECISION}")

llama_queue = launch_thread_safe_queue(
    checkpoint_path="checkpoints/fish-speech-1.5",
    device=DEVICE,
    precision=PRECISION,
    compile=False,
)

decoder_model = load_decoder_model(
    config_name="firefly_gan_vq",
    checkpoint_path="checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth",
    device=DEVICE,
)

engine = TTSInferenceEngine(
    llama_queue=llama_queue,
    decoder_model=decoder_model,
    precision=PRECISION,
    compile=False,
)

# Pre-encode and cache VQ speaker tokens for es/en/fr at worker startup
for lang in SUPPORTED_LANGS:
    engine.load_by_id(lang, "on")
    print(f"[fish-speech-runpod] Cached speaker reference: {lang}")


def handler(job):
    try:
        inp = job.get("input") or {}
        if inp.get("warmup"):
            return {"status": "warm"}

        text = str(inp.get("text") or "").strip()
        if not text:
            return {"error": "Missing non-empty 'text' in input"}

        lang = str(inp.get("language") or "es").strip().lower()
        if lang not in SUPPORTED_LANGS:
            lang = "es"

        req = ServeTTSRequest(
            text=text,
            reference_id=lang,
            use_memory_cache="on",
            chunk_length=200,
            max_new_tokens=1024,
            top_p=0.7,
            repetition_penalty=1.2,
            temperature=0.7,
            format="wav",
            streaming=False,
        )

        final_audio = None
        last_error = None
        for result in engine.inference(req):
            if result.code == "final" and result.audio is not None:
                final_audio = result.audio
            elif result.code == "error" and result.error is not None:
                last_error = result.error

        if final_audio is None:
            return {"error": str(last_error or "No audio generated")}

        sample_rate, audio_np = final_audio
        buf = io.BytesIO()
        sf.write(buf, audio_np, int(sample_rate), format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()

        return {
            "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
            "content_type": "audio/wav",
            "sample_rate": int(sample_rate),
            "language": lang,
        }
    except Exception as exc:
        traceback.print_exc()
        return {"error": str(exc)}


runpod.serverless.start({"handler": handler})
