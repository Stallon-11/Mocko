import base64
import io
from contextlib import asynccontextmanager

import soundfile as sf
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from src.config import ServerConfig
from src.qwen3_tts import generate_voice, get_tts_model


class SynthesizeRequest(BaseModel):
    text: str
    instruct: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = ServerConfig()
    app.state.tts_model = get_tts_model(
        model_id=config.tts_model_id,
        device=config.tts_device,
    )
    yield


app = FastAPI(title="Mocko TTS Worker", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, bool]:
    return {"tts_loaded": getattr(app.state, "tts_model", None) is not None}


@app.post("/synthesize")
def synthesize(payload: SynthesizeRequest) -> dict:
    wav, sampling_rate = generate_voice(
        model=app.state.tts_model,
        text=payload.text,
        instruct=payload.instruct,
    )
    buf = io.BytesIO()
    sf.write(buf, wav, sampling_rate, format="WAV")
    audio_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "audio_wav_base64": audio_b64,
        "sample_rate": int(sampling_rate),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001, reload=False)