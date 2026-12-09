import threading
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from schemas.api_schema import GenerateQuestion, GenerateResponse
from src.api_functions import TTS_WORKER_URL, generate_question, generate_response, generate_tts

app = FastAPI(title="Mocko API")
gpu_lock = threading.Lock()


def _get_runtime(request: Request):
    state = request.app.state
    if not (getattr(state, "tokenizer", None) and getattr(state, "llm_model", None)):
        raise HTTPException(status_code=503, detail="LLM is not loaded yet.")
    tts_url = getattr(state, "tts_worker_url", TTS_WORKER_URL)
    return state.tokenizer, state.llm_model, tts_url


@app.get("/health")
def health(request: Request) -> dict[str, bool]:
    state = request.app.state
    tts_url = getattr(state, "tts_worker_url", TTS_WORKER_URL)
    tts_loaded = False
    try:
        r = requests.get(f"{tts_url}/health", timeout=2)
        tts_loaded = r.ok and r.json().get("tts_loaded", False)
    except requests.RequestException:
        tts_loaded = False

    return {
        "llm_loaded": getattr(state, "llm_model", None) is not None
        and getattr(state, "tokenizer", None) is not None,
        "tts_loaded": tts_loaded,
    }


@app.post("/question")
def generate_interview_question(request: Request, payload: GenerateQuestion):
    tokenizer, llm_model, tts_url = _get_runtime(request)

    with gpu_lock:
        question = generate_question(
            tokenizer=tokenizer,
            llm_model=llm_model,
            job=payload.job,
        )
        audio_b64, sample_rate = generate_tts(
            text=question,
            tts_worker_url=tts_url,
        )

    return JSONResponse(
        content={
            "text": question,
            "sample_rate": sample_rate,
            "audio_wav_base64": audio_b64,
        }
    )


@app.post("/response")
def generate_interview_response(request: Request, payload: GenerateResponse):
    tokenizer, llm_model, tts_url = _get_runtime(request)

    with gpu_lock:
        llm_response = generate_response(
            tokenizer=tokenizer,
            llm_model=llm_model,
            question=payload.question,
            user_response=payload.user_response,
            job=payload.job,
        )
        audio_b64, sample_rate = generate_tts(
            text=llm_response,
            tts_worker_url=tts_url,
        )

    return JSONResponse(
        content={
            "text": llm_response,
            "sample_rate": sample_rate,
            "audio_wav_base64": audio_b64,
        }
    )