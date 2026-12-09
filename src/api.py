import threading
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from schemas.api_schema import GenerateQuestion, GenerateResponse
from src.api_functions import generate_question, generate_tts, generate_response

app = FastAPI(title="Mocko API")
gpu_lock = threading.Lock()


def _get_models(request: Request):
    state = request.app.state
    if not (
        getattr(state, "tokenizer", None)
        and getattr(state, "llm_model", None)
        and getattr(state, "tts_model", None)
    ):
        raise HTTPException(status_code=503, detail="Models are not loaded yet.")
    return state.tokenizer, state.llm_model, state.tts_model


@app.get("/health")
def health(request: Request) -> dict[str, bool]:
    state = request.app.state
    return {
        "llm_loaded": getattr(state, "llm_model", None) is not None
        and getattr(state, "tokenizer", None) is not None,
        "tts_loaded": getattr(state, "tts_model", None) is not None,
    }


@app.post("/question")
def generate_interview_question(request: Request, payload: GenerateQuestion):
    tokenizer, llm_model, tts_model = _get_models(request)

    with gpu_lock:
        question = generate_question(
            tokenizer=tokenizer,
            llm_model=llm_model,
            job=payload.job,
        )
        audio_b64, sample_rate = generate_tts(
            tts_model=tts_model,
            text=question,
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
    tokenizer, llm_model, tts_model = _get_models(request)

    with gpu_lock:
        llm_response = generate_response(
            tokenizer=tokenizer,
            llm_model=llm_model,
            question=payload.question,
            user_response=payload.user_response,
            job=payload.job,
        )
        audio_b64, sample_rate = generate_tts(
            tts_model=tts_model,
            text=llm_response,
        )

    return JSONResponse(
        content={
            "text": llm_response,
            "sample_rate": sample_rate,
            "audio_wav_base64": audio_b64,
        }
    )