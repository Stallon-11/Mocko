
# API
import uvicorn
from fastapi.responses import JSONResponse
from fastapi import FastAPI, HTTPException, Request

# LLM
# from src.mistral_3_3b import query_model
from schemas.api_schema import GenerateQuestion, GenerateResponse
from src.api_functions import generate_question, generate_tts, generate_response




app = FastAPI(title="Mocko API")

@app.get("/health")
def health(request: Request) -> dict[str, bool]:
    state = request.app.state
    return {
        "llm_loaded": hasattr(state, "model") and state.model is not None,
        "tts_loaded": hasattr(state, "tts_model") and state.tts_model is not None,
    }

@app.get("/question")
def generate_interview_question(request: Request, payload: GenerateQuestion):
    # Variables
    tokenizer = app.state.tokenizer
    llm_model = app.state.llm_model
    tts_model = app.state.tts_model


    question = generate_question(
        tokenizer=tokenizer,
        llm_model=llm_model,
        job=payload.job
    )

    audio_b64, sample_rate = generate_tts(
        tts_model=tts_model,
        text=question,
    )

    response = JSONResponse(
        content={
            "text": question,
            "sample_rate": sample_rate,
            "audio_wav_base64": audio_b64,
        }
    )
    return response

@app.get("/response")
def generate_interview_response(request: Request, payload: GenerateResponse):
    # Variables
    tokenizer = app.state.tokenizer
    llm_model = app.state.llm_model
    tts_model = app.state.tts_model

    question = payload.question
    user_reponse = payload.user_response

    llm_response = generate_response(
        tokenizer=tokenizer,
        llm_model=llm_model,
        question=question,
        user_response=user_reponse,
        job=payload.job
    )

    audio_b64, sample_rate = generate_tts(
        tts_model=tts_model,
        text=llm_response,
    )

    response = JSONResponse(
        content={
            "text": llm_response,
            "sample_rate": sample_rate,
            "audio_wav_base64": audio_b64,
        }
    )
    return response
