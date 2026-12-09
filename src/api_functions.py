from src.mistral_3_3b import query_model
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

# TTS
import io
import base64
import soundfile as sf
from qwen_tts import Qwen3TTSModel
from src.qwen3_tts import generate_voice

def generate_question(
        tokenizer: AutoTokenizer,
        llm_model: Mistral3ForConditionalGeneration,
        subject: str
        ) -> str:
    # 1. Query LLM To Generate Question
    prompt = ("")

    llm_response = query_model(
        tokenizer=tokenizer,
        model=llm_model,
        prompt=prompt,
        max_new_tokens=32,
        return_raw=False
    )

    return llm_response

def generate_response(
        tokenizer: AutoTokenizer,
        llm_model: Mistral3ForConditionalGeneration,
        question: str,
        user_response: str
        ) -> str:
    # 1. Query LLM To Generate Question
    prompt = ("")
    llm_response = query_model(
        tokenizer=tokenizer,
        model=llm_model,
        prompt=prompt,
        max_new_tokens=32,
        return_raw=False
    )
    return llm_response

def generate_tts(
        text: str,
        tts_model: Qwen3TTSModel,
        ) -> tuple[str, int]:
    # Generate Voice Audio
    wav, sampling_rate = generate_voice(
        model=tts_model,
        text=text,
        instruct="",
        )

    buf = io.BytesIO()
    sf.write(buf, wav, sampling_rate, format="WAV")
    audio_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    
    return audio_b64, int(sampling_rate)