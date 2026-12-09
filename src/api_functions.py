import io
import base64
import toons
import soundfile as sf
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration
from qwen_tts import Qwen3TTSModel

from src.mistral_3_3b import query_model
from src.qwen3_tts import generate_voice


def _strip_prefix(text: str, prefixes: tuple[str, ...]) -> str:
    cleaned = text.strip().strip('"').strip()
    for prefix in prefixes:
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix):].strip().strip('"').strip()
    return cleaned


def generate_question(
    tokenizer: AutoTokenizer,
    llm_model: Mistral3ForConditionalGeneration,
    job: dict,
) -> str:
    job_str = toons.dumps(job)
    prompt = (
        f"You are a professional job interviewer. Based on the job details below, "
        f"ask one concise, relevant interview question.\n\n"
        f"Rules:\n"
        f"- Output ONLY the spoken question.\n"
        f"- Do not include greetings, introductions, labels, or quotes.\n"
        f"- Keep it under 25 words so it sounds natural when read aloud.\n\n"
        f"Job Details:\n{job_str}\n\n"
        f"Question:"
    )

    llm_response = query_model(
        tokenizer=tokenizer,
        model=llm_model,
        prompt=prompt,
        max_new_tokens=48,
        return_raw=True,
    )
    first_line = next((line.strip() for line in llm_response.splitlines() if line.strip()), "")
    return _strip_prefix(first_line, ("Question:", "Interview Question:"))


def generate_response(
    tokenizer: AutoTokenizer,
    llm_model: Mistral3ForConditionalGeneration,
    job: dict,
    question: str,
    user_response: str,
) -> str:
    job_str = toons.dumps(job)
    prompt = (
        f"You are a supportive, expert interview coach helping a candidate practice. "
        f"Evaluate their answer to the interview question based on the job details below.\n\n"
        f"Rules:\n"
        f"- Speak directly to the candidate in a natural, conversational tone.\n"
        f"- Briefly highlight one specific thing they did well, then give one clear, actionable tip to improve.\n"
        f"- Do NOT ask a follow-up question.\n"
        f"- Do NOT use bullet points, numbered lists, markdown, or labels (this will be read aloud by text-to-speech).\n"
        f"- Keep your feedback concise (3 to 4 sentences max).\n\n"
        f"Job Details:\n{job_str}\n\n"
        f"Question Asked: {question}\n"
        f"Candidate's Answer: {user_response}\n\n"
        f"Spoken Feedback:"
    )

    llm_response = query_model(
        tokenizer=tokenizer,
        model=llm_model,
        prompt=prompt,
        max_new_tokens=150,
        return_raw=True,
    )
    # Collapse newlines into spaces so TTS reads smoothly without awkward breaks
    collapsed = " ".join(line.strip() for line in llm_response.splitlines() if line.strip())
    return _strip_prefix(collapsed, ("Spoken Feedback:", "Feedback:"))


def generate_tts(
    text: str,
    tts_model: Qwen3TTSModel,
) -> tuple[str, int]:
    wav, sampling_rate = generate_voice(
        model=tts_model,
        text=text,
        instruct=(
            "Speak in a calm, professional, and encouraging tone, like an experienced "
            "interview coach. Use a steady, moderate pace with clear articulation and "
            "natural pauses between sentences."
        ),
    )

    buf = io.BytesIO()
    sf.write(buf, wav, sampling_rate, format="WAV")
    audio_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return audio_b64, int(sampling_rate)