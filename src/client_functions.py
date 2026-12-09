import io
import base64
import sounddevice as sd
import soundfile as sf
from pathlib import Path
from typing import Any
import requests


def _headers() -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "ngrok-skip-browser-warning": "true",
    }


def _raise_with_detail(response: requests.Response) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        raise requests.HTTPError(
            f"{exc} | Server detail: {detail}",
            response=response,
        ) from exc


def check_health(
    base_url: str,
    timeout: float = 10.0,
) -> dict[str, bool]:
    """Check whether the LLM and TTS models are loaded on the server."""
    url = f"{base_url.rstrip('/')}/health"
    response = requests.get(url, headers=_headers(), timeout=timeout)
    _raise_with_detail(response)
    return response.json()


def get_interview_question(
    base_url: str,
    job: dict[str, Any],
    timeout: float = 60.0,
) -> dict[str, Any]:
    """
    Request an interview question and its synthesized WAV audio for a given job.

    Returns:
        dict with keys: "text" (str), "sample_rate" (int), "audio_wav_base64" (str)
    """
    url = f"{base_url.rstrip('/')}/question"
    payload = {"job": job}

    response = requests.post(
        url,
        json=payload,
        headers=_headers(),
        timeout=timeout,
    )
    _raise_with_detail(response)
    return response.json()


def get_interview_response(
    base_url: str,
    job: dict[str, Any],
    question: str,
    user_response: str,
    timeout: float = 90.0,
) -> dict[str, Any]:
    """
    Submit the candidate's answer and receive coaching feedback + WAV audio.

    Returns:
        dict with keys: "text" (str), "sample_rate" (int), "audio_wav_base64" (str)
    """
    url = f"{base_url.rstrip('/')}/response"
    payload = {
        "job": job,
        "question": question,
        "user_response": user_response,
    }

    response = requests.post(
        url,
        json=payload,
        headers=_headers(),
        timeout=timeout,
    )
    _raise_with_detail(response)
    return response.json()


def save_base64_wav(
    audio_wav_base64: str,
    output_path: str | Path,
) -> Path:
    """Decode a base64-encoded WAV string from the API and write it to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(audio_wav_base64))
    return path

def play_base64_wav(
    audio_wav_base64: str,
    blocking: bool = True,
) -> None:
    """Decode a base64-encoded WAV string from the API and play it out loud."""
    wav_bytes = base64.b64decode(audio_wav_base64)
    data, sample_rate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    sd.play(data, sample_rate)
    if blocking:
        sd.wait()