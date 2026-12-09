from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from src.config import Config


def get_tts_model(model_id: str, device: str = "cuda:1") -> Qwen3TTSModel:
    return Qwen3TTSModel.from_pretrained(
        model_id,
        device_map=device,
        dtype=torch.float16,
    )


def generate_voice(
    model: Qwen3TTSModel,
    text: str,
    instruct: str = "",
    language: str = "English",
    speaker: str = "Ryan",
) -> tuple[np.ndarray, int]:
    
    wavs, sample_rate = model.generate_custom_voice(
        text=text,
        language=language,
        speaker=speaker,
        instruct=instruct,
    )
    return wavs[0], int(sample_rate)


def save_sound_file(
    file_path: Path | str,
    wav: np.ndarray,
    sample_rate: int,
) -> bool:
    
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sf.write(path, wav, sample_rate) # Saves the audio file in the file dir

    return path.exists()