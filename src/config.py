from pathlib import Path
from dataclasses import dataclass

@dataclass
class Config:
    tts_model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"

    mistral_3_3b_instruct_directory: Path = Path("/kaggle/input/datasets/stallonfernandes/ministral-3-3b-instruct-2512")
    local_fast_instruct_model_directory: Path = Path("/tmp/ministral-3-3b-instruct-2512")
