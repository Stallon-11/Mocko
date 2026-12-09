from src.config import ServerConfig
from src.functions import stage_model_to_local_disk

import os
import uvicorn
from fastapi import FastAPI
from src.api import app
from pyngrok import ngrok

from src.mistral_3_3b import load_model
from src.qwen3_tts import get_tts_model


def start_server(app: FastAPI):
    public_url = ngrok.connect(8000)
    print("API URL:", public_url)

    # Start the API server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


def main() -> None:
    config = ServerConfig()
    token = os.getenv("NGROK_AUTHTOKEN")
    ngrok.set_auth_token(token)

    # Stage LLM model files to working dir
    mistral_3_3b_model_dir = stage_model_to_local_disk(
        source_dir=config.mistral_3_3b_instruct_directory,
        target_dir=config.local_fast_instruct_model_directory,
    )

    # Load LLM to GPU
    tokenizer, llm_model = load_model(
        model_directory=mistral_3_3b_model_dir,
        device=config.llm_device,
    )

    # Load TTS Model to GPU
    tts_model = get_tts_model(
        model_id=config.tts_model_id,
        device=config.tts_device
    )

    # Attach loaded models/config so routes in src/api.py can access them
    app.state.config = config
    app.state.tokenizer = tokenizer
    app.state.llm_model = llm_model
    app.state.tts_model = tts_model

    start_server(app=app)

if __name__ == "__main__":
    main()