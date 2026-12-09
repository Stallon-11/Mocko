import os
import subprocess
import time

import requests
import uvicorn
from fastapi import FastAPI
from pyngrok import ngrok

from src.api import app
from src.config import ServerConfig
from src.functions import stage_model_to_local_disk
from src.mistral_3_3b import load_model


def _start_tts_worker(venv_python: str = "/tmp/tts_venv/bin/python", port: int = 8001) -> subprocess.Popen:
    proc = subprocess.Popen([venv_python, "-m", "scripts.tts_worker"])
    health_url = f"http://127.0.0.1:{port}/health"

    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError("TTS worker exited unexpectedly during startup.")
        try:
            r = requests.get(health_url, timeout=2)
            if r.ok and r.json().get("tts_loaded"):
                print("[TTS] Worker ready on", health_url)
                return proc
        except requests.RequestException:
            pass
        time.sleep(1)

    proc.terminate()
    raise TimeoutError("Timed out waiting for TTS worker to load Qwen3-TTS.")


def start_server(app: FastAPI) -> None:
    tunnel = ngrok.connect(8000)
    print("API URL:", tunnel.public_url)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


def main() -> None:
    config = ServerConfig()
    token = os.getenv("NGROK_AUTHTOKEN")
    if token and token != "YOUR_NGROK_AUTHTOKEN":
        ngrok.set_auth_token(token)

    tts_proc = _start_tts_worker()
    try:
        mistral_3_3b_model_dir = stage_model_to_local_disk(
            source_dir=config.mistral_3_3b_instruct_directory,
            target_dir=config.local_fast_instruct_model_directory,
        )

        tokenizer, llm_model = load_model(
            model_directory=mistral_3_3b_model_dir,
            device=config.llm_device,
        )

        app.state.config = config
        app.state.tokenizer = tokenizer
        app.state.llm_model = llm_model
        app.state.tts_worker_url = "http://127.0.0.1:8001"

        start_server(app=app)
    finally:
        tts_proc.terminate()


if __name__ == "__main__":
    main()