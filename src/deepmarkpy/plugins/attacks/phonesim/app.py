"""
Phone-Call Simulation Attack - FastAPI Server

Runs the audio through a phonesim profile. The image carries phonesim, the
AMR-capable ffmpeg that phonesim's own script builds, and libopus, so every
profile runs.
"""

import logging
import os

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from deepmarkpy.core.inference import MAX_AUDIO_B64_CHARS
from deepmarkpy.core.wire import decode_audio, encode_audio

from inference import PhoneSimEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

engine = PhoneSimEngine({})


class AttackRequest(BaseModel):
    audio: str = Field(..., max_length=MAX_AUDIO_B64_CHARS)
    sampling_rate: int
    profile: str = "voip_to_cellular_narrowband"
    profile_params: dict = Field(default_factory=dict)
    seed: int = 0


@app.post("/attack")
async def attack(request: AttackRequest):
    """Run the supplied audio through one call of a phonesim profile."""
    try:
        result = engine.apply(
            decode_audio(request.audio),
            request.sampling_rate,
            profile=request.profile,
            profile_params=request.profile_params,
            seed=request.seed,
        )
        return JSONResponse({"audio": encode_audio(result)})
    except Exception as e:
        logger.error(f"Attack failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return JSONResponse({"status": "healthy", "service": "phonesim"})


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("APP_PORT", "10024"))
    uvicorn.run(app, host=host, port=port)
