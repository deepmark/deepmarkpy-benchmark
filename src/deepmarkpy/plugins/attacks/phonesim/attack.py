"""
Phone-Call Simulation Attack - Client

Sends the audio through a phonesim profile: a seeded model of the signal path
of a phone call that runs the real telephony codecs (G.711, G.722, G.726,
AMR-NB, AMR-WB, Opus), with frame erasures, playout timing, level control and
clock drift. Each version of this attack is one phonesim profile.

Talks to its own Docker service (port PHONESIM_PORT, default 10024), which
holds phonesim, the AMR-capable ffmpeg and libopus.
"""

import logging
import os

import numpy as np
import requests

from deepmarkpy.core.base_attack import BaseAttack
from deepmarkpy.core.wire import decode_audio, encode_audio

logger = logging.getLogger(__name__)


class PhoneSimAttack(BaseAttack):
    """
    One phone call through a phonesim profile, at the benchmark's sampling
    rate in and out; the output has the input's length.

    Config parameters:
        - profile_phonesim (str): phonesim profile, e.g. "pstn_narrowband";
          "name@N" pins a profile version
        - profile_params_phonesim (dict): the profile's own parameters, e.g.
          {"network": "poor"} (default: {})
        - seed_phonesim (int): with the audio, decides the call: its level,
          band edges, erased frames and clock drift (default: 0)
    """

    def __init__(self, version=None):
        super().__init__(version=version)
        host = "localhost"
        port = os.getenv("PHONESIM_PORT", "10024")
        if not port:
            raise ValueError("PHONESIM_PORT must be set for PhoneSimAttack")
        self.endpoint = f"http://{host}:{port}"
        logger.info(f"PhoneSimAttack initialized. Target API: {self.endpoint}")

    def apply(self, audio: np.ndarray, **kwargs) -> np.ndarray:
        sampling_rate = kwargs.get("sampling_rate")
        if sampling_rate is None:
            raise ValueError("PhoneSimAttack requires 'sampling_rate' in kwargs")

        profile = kwargs.get("profile_phonesim", self.config.get("profile_phonesim"))
        profile_params = kwargs.get(
            "profile_params_phonesim", self.config.get("profile_params_phonesim", {})
        )
        seed = kwargs.get("seed_phonesim", self.config.get("seed_phonesim", 0))

        try:
            response = requests.post(
                self.endpoint + "/attack",
                json={
                    "audio": encode_audio(audio),
                    "sampling_rate": int(sampling_rate),
                    "profile": profile,
                    "profile_params": profile_params,
                    "seed": seed,
                },
                timeout=180,
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            if e.response is not None:
                # The service answers a profile it cannot build (an unknown
                # name or parameter) with the reason in the body.
                logger.error(f"PhoneSimAttack: the phonesim service refused the request: {e.response.text}")
                raise RuntimeError(f"PhoneSimAttack: {e}: {e.response.text}")
            logger.error(f"Failed to connect to phonesim service: {e}")
            logger.error("Ensure the container is running with: docker-compose up phonesim")
            raise RuntimeError(f"PhoneSimAttack: phonesim service unavailable: {e}")

        response_data = response.json()
        if response_data.get("audio") is None:
            raise RuntimeError(
                f"PhoneSimAttack: service returned no audio "
                f"({response_data.get('error', 'no error reported')})"
            )

        logger.info(
            f"PhoneSim attack: profile={profile}, profile_params={profile_params}, "
            f"seed={seed}, sr={sampling_rate}Hz"
        )
        return decode_audio(response_data["audio"]).astype(np.float32)
