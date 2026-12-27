"""phonesim inference, HTTP-free.

One ``PhoneCallSimulator`` per profile, parameter set and sampling rate, built
on first use. A call's seed comes from ``seed`` and the audio itself, so the
engine keeps no state between calls and the same request gets the same call.
"""

import hashlib
import json
import logging

import numpy as np
from phonesim import PhoneCallSimulator

from deepmarkpy.core.inference import BaseAttackEngine

# Named "app" so the INFO line below appears in the service log as "INFO:app:...".
logger = logging.getLogger("app")


class PhoneSimEngine(BaseAttackEngine):
    """Runs audio through a phonesim profile. phonesim's codecs run on the CPU."""

    def __init__(self, config: dict, device=None):
        self._simulators = {}

    def apply(self, audio, sampling_rate: int, profile: str = "voip_to_cellular_narrowband",
              profile_params=None, seed: int = 0) -> np.ndarray:
        """Return ``audio`` after one call through ``profile``, at the same rate and length."""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        profile_params = profile_params or {}
        key = (profile, json.dumps(profile_params, sort_keys=True), int(sampling_rate))
        if key not in self._simulators:
            self._simulators[key] = PhoneCallSimulator(
                input_sample_rate=int(sampling_rate), profile=profile, profile_params=profile_params,
            )
        digest = hashlib.sha256(audio.tobytes() + str(int(seed)).encode()).digest()
        call_seed = int.from_bytes(digest[:8], "big") >> 1
        attacked, log = self._simulators[key](audio, seed=call_seed, return_log=True)
        logger.info("phonesim %s %s seed=%s: %s", profile, profile_params, seed, "; ".join(log))
        return np.asarray(attacked, dtype=np.float32)
