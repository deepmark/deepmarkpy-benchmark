"""PhoneSimAttack: one version per phonesim profile, and what its client sends."""

import json
import os

import numpy as np
import pytest
import requests

from deepmarkpy.core.wire import decode_audio, encode_audio
from deepmarkpy.plugins.attacks.phonesim import attack as client
from deepmarkpy.plugins.attacks.phonesim.attack import PhoneSimAttack

with open(os.path.join(os.path.dirname(client.__file__), "config.json")) as f:
    VERSIONS = {name: params for name, params in json.load(f).items() if not name.startswith("_")}
PROFILES = sorted(params["profile_phonesim"] for params in VERSIONS.values())


class _Response:
    def __init__(self, status=200, text=""):
        self.status_code, self.text = status, text

    def raise_for_status(self):
        if self.status_code != 200:
            raise requests.exceptions.HTTPError("500 Server Error", response=self)

    def json(self):
        return {"audio": encode_audio(np.zeros(8))}


def test_every_version_is_one_profile_with_every_parameter():
    assert VERSIONS["default"]["profile_phonesim"] == "voip_to_cellular_narrowband"
    for name, params in VERSIONS.items():
        assert set(params) == {"profile_phonesim", "profile_params_phonesim", "seed_phonesim"}
        assert name in ("default", params["profile_phonesim"])
    assert len(set(PROFILES)) == len(PROFILES) == 10


def test_versions_cover_every_profile_of_the_installed_phonesim():
    phonesim = pytest.importorskip("phonesim")
    assert PROFILES == phonesim.list_profiles()


def test_client_sends_its_version_and_the_overrides(monkeypatch):
    sent = {}

    def post(url, json, timeout):
        sent.update(json)
        return _Response()

    monkeypatch.setattr(client.requests, "post", post)
    audio = np.linspace(-1.0, 1.0, 8)
    out = PhoneSimAttack(version="pstn_narrowband").apply(audio, sampling_rate=16000, seed_phonesim=3)
    assert (sent["profile"], sent["profile_params"], sent["seed"]) == ("pstn_narrowband", {}, 3)
    assert sent["sampling_rate"] == 16000 and np.array_equal(decode_audio(sent["audio"]), audio)
    assert out.dtype == np.float32 and out.shape == (8,)


def test_a_refused_request_carries_the_service_reason(monkeypatch):
    monkeypatch.setattr(client.requests, "post",
                        lambda url, json, timeout: _Response(500, "Unknown profile 'nope'"))
    with pytest.raises(RuntimeError, match="Unknown profile 'nope'"):
        PhoneSimAttack().apply(np.zeros(8), sampling_rate=16000, profile_phonesim="nope")
