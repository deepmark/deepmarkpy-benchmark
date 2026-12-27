# Consuming deepmarkpy plugin engines

The private consumer installs the package at a pinned tag and wraps each
plugin's engine class in its own serving layer and images. It never imports this
repo's `app.py` and never depends on the HTTP layer.

```bash
pip install "deepmarkpy @ git+https://github.com/deepmark/deepmarkpy-benchmark@v3.1.0"
```

```python
from deepmarkpy.plugins.attacks.vae.inference import VAEEngine
engine = VAEEngine(config)                    # config: the plugin's config.json dict
out = engine.apply(audio, sampling_rate)      # attacks
# models: engine.embed(audio, watermark_data, sampling_rate) / engine.detect(audio, sampling_rate)
```

Every engine derives from `deepmarkpy.core.inference.BaseAttackEngine` or
`BaseModelEngine` (import-light: stdlib + numpy), so generic serving code
can be typed once per family:

```python
from deepmarkpy.core.inference import BaseAttackEngine

def serve(engine: BaseAttackEngine): ...
```

## Stable API (since v1.0.0)

- Module paths `deepmarkpy.plugins.{attacks,models}.<name>.inference`, the
  per-plugin engine class names (`VAEEngine`, `AudioSealEngine`, ... —
  mirroring the client class names), the base classes
  `deepmarkpy.core.inference.{BaseAttackEngine,BaseModelEngine}`, and the
  signatures (`__init__(config, device=None)`; attacks `apply`, models
  `embed`/`detect`) are semver-stable. Anything else in plugin directories
  is internal.
- Each plugin directory ships its `config.json`, `requirements.txt`, captured
  `constraints*.txt` (the exact dependency set of this repo's verified
  images), and reference `Dockerfile` as package data — use them as the
  ground truth for building your own images.
- Each engine's `__init__` loads weights (except `speech_enhancement_2`, which
  constructs ClearVoice per `apply` call — an intentional, frozen behavior).
- Engines are deterministic per identical input except `vae`, `diffusion`,
  and `speech_enhancement_2` (see `tests/fixtures/contracts/README.md`), and
  a number of behavior quirks are preserved intentionally — do not "fix" them downstream if you need benchmark parity.

## Per-plugin build requirements

Baseline for every torch plugin: Python 3.11 (slim), `libsndfile1` +
`libgomp1` apt packages, `pip install deepmarkpy` (`--no-deps` if you manage
dependencies via the shipped constraint files), then the plugin's
`requirements.txt` constrained by its `constraints.txt`. The torch version
each image resolved is authoritative in its constraints file.

### Models

| Plugin | Engine class | torch | Weights | Notes |
|---|---|---|---|---|
| `audio_seal` | `AudioSealEngine` | 2.7.1+cpu | downloaded at startup (`audioseal_wm_16bits`, `audioseal_detector_16bits`) | — |
| `aware` | `AwareEngine` | 2.7.1+cpu | loaded by the `aware` package | clone `github.com/deepmarkpy/aware` @ `9f0fe884a4f5b9bbb13d881c77bbbc9e121110c3`, `pip install -e .` **constrained by `constraints.stage1.txt`**, then `requirements.txt` with `constraints.txt` — the two-step order matters (the editable install resolves aware's own exact pins, e.g. `pydantic==2.5.0`, which the second step upgrades). Needs `git` at build. |
| `perth` | `PerthEngine` | 2.7.1+cpu | bundled in the `resemble-perth` wheel | fully pinned `requirements.txt` |
| `silent_cipher` | `SilentCipherEngine` | 2.0.0 | 44.1k checkpoint downloaded at startup | config declares 16 kHz while the 44.1k model loads. The library resamples to its own 44.1 kHz internally, so the rate is not misread, but the checkpoint carries its message in the lowest 1024 STFT bins (0–11.025 kHz) and a 16 kHz working rate band-limits the signal near 7.6 kHz — roughly a third of the message band is unusable, and SilentCipher's output is lowpassed relative to its own input in a way no other 16 kHz model here is, so its quality metrics are not directly comparable with theirs. Still frozen: changing it moves published numbers. The library's `16k` checkpoint is **not** a drop-in alternative — its message geometry cannot satisfy the 40-bit payload. `numpy<2` per its requirements. |
| `timbrewm` | `TimbreWMEngine` | 2.0.0 | checkpoints inside the upstream clone | clone `github.com/TimbreWatermarking/TimbreWatermarking` @ `c41e7d75637f162d462ef2159acc5149b6c8071a`; then apply the upstream adaptations exactly as in the shipped `Dockerfile` (normative): rename `watermarking_model/model` → `watermarking_model/wm_model`, then the five `sed` edits (relative-import fix in `mel_transform.py`, torchaudio-import removal and hifigan config/checkpoint path + CPU-map fixes in `conv2_mel_modules.py`). Serve from a working directory containing the `TimbreWatermarking/` clone. |
| `wavmark` | `WavMarkEngine` | 2.7.1+cpu | downloaded from Hugging Face at startup | — |

### Attacks

| Plugin | Engine class | torch | Weights | Notes |
|---|---|---|---|---|
| `vae` | `VAEEngine` | 2.7.1+cpu | `Intelligent-Instruments-Lab/rave-models` @ `c25a03d6` from HF at startup (model per `model_name_vae`) | stochastic (RAVE samples latents) |
| `diffusion` | `DiffusionEngine` | 2.7.1+cpu | `teticio/audio-diffusion-256` @ `a098cdac` from HF at startup | stochastic (fresh OS-entropy seed per call); keep torchaudio matched to torch (an unmatched torchaudio wheel can dlopen CUDA on CPU-only hosts) |
| `neural_vocoder` | `NeuralVocoderEngine` | 2.7.1+cpu | BigVGAN checkpoint @ `95a9d1dc` from HF at startup (per `model_name_neural_vocoder`) | clone `github.com/NVIDIA/BigVGAN` @ `7d2b454564a6c7d014227f635b7423881f14bdac`; install `big_vgan_requirements.txt` (shipped) constrained by `constraints.builder.txt`; run with the clone directory as the working directory (`bigvgan`/`meldataset` import from cwd) |
| `speech_enhancement_1` | `SpeechEnhancement1Engine` | 2.7.1+cpu | SpeechBrain models at startup: `mtl-mimic-voicebank` @ `51429337` or `metricgan-plus-voicebank` @ `a196ce26` per `type_se1` | CPU wheels via the extra index URL in its `requirements.txt` |
| `speech_enhancement_2` | `SpeechEnhancement2Engine` | 2.13.0+cpu | ClearVoice weights downloaded on first request | ClearVoice is constructed **per request** (frozen behavior); it asks only for `torch>=2.0.1`, and its env resolved 2.13.0 — do not force-match the 2.7.1 baseline. Install the **`+cpu`** wheel explicitly from `download.pytorch.org/whl/cpu` before ClearVoice: the default wheel bundles the CUDA runtime (~3.5 GB) even on arm64, and nothing here can use it |
| `speech_tokenization` | `SpeechTokenizationEngine` | 2.4.1 | `HKUST-Audio/xcodec2` @ `e412427e` — bake at build (as the shipped Dockerfile does) or accept a slow first start | install order matters: `requirements.txt` (with constraints), then `xcodec2==0.1.3 --no-deps`, then `xcodec_requirements.txt` (with constraints) |
| `opus_codec` | `OpusCodecEngine` | none | none | apt: `opus-tools`, `libopus0`, `libsndfile1`; pure subprocess round-trip, works on `python:3.10-slim` |
| `encodec` | `EncodecEngine` | 2.7.1+cpu | `encodec_24khz` downloaded at startup | `encodec==0.1.1` |
| `descript_audio_codec` | `DescriptAudioCodecEngine` | 2.7.1+cpu | DAC `44khz` model downloaded at startup | `descript-audio-codec==1.0.0`; pulls `matplotlib` and friends transitively |
| `phonesim` | `PhoneSimEngine` | 2.7.1+cpu | none | `phonesim==0.3.0`; apt: `libopus0`; an AMR-capable `ffmpeg` on `PATH`, which the Dockerfile builds with phonesim's `tools/build_ffmpeg.sh` (without it only the profiles that need no AMR run); works on `python:3.11-slim-trixie` |

All weight downloads are pinned to a specific upstream revision (recorded
2026-07-31), so a rebuild cannot silently pick up a different checkpoint.
The `network_transmission` image builds its Python binding from
`deepmark/python-webrtc-audio-processing`, also commit-pinned.

Licensing: each upstream model/repo carries its own license (Meta AudioSeal,
NVIDIA BigVGAN, TimbreWatermarking, Resemble Perth, SpeechBrain, ClearVoice,
Descript, upstream RAVE exports); review them before redistribution of
images or weights.

## Consumer validation exercise (for the first consumer)

The first consumer should validate the contract by
building two images **from the installed wheel and this document alone**
(no checkout of this repo):

1. one model image: `audio_seal` — serve
   `deepmarkpy.plugins.models.audio_seal.inference.AudioSealEngine` behind
   your own transport, embed and detect a 1 s, 16 kHz test signal;
2. one attack image: `vae` — serve
   `deepmarkpy.plugins.attacks.vae.inference.VAEEngine`, apply it to the
   same signal.

Any friction (missing package data, undocumented system dependency,
incorrect pin) is a bug in this document or the package data — report it
against this repo.
