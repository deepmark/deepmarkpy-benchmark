# The AMR-capable ffmpeg, built by phonesim's own script from the phonesim
# source distribution: opencore-amr with phonesim's patch, vo-amrwbenc and
# ffmpeg, each pinned by SHA-256 in that script. The phonesim version here
# and in constraints.txt move together.
FROM python:3.11-slim-trixie AS ffmpeg

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    pkg-config \
    libopus-dev \
    && rm -rf /var/lib/apt/lists/*

ARG PHONESIM_SDIST=https://files.pythonhosted.org/packages/b8/7e/c4199db5cb5e17d7c699affda51cc9a792631e3c7a53fcc599fbd8bf66ad/phonesim-0.3.0.tar.gz
ARG PHONESIM_SDIST_SHA256=676efffa49952c9e92237c266a2110930f8c9afc4d4e895a2922de94067560d3
RUN curl -fsSL -o /tmp/phonesim.tar.gz "$PHONESIM_SDIST" \
    && echo "$PHONESIM_SDIST_SHA256  /tmp/phonesim.tar.gz" | sha256sum -c - \
    && tar xzf /tmp/phonesim.tar.gz -C /tmp \
    && /tmp/phonesim-0.3.0/tools/build_ffmpeg.sh /opt/ffmpeg

FROM python:3.11-slim-trixie

ENV APP_PORT=10024
ENV HOST="0.0.0.0"

# libopus0: the ffmpeg above links it, and phonesim runs Opus through it
# in-process for the profiles that erase Opus frames
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopus0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ffmpeg /opt/ffmpeg/bin/ffmpeg /usr/local/bin/ffmpeg

WORKDIR /app

# Install the deepmarkpy package (modules only; runtime deps are the
# image's own frozen set)
COPY pyproject.toml README.md LICENSE /tmp/deepmarkpy-pkg/
COPY src/deepmarkpy /tmp/deepmarkpy-pkg/src/deepmarkpy
RUN pip install --no-cache-dir --no-deps /tmp/deepmarkpy-pkg && rm -rf /tmp/deepmarkpy-pkg

# The +cpu wheel first: the default build ships the CUDA runtime, which no
# container here can reach.
RUN pip install --no-cache-dir torch==2.7.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

COPY src/deepmarkpy/plugins/attacks/phonesim/requirements.txt .
COPY src/deepmarkpy/plugins/attacks/phonesim/constraints.txt .
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

COPY src/deepmarkpy/plugins/attacks/phonesim/app.py .
COPY src/deepmarkpy/plugins/attacks/phonesim/inference.py .
COPY src/deepmarkpy/plugins/attacks/phonesim/config.json .

EXPOSE 10024

CMD ["sh", "-c", "exec uvicorn app:app --host=$HOST --port=$APP_PORT"]
