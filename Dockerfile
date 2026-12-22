# AudioBaked with ffmpeg, WhisperX and the web UI preinstalled (CPU).
#
#   docker build -t audiobaked .
#   docker run --rm -p 127.0.0.1:7860:7860 --env-file .env -v "$PWD/output:/data/output" audiobaked
#   docker run --rm --env-file .env -v "$PWD:/data" audiobaked audiobaked call.mp4 --export-only
#
# NVIDIA GPU: build with --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124
# and run with --gpus all.
ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/models/huggingface \
    TORCH_HOME=/models/torch

# ffmpeg for audio/video, git for the WhisperX install, fonts for burned-in subtitles
# (Liberation Sans stands in for Arial).
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv ffmpeg git ca-certificates \
       fontconfig fonts-liberation fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv

# Dependencies first, so code changes don't reinstall torch. CPU wheels by default (much smaller).
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip \
    && pip install ${TORCH_INDEX:+--extra-index-url "$TORCH_INDEX"} -r /tmp/requirements.txt

COPY pyproject.toml README.md /src/
COPY audiobaked /src/audiobaked
RUN pip install --no-deps /src && audiobaked --version

WORKDIR /data
VOLUME ["/data", "/models"]
EXPOSE 7860
CMD ["audiobaked-web", "--host", "0.0.0.0", "--output-dir", "/data/output"]
