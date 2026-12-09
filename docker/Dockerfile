# Voz Deggy — Qwen3-TTS.
# TORCH=cpu (por defecto) o cu128 para NVIDIA (lo pone docker-compose.gpu.yml).
FROM python:3.12-slim
ARG TORCH=cpu

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg sox libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/${TORCH}
RUN pip install --no-cache-dir qwen-tts==0.1.1

# Los pesos del modelo se guardan en el volumen montado (modelos/hf), no en la imagen.
ENV HF_HOME=/proyecto/modelos/hf \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8

WORKDIR /proyecto
