# Voz Deggy — conversión de voz (Seed-VC) + separación de voz (Demucs).
# TORCH=cpu (por defecto) o cu124 para NVIDIA (lo pone docker-compose.gpu.yml).
# Sirve para pasar el relato de otro narrador a la voz de Deggy, conservando su emoción.
FROM python:3.11-slim
ARG TORCH=cpu

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg git libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.4.0+${TORCH} torchaudio==2.4.0+${TORCH} --index-url https://download.pytorch.org/whl/${TORCH}
# torch va fijado también aquí: si no, descript-audio-codec lo sube a la versión con CUDA por su cuenta.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/${TORCH} \
    torch==2.4.0+${TORCH} torchaudio==2.4.0+${TORCH} scipy==1.13.1 librosa==0.10.2 "huggingface-hub>=0.28.1,<1" munch==4.0.0 \
    einops==0.8.0 descript-audio-codec==1.0.0 pydub==0.25.1 transformers==4.46.3 soundfile==0.12.1 \
    numpy==1.26.4 hydra-core==1.3.2 pyyaml python-dotenv accelerate demucs==4.0.1 faster-whisper==1.1.1  && python -c "import torch; assert torch.__version__.startswith('2.4.0'), torch.__version__"

# Seed-VC fijado en el commit revisado (2025-04-20).
RUN git clone https://github.com/Plachtaa/seed-vc.git /seed-vc \
 && cd /seed-vc && git checkout 51383ef \
 && sed -i 's/WhisperModel.from_pretrained(whisper_name, torch_dtype=torch.float16)/WhisperModel.from_pretrained(whisper_name, torch_dtype=torch.float32)/' inference.py

ENV HF_HOME=/proyecto/modelos/hf \
    TORCH_HOME=/proyecto/modelos/torch \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8

WORKDIR /proyecto
