# Voz Deggy — entrenamiento (fine-tuning con LoRA) de Qwen3-TTS en la GPU de 4 GB.
# Parte de la imagen voz-deggy:gpu y le agrega peft (adaptadores LoRA) y tensorboard.
FROM voz-deggy:gpu
RUN pip install --no-cache-dir "peft>=0.17,<0.19" tensorboard
WORKDIR /proyecto
