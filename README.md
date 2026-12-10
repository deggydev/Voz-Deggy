# Voz Deggy

Clonar la voz de Deggy (timbre, dejo peruano, muletillas como "o sea", "¿ya?", y alargamientos como "eeeh…") con TTS local, para narrar videos.

- **Qwen3-TTS** (Docker, servicio `voz`): genera audio con la voz a partir de una muestra de referencia.
- **Seed-VC + Demucs** (Docker, servicio `vc`): separa la voz de un relato y la pasa a la voz de Deggy, sin perder la emoción.
- **Whisper** (`.venv` local): transcribe las grabaciones sin quitar las muletillas.

Plan completo en [PLAN.md](PLAN.md); cómo grabar en [GUIA_GRABACION.md](GUIA_GRABACION.md).

## Qué NO está en el repo

Las grabaciones, el dataset, las salidas y los modelos. Las grabaciones y el dataset se pasan a mano con el ZIP `voz-deggy-datos.zip`; los modelos se bajan solos la primera vez que se usan (unos 7 GB).

## Instalar en una máquina nueva (Windows)

1. Instalar: Git, Docker Desktop (con WSL2) y ffmpeg. Si tiene NVIDIA, también el driver al día (`nvidia-smi` debe mostrar la tarjeta).
2. Clonar:
   ```
   git clone https://github.com/deggydev/Voz-Deggy.git voz-deggy
   cd voz-deggy
   ```
3. Descomprimir `voz-deggy-datos.zip` **en la raíz del proyecto**. Así se crean `grabaciones/`, `dataset/` y `salida/`.
4. Construir las imágenes:
   - Con NVIDIA:
     ```
     docker compose -f docker-compose.yml -f docker-compose.gpu.yml build
     docker run --rm --gpus all voz-deggy:gpu python -c "import torch; print(torch.cuda.get_device_name(0))"
     ```
   - Sin NVIDIA (CPU): `docker compose build`
5. Entorno local para Whisper:
   ```
   python -m venv .venv
   .venv/Scripts/python -m pip install -r requirements-local.txt
   ```

## Usar

Con NVIDIA, agregar `-f docker-compose.yml -f docker-compose.gpu.yml` después de `docker compose`.

| Qué | Comando |
|---|---|
| Frases de prueba (`frases_prueba.txt` → `salida/`) | `docker compose run --rm voz` |
| Narración larga (`textos/x.txt` → `salida/x.wav`) | `docker compose run --rm voz python scripts/narrar.py textos/x.txt` |
| Comparar modelos y muestras | `docker compose run --rm voz python scripts/comparar.py` |
| Usar el modelo grande | anteponer `MODELO=Qwen/Qwen3-TTS-12Hz-1.7B-Base` (en PowerShell: `$env:MODELO="..."`) |
| Pasar clips a la voz de Deggy (Seed-VC) | `docker compose run --rm vc` |
| Transcribir grabaciones | `.venv/Scripts/python scripts/transcribir.py` |

La primera corrida de cada modelo baja sus pesos a `modelos/` (tarda).

## Narrador de fútbol entrenado (fine-tuning en una GPU de 4 GB)

Qwen3-TTS 0.6B entrenado con ~33 min de narración de fútbol de Deggy, con adaptadores LoRA (2.5 % del modelo). Entrena en una RTX 3050 Ti de 4 GB: usa 3.7 GB y tarda ~3 min por época.

Imagen de entrenamiento (necesita la imagen `voz-deggy:gpu` ya construida):
```
docker build -t voz-deggy:train docker/train
```
En PowerShell, `$r = "-v", "${PWD}:/proyecto", "-w", "/proyecto"`, y cada comando es `docker run --rm --gpus all @r voz-deggy:train python scripts/...`.

| Paso | Script | Qué hace |
|---|---|---|
| 1 | `transcribir.py` (imagen `vc`) | Whisper sobre `grabaciones/limpias`, conservando muletillas |
| 2 | `armar_dataset.py` | Clips de 2 a 12 s. Descarta los que cortó el filtro de ruido, corrige nombres (`dataset/correcciones.txt`) y escribe los alargues según cuánto suena la palabra ("gooooool"). Los clips con gol van x3 |
| 3 | `preparar_codigos.py` | Pasa cada clip a los códigos de sonido de Qwen |
| 4 | `entrenar_lora.py --epocas 6 --lr 1e-4` | Entrena y guarda el adaptador de cada época en `modelos/deggy_lora/` |
| 5 | `entrenar_lora.py --exportar 2` | Une el adaptador elegido (época 2) con el modelo base en `modelos/deggy-tts` |
| 6 | `probar_deggy.py NOMBRE --frases textos/partido_02.txt --temp 0.6 --versiones 4 --tono 160` | Narra el texto línea por línea |
| 7 | `mezclar_hinchada.py salida/x.wav --goles 123.9,195.9` | Pone hinchada de fondo y hace explotar la tribuna en los goles. Exporta WAV y MP3 |

Notas:
- **Corrección al script oficial de Qwen** (`finetuning/sft_12hz.py`): corre las etiquetas a mano y además `ForCausalLMLoss` las vuelve a correr. El modelo aprendía a predecir dos pasos adelante y salía ruido. `entrenar_lora.py` lo corrige en el talker y en el code_predictor, y en el 0.6B agrega la `text_projection` que el script oficial no pone.
- **Voz pareja:** `--versiones 4` genera 4 versiones de cada frase y se queda con la de tono más cercano a `--tono`. Además, iguala el volumen de todas.
- **Gritos de gol:** el modelo todavía no sostiene un grito largo. Cada "¡Goooool!" del texto (3 o más letras alargadas) se reemplaza por un grito real de Deggy de `dataset/gritos/` (`banco_gritos.py`); más letras significa un grito más largo. Con `--sin-gritos` lo intenta el modelo solo.
- `medir_uniformidad.py` mide el tono y el volumen de cada frase, para comparar con la voz real.
- Con el ZIP de entrega no hace falta reentrenar. El adaptador viene en `modelos/deggy_lora/epoca-2/`: correr solo los pasos 5 a 7 (el paso 5 baja el modelo base la primera vez).

## Uso responsable

Solo la voz de Deggy y con su permiso. Marcar "voz generada con IA" cuando la plataforma lo pida. Los relatos de terceros y el audio de hinchada se usan solo de forma interna y no se publican.

El código en `scripts/qwen_ft/` y partes de `preparar_codigos.py` y `entrenar_lora.py` vienen de [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache-2.0, ver `scripts/qwen_ft/LICENSE`).
