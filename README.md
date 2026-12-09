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

## Uso responsable

Solo la voz de Deggy y con su permiso. Marcar "voz generada con IA" cuando la plataforma lo pida. Los relatos de terceros se usan solo como moldes internos y no se publican.
