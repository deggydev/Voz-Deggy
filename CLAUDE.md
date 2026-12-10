# Voz Deggy — instrucciones para Claude

Proyecto #24 (personal) de Deggy: clonar su voz para narrar videos. Responder en español peruano sencillo.
Cómo instalar y los comandos: ver [README.md](README.md). Plan: [PLAN.md](PLAN.md).

## "Arranca / levanta / deploya el proyecto"

1. Revisar qué hay: `nvidia-smi`, `docker version`, `ffmpeg -version`, `git --version`. Si falta algo, decir qué y cómo instalarlo; no instalar programas sin permiso.
2. Ver si existen `grabaciones/limpias` y `dataset/referencia/ref_02.wav`. Si no, pedir que descomprima `voz-deggy-datos.zip` en la raíz.
3. Con NVIDIA: `docker compose -f docker-compose.yml -f docker-compose.gpu.yml build` y comprobar la tarjeta dentro del contenedor (comando en el README). Sin NVIDIA: `docker compose build`.
   - **Serie RTX 50 (Blackwell):** la imagen `voz` (cu128) sirve; la imagen `vc` (torch 2.4.0 cu124) NO. Habría que subir torch y comprobar que Seed-VC siga funcionando.
4. Prueba: `... run --rm voz` con `frases_prueba.txt`. La primera vez baja los pesos a `modelos/hf`.
5. Crear `.venv` con `requirements-local.txt` si se va a transcribir.
6. Al terminar, decir qué contenedores, descargas y procesos quedaron, y cuánto pesan.

## Estado (2026-12-09, al pasar a la máquina con NVIDIA)

- **Elegido por Deggy:** Qwen3-TTS-12Hz-**0.6B**-Base + muestra `ref_02` + modo **icl** (es el default de `generar.py` y `narrar.py`). En CPU tardaba ~55 s por frase; con GPU hay que probar de nuevo el **1.7B**, que en CPU no se podía usar.
- Los scripts usan `cuda:0` con bfloat16 si hay GPU; si no, CPU con float32.
- **Grabaciones:** g02 (5:27), g03 (11:40), g04/g05 fútbol, g06 relato; limpias (mono 24 kHz, -20 LUFS) y transcritas. g01 descartada (micro de laptop).
- **Muestras de referencia** (`dataset/referencia`): ref_02 (la más fluida), ref_grito, ref_jugada, voz_vc (para Seed-VC). El modo ICL copia el ritmo y la energía de la muestra: una muestra con pausas suena "cortada y pegada". Por eso se usan muestras por estilo.
- **Narraciones hechas:** `textos/futbol_01.txt` (65 s) y `futbol_02.txt` (55 s). `narrar.py` sigue desde donde quedó: para rehacer una frase, mover su `NN.wav` y volver a correr.
- **Patrón conocido:** un "Eeeh..." al INICIO de la frase casi siempre se omite; "Mmm..." sí sale.
- **A medias:** moldes de emoción con relatos de un narrador de fútbol (4 mp3 en `grabaciones/relatores/fuente`, solo de uso interno, no se publican). Pasos: Demucs separa la voz de la tribuna → `grabaciones/relatores/voz` → `scripts/buscar_goles.py` corta clips jugada/grito → `scripts/convertir_vc.py` (Seed-VC) los pasa a la voz de Deggy. Demucs se cortó al 83 % del primer mp3; hay que volver a correrlo.
- **Fine-tuning HECHO (2026-12-09)** en la laptop (RTX 3050 Ti 4 GB), solo local: Deggy no quiere usar nube. Pasos y notas en la sección "Narrador de fútbol entrenado" del README. Modelo elegido: adaptador `modelos/deggy_lora/epoca-2` (segunda ronda, con las grabaciones de gol g11). GPT-SoVITS se descartó porque no soporta español. Las transcripciones conservan las muletillas: no limpiarlas.
- **Resultado aprobado por Deggy:** comentario de juego parejo con su voz, gritos de gol reales pegados y hinchada de fondo (`mezclar_hinchada.py`). La entrega es siempre en MP3. Ejemplo final: `salida/VozDeggy_Relato_Miraflores-vs-Amazonas_1-1.mp3` (Miraflores 1-1 Amazonas, 3:44).
- **Pendiente:** que el modelo grite el gol largo por sí solo (necesita más audio de goles).
- **Micrófono:** grabar con la Grabadora de Windows con la supresión de ruido APAGADA (Mejoras de audio de Windows y B&O Audio Control). Si está prendida, corta los gritos largos.
- **Meta:** un hackatón, con un juego donde un bot comenta con la voz de Deggy.

## Reglas

- En una laptop con poca memoria, **un solo modelo a la vez**: dos contenedores juntos colgaron la PC una noche. `tope()` limita `max_new_tokens` según el largo del texto.
- El repo es **público**: nunca hacer commit de audios, dataset, modelos ni datos personales (ya están en `.gitignore`).
- Avisar siempre qué contenedores, descargas o procesos en segundo plano quedan corriendo.
