# Voz Deggy — clonar mi voz (proyecto #24)

Objetivo: generar audio con **mi voz** (timbre, dejo peruano, ritmo, pausas,
muletillas y alargamientos) para narrar videos (#6, #7, #11) y otros contenidos.

## Mi PC (revisado 2026-12-07)
- GPU: Intel Iris Xe (sin NVIDIA, sin CUDA) · RAM 16 GB · D: 32 GB libres
- Docker 29.4, Python 3.13, ffmpeg 9 instalados
- Conclusión: aquí se puede **generar** voz (lento, en CPU), pero **entrenar**
  hay que hacerlo en una GPU prestada: Google Colab gratis (T4) o alquilada
  (RunPod / Vast.ai, ~0.30–0.50 USD la hora; un entrenamiento toma 1–2 horas).

## Dos caminos (se hacen en este orden)

### Camino A — Clonación rápida ("zero-shot")
Se le da al modelo 10–30 segundos de mi voz y habla como yo al toque.
Copia bien el **timbre**; el dejo y el estilo, solo a medias.
- Modelo: **Qwen3-TTS** (Alibaba, código abierto, habla español, clona con
  ~3 s de audio). Alternativas para comparar: CosyVoice, F5-TTS, Chatterbox.
- Sirve para probar rápido y tener una línea base.

### Camino B — Afinar un modelo con mis grabaciones ("fine-tuning")
Se entrena el modelo con 30–60+ minutos de mi voz transcrita.
Aquí sí aprende **cómo hablo**: dejo, ritmo, muletillas, alargamientos.
- Opción 1: afinar **Qwen3-TTS** (tiene scripts para un solo hablante).
- Opción 2: **GPT-SoVITS** (muy usado para esto, entrena rápido en Colab).
- Resultado: un modelo propio "voz-deggy" que guardo en `modelos/`.

## Paso a paso
1. **Grabar** (yo) → `grabaciones/crudas/`. Ver `GUIA_GRABACION.md`.
2. **Limpiar** (Claude, script) → quitar ruido y silencios largos, normalizar
   volumen, convertir a WAV mono 24 kHz → `grabaciones/limpias/`.
3. **Cortar y transcribir** (Claude, Whisper) → fragmentos de 3–12 s con su
   texto → `dataset/`. Revisar que el texto tenga las muletillas tal cual.
4. **Camino A**: Qwen3-TTS en Docker (CPU) con un audio de referencia → pruebas.
5. **Camino B**: subir `dataset/` a Colab, afinar, bajar el modelo a `modelos/`.
6. **Generar narraciones**: texto → `salida/*.wav`, escribiendo las muletillas
   en el texto ("o sea", "ya", "eeeh…", "mmm…") para que salgan.
7. (Opcional) Panel web para escribir el guion y escuchar al toque.

## Términos
- **Muletillas**: palabras que repito sin pensar ("o sea", "¿ya?", "no sé",
  "a ver", "este…").
- **Pausas llenas** o **alargamientos**: cuando estiro un sonido para pensar o
  enlazar ideas ("eeeh…", "mmm…", "y entonceees…").
- **Prosodia**: entonación, ritmo y pausas; es lo que hace que suene a mí.

## Regla importante
En las transcripciones **no se limpian** las muletillas ni los alargamientos:
si no están escritas, el modelo no las aprende.

## Uso responsable
Solo mi voz y con mi permiso. Marcar como "voz generada con IA" cuando la
plataforma lo pida (TikTok/YouTube lo piden para contenido sintético realista).
