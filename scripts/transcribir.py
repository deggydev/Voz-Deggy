"""Transcribe los WAV de grabaciones/limpias con Whisper, conservando muletillas.

Uso: .venv/Scripts/python scripts/transcribir.py [modelo]
Salida: dataset/transcripciones/<nombre>.json y .txt (con tiempos por segmento).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from faster_whisper import WhisperModel

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "grabaciones" / "limpias"
SALIDA = RAIZ / "dataset" / "transcripciones"
MODELO = sys.argv[1] if len(sys.argv) > 1 else "large-v3-turbo"

# Le muestra a Whisper que queremos el habla tal cual, con muletillas y alargamientos.
PROMPT = "Eeeh... o sea, mmm, a ver, ¿ya? No sé, este... entonces, eh, pues."


def leer_audio(ruta: Path) -> np.ndarray:
    """Decodifica con ffmpeg a 16 kHz mono (evita el choque de versiones de PyAV)."""
    crudo = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(ruta), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(crudo, dtype=np.float32)


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    modelo = WhisperModel(MODELO, device="cpu", compute_type="int8")
    for wav in sorted(ENTRADA.glob("*.wav")):
        if (SALIDA / f"{wav.stem}.json").exists():
            continue  # ya transcrito
        segmentos, info = modelo.transcribe(
            leer_audio(wav),
            language="es",
            initial_prompt=PROMPT,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=True,
        )
        datos = []
        for s in segmentos:
            datos.append({
                "inicio": round(s.start, 2),
                "fin": round(s.end, 2),
                "texto": s.text.strip(),
                "palabras": [
                    {"p": w.word, "i": round(w.start, 2), "f": round(w.end, 2), "conf": round(w.probability, 2)}
                    for w in (s.words or [])
                ],
            })
            print(f"[{wav.stem}] {s.start:6.1f}-{s.end:6.1f}  {s.text.strip()}", flush=True)
        (SALIDA / f"{wav.stem}.json").write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
        (SALIDA / f"{wav.stem}.txt").write_text(
            "\n".join(f"[{d['inicio']:.1f}-{d['fin']:.1f}] {d['texto']}" for d in datos), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
