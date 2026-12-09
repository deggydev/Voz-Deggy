"""Busca los momentos de gol en los relatos (ya separados de la tribuna) y corta clips de molde.

Uso: .venv/Scripts/python scripts/buscar_goles.py
Entrada: grabaciones/relatores/voz/*.wav (salida de Demucs, solo la voz del relator).
Salida:
  dataset/relatores/<nombre>.json         transcripción con tiempos por palabra
  dataset/relatores/clips/<id>_<tipo>.wav  clips de molde + su .txt
    tipo "jugada": los ~12 s antes del grito (toque, fintas, la tensión que sube)
    tipo "grito":  el grito de gol en sí (desde el "gol" hasta que se acaba el aire)
    tipo "completo": jugada + grito juntos
Los clips son solo moldes internos de emoción: no se publican.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "grabaciones" / "relatores" / "voz"
SALIDA = RAIZ / "dataset" / "relatores"
CLIPS = SALIDA / "clips"
SR = 24000
ANTES = 12.0       # segundos de jugada antes del grito
MAX_GRITO = 9.0    # el grito más largo que se guarda
ES_GOL = re.compile(r"^g+o+l+", re.IGNORECASE)


def leer_audio(ruta: Path, sr: int) -> np.ndarray:
    crudo = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(ruta), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(crudo, dtype=np.float32)


def transcribir(modelo: WhisperModel, wav: Path) -> list[dict]:
    destino = SALIDA / f"{wav.stem}.json"
    if destino.exists():
        return json.loads(destino.read_text(encoding="utf-8"))
    segs, _ = modelo.transcribe(leer_audio(wav, 16000), language="es", word_timestamps=True,
                                vad_filter=True, condition_on_previous_text=False)
    palabras = []
    for s in segs:
        for w in s.words or []:
            palabras.append({"p": w.word.strip(), "i": round(w.start, 2), "f": round(w.end, 2)})
        print(f"[{wav.stem[:20]}] {s.start:7.1f}  {s.text.strip()[:90]}", flush=True)
    destino.write_text(json.dumps(palabras, ensure_ascii=False, indent=0), encoding="utf-8")
    return palabras


def fin_del_grito(audio: np.ndarray, inicio: float) -> float:
    """Sigue la energía desde el 'gol' hasta que cae (se acaba el aire) o llega al máximo."""
    win = int(0.1 * SR)
    a = int(inicio * SR)
    ref = None
    t = inicio
    while t < inicio + MAX_GRITO and a + win < len(audio):
        rms = float(np.sqrt(np.mean(audio[a:a + win] ** 2)))
        ref = rms if ref is None else max(ref, rms)
        if t > inicio + 1.0 and rms < ref * 0.15:
            break
        a += win
        t += 0.1
    return t


def texto_entre(palabras: list[dict], i: float, f: float) -> str:
    return " ".join(p["p"] for p in palabras if p["i"] >= i - 0.05 and p["f"] <= f + 0.3).strip()


def guardar(audio: np.ndarray, i: float, f: float, nombre: str, texto: str) -> None:
    trozo = audio[int(i * SR):int(f * SR)]
    pico = np.max(np.abs(trozo)) or 1.0
    sf.write(CLIPS / f"{nombre}.wav", trozo / pico * 0.9, SR)
    (CLIPS / f"{nombre}.txt").write_text(texto, encoding="utf-8")


def main() -> None:
    CLIPS.mkdir(parents=True, exist_ok=True)
    modelo = WhisperModel(sys.argv[1] if len(sys.argv) > 1 else "large-v3-turbo", device="cpu", compute_type="int8")
    resumen = []
    for n, wav in enumerate(sorted(ENTRADA.glob("*.wav")), 1):
        palabras = transcribir(modelo, wav)
        audio = leer_audio(wav, SR)
        ultimo = -999.0
        k = 0
        for w in palabras:
            if not ES_GOL.match(w["p"]) or w["i"] - ultimo < 20:
                continue  # un gol por jugada: los "gol, gol, gol" seguidos son el mismo grito
            ini_grito = w["i"]
            fin = fin_del_grito(audio, ini_grito)
            ini_jugada = max(0.0, ini_grito - ANTES)
            ultimo = ini_grito
            k += 1
            base = f"r{n}_{k:02d}"
            guardar(audio, ini_jugada, ini_grito, f"{base}_jugada", texto_entre(palabras, ini_jugada, ini_grito))
            guardar(audio, ini_grito, fin, f"{base}_grito", texto_entre(palabras, ini_grito, fin))
            guardar(audio, ini_jugada, fin, f"{base}_completo", texto_entre(palabras, ini_jugada, fin))
            resumen.append(f"{base}  {wav.stem[:30]}  {ini_grito:7.1f}s  grito {fin - ini_grito:4.1f}s  "
                           f"| {texto_entre(palabras, ini_grito, fin)[:60]}")
    (SALIDA / "goles.txt").write_text("\n".join(resumen), encoding="utf-8")
    print(f"\n{len(resumen)} goles encontrados -> dataset/relatores/goles.txt")


if __name__ == "__main__":
    main()
