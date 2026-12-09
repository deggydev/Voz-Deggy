"""Narra un texto largo con la voz clonada: genera frase por frase y las une en un solo audio.

Uso (en Docker): docker compose run --rm voz python scripts/narrar.py textos/futbol_01.txt
Cada línea del texto es una frase (5–10 s es lo ideal: frases largas salen peor).
Una línea puede empezar con un estilo entre corchetes: "[jugada] Toca para Ramírez...".
El estilo elige la muestra dataset/referencia/ref_<estilo>.wav (la voz copia su energía);
[calma] o sin corchetes usa REF. Si la muestra del estilo no existe, también usa REF.
Salida: salida/<nombre>/NN.wav (cada frase) y salida/<nombre>.wav (todo junto, volumen para redes).
Si se corta a la mitad, al volver a correrlo salta las frases que ya existen.
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

RAIZ = Path(__file__).resolve().parent.parent
MODELO = os.environ.get("MODELO", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
REF = os.environ.get("REF", "ref_02")
PAUSA = float(os.environ.get("PAUSA", "0.35"))  # segundos de silencio entre frases
# En la jugada y el grito el relato va de corrido: casi sin pausa entre frases.
PAUSA_ESTILO = {"jugada": 0.12, "grito": 0.2}
ETIQUETA = re.compile(r"^\[(\w+)\]\s*(.*)$")


def separar(linea: str) -> tuple[str, str]:
    m = ETIQUETA.match(linea)
    return (m.group(1).lower(), m.group(2)) if m else ("calma", linea)


def tope(texto: str) -> int:
    return int((len(texto) / 8 + 3) * 12.5)


def recortar_silencio(wav: np.ndarray, sr: int, umbral: float = 0.01) -> np.ndarray:
    """Quita silencios al inicio y al final para que las pausas entre frases sean parejas."""
    voz = np.where(np.abs(wav) > umbral)[0]
    if len(voz) == 0:
        return wav
    margen = int(0.05 * sr)
    return wav[max(0, voz[0] - margen): voz[-1] + margen]


def main() -> None:
    texto = RAIZ / sys.argv[1]
    frases = [separar(l.strip()) for l in texto.read_text(encoding="utf-8").splitlines() if l.strip()]
    carpeta = RAIZ / "salida" / texto.stem
    carpeta.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(os.cpu_count() or 4)
    t_total = time.time()
    tts = Qwen3TTSModel.from_pretrained(MODELO, device_map="cuda:0" if torch.cuda.is_available() else "cpu",
                                         dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    ref = RAIZ / "dataset" / "referencia"
    prompts = {}

    def prompt_de(estilo: str):
        nombre = f"ref_{estilo}" if (ref / f"ref_{estilo}.wav").exists() else REF
        if nombre not in prompts:
            prompts[nombre] = tts.create_voice_clone_prompt(
                ref_audio=str(ref / f"{nombre}.wav"), ref_text=(ref / f"{nombre}.txt").read_text(encoding="utf-8").strip()
            )
            print(f"Muestra {nombre} lista", flush=True)
        return prompts[nombre]

    sr = 24000
    for i, (estilo, frase) in enumerate(frases, 1):
        destino = carpeta / f"{i:02d}.wav"
        if destino.exists():
            continue
        t0 = time.time()
        wavs, sr = tts.generate_voice_clone(
            text=frase, language="spanish", voice_clone_prompt=prompt_de(estilo), max_new_tokens=tope(frase)
        )
        sf.write(destino, wavs[0], sr)
        print(f"[{i}/{len(frases)}] {len(wavs[0]) / sr:.1f} s en {time.time() - t0:.0f} s", flush=True)

    # Unir todo con una pausa corta entre frases.
    partes = []
    for i, (estilo, _) in enumerate(frases, 1):
        w, sr = sf.read(carpeta / f"{i:02d}.wav", dtype="float32")
        silencio = np.zeros(int(PAUSA_ESTILO.get(estilo, PAUSA) * sr), dtype=np.float32)
        partes += [recortar_silencio(w, sr), silencio]
    junto = carpeta.parent / f"{texto.stem}_crudo.wav"
    sf.write(junto, np.concatenate(partes), sr)

    # Volumen estándar para redes (-16 LUFS) y un toque de compresión para que suene parejo.
    final = carpeta.parent / f"{texto.stem}.wav"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(junto), "-af",
         "highpass=f=80,acompressor=threshold=-18dB:ratio=2.5:attack=5:release=80,loudnorm=I=-16:TP=-1.5:LRA=9",
         "-ar", "44100", str(final)],
        check=True,
    )
    junto.unlink()
    # Copia en MP3 para WhatsApp y redes (WhatsApp no deja enviar .wav).
    compartir = carpeta.parent / "compartir"
    compartir.mkdir(exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(final),
         "-c:a", "libmp3lame", "-b:a", "128k", str(compartir / f"{texto.stem}.mp3")],
        check=True,
    )
    dur = sf.info(final).duration
    print(f"LISTO: {final.name} ({dur:.0f} s de audio) en {(time.time() - t_total) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
