"""Genera audios con la voz clonada (Qwen3-TTS, modo clonación con referencia).

Lee cada línea de frases_prueba.txt y guarda salida/<modelo>_NN.wav.
Variables de entorno:
  MODELO   repo de Hugging Face (por defecto Qwen/Qwen3-TTS-12Hz-0.6B-Base)
  REF      nombre de la referencia en dataset/referencia (por defecto ref_02, la elegida por Deggy)
  FRASES   archivo de frases (por defecto frases_prueba.txt)
"""
import os
import time
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

RAIZ = Path(__file__).resolve().parent.parent
MODELO = os.environ.get("MODELO", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
REF = os.environ.get("REF", "ref_02")
FRASES = RAIZ / os.environ.get("FRASES", "frases_prueba.txt")
SALIDA = RAIZ / "salida"


def tope(texto: str) -> int:
    """Límite de tokens de audio (~12.5 por segundo): evita que el modelo siga generando sin parar.
    Calcula como si se hablara lento (8 letras por segundo) más 3 s de margen."""
    return int((len(texto) / 8 + 3) * 12.5)


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 4)
    SALIDA.mkdir(exist_ok=True)

    t0 = time.time()
    tts = Qwen3TTSModel.from_pretrained(MODELO, device_map="cuda:0" if torch.cuda.is_available() else "cpu",
                                         dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    print(f"Modelo {MODELO} cargado en {time.time() - t0:.0f} s")

    idiomas = tts._supported_languages_set() or set()
    idioma = "spanish" if "spanish" in idiomas else "Auto"
    print(f"Idiomas: {sorted(idiomas)} -> uso {idioma}")

    ref_wav = str(RAIZ / "dataset" / "referencia" / f"{REF}.wav")
    ref_txt = (RAIZ / "dataset" / "referencia" / f"{REF}.txt").read_text(encoding="utf-8").strip()
    t0 = time.time()
    prompt = tts.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=ref_txt)
    print(f"Voz de referencia procesada en {time.time() - t0:.0f} s")

    corto = MODELO.split("/")[-1].replace("Qwen3-TTS-12Hz-", "").lower()
    frases = [l.strip() for l in FRASES.read_text(encoding="utf-8").splitlines() if l.strip()]
    for i, frase in enumerate(frases, 1):
        t0 = time.time()
        wavs, sr = tts.generate_voice_clone(text=frase, language=idioma, voice_clone_prompt=prompt, max_new_tokens=tope(frase))
        destino = SALIDA / f"{FRASES.stem}_{corto}_{REF}_{i:02d}.wav"
        sf.write(destino, wavs[0], sr)
        dur = len(wavs[0]) / sr
        print(f"[{i}/{len(frases)}] {dur:.1f} s de audio en {time.time() - t0:.0f} s -> {destino.name}")


if __name__ == "__main__":
    main()
