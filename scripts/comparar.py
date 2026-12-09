"""Genera la MISMA frase con varias combinaciones para escucharlas y escoger.

Combinaciones: modelo (0.6B / 1.7B) x muestra (ref_*) x modo
  - icl:   copia timbre + ritmo de la muestra (necesita el texto de la muestra)
  - xvec:  copia solo el timbre (más fluido, menos "calcado")
Salida: salida/comparar/<modelo>_<ref>_<modo>.wav y resumen.txt con tiempos.

Variables: MODELOS="0.6B,1.7B"  REFS="ref_01,ref_02"  MODOS="icl,xvec"  FRASE="..."
"""
import gc
import os
import time
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "salida" / "comparar"
FRASE = os.environ.get(
    "FRASE",
    "A ver, o sea, una API es como un mozo en un restaurante, ¿no? Tú le pides algo, "
    "él va a la cocina y te lo trae. Así de simple, ¿ya?",
)
MODELOS = os.environ.get("MODELOS", "0.6B,1.7B").split(",")
REFS = os.environ.get("REFS", "ref_01,ref_02").split(",")
MODOS = os.environ.get("MODOS", "icl,xvec").split(",")


def cargar(tam: str) -> Qwen3TTSModel:
    # 1.7B en float32 no entra en los 8 GB de Docker: va en bfloat16.
    dtype = torch.bfloat16 if (torch.cuda.is_available() or tam != "0.6B") else torch.float32
    return Qwen3TTSModel.from_pretrained(f"Qwen/Qwen3-TTS-12Hz-{tam}-Base", device_map="cuda:0" if torch.cuda.is_available() else "cpu", dtype=dtype)


def tope(texto: str) -> int:
    """Límite de tokens de audio (~12.5 por segundo): evita que el modelo siga generando sin parar.
    Calcula como si se hablara lento (8 letras por segundo) más 3 s de margen."""
    return int((len(texto) / 8 + 3) * 12.5)


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 4)
    SALIDA.mkdir(parents=True, exist_ok=True)
    resumen = [f"Frase: {FRASE}", ""]
    for tam in MODELOS:
        t0 = time.time()
        tts = cargar(tam)
        print(f"== Modelo {tam} cargado en {time.time() - t0:.0f} s", flush=True)
        for ref in REFS:
            wav = str(RAIZ / "dataset" / "referencia" / f"{ref}.wav")
            txt = (RAIZ / "dataset" / "referencia" / f"{ref}.txt").read_text(encoding="utf-8").strip()
            for modo in MODOS:
                t0 = time.time()
                prompt = tts.create_voice_clone_prompt(
                    ref_audio=wav, ref_text=txt, x_vector_only_mode=(modo == "xvec")
                )
                wavs, sr = tts.generate_voice_clone(text=FRASE, language="spanish", voice_clone_prompt=prompt, max_new_tokens=tope(FRASE))
                nombre = f"{tam.lower()}_{ref}_{modo}.wav"
                sf.write(SALIDA / nombre, wavs[0], sr)
                linea = f"{nombre}: {len(wavs[0]) / sr:.1f} s de audio en {time.time() - t0:.0f} s"
                print(linea, flush=True)
                resumen.append(linea)
                (SALIDA / "resumen.txt").write_text("\n".join(resumen), encoding="utf-8")
        del tts
        gc.collect()


if __name__ == "__main__":
    main()
