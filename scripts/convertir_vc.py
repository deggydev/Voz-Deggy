"""Pasa los clips del relator a la voz de Deggy con Seed-VC (conversión de voz), conservando
la emoción, las pausas y los gritos del relato original.

Uso (en Docker): docker compose run --rm vc python scripts/convertir_vc.py
Variables de entorno:
  ENTRADA  carpeta con los clips (por defecto dataset/relatores/elegidos)
  VOZ      muestra de la voz de Deggy (por defecto dataset/referencia/voz_vc.wav, ~15–25 s)
  PASOS    pasos de difusión (por defecto 30; más = mejor y más lento)
  F0       true = modelo de canto 44 kHz, que respeta la entonación (mejor para gritos)
Salida: dataset/relatores/convertidos/<clip>.wav (24 kHz mono) + el mismo .txt del clip.
Salta los clips ya convertidos.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path("/proyecto")
ENTRADA = RAIZ / os.environ.get("ENTRADA", "dataset/relatores/elegidos")
VOZ = RAIZ / os.environ.get("VOZ", "dataset/referencia/voz_vc.wav")
SALIDA = RAIZ / "dataset" / "relatores" / "convertidos"
TMP = SALIDA / "_tmp"

sys.path.insert(0, "/seed-vc")
os.chdir("/seed-vc")  # Seed-VC busca configs/ y checkpoints/ en la carpeta actual
import torch  # noqa: E402
import inference as sv  # noqa: E402


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 4)
    SALIDA.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(
        source="", target=str(VOZ), output=str(TMP),
        diffusion_steps=int(os.environ.get("PASOS", "30")), length_adjust=1.0, inference_cfg_rate=0.7,
        f0_condition=os.environ.get("F0", "true").lower() == "true",
        auto_f0_adjust=True,  # lleva el tono del relator al rango de la voz de Deggy
        semi_tone_shift=0, checkpoint=None, config=None, fp16=False,
    )
    t0 = time.time()
    modelos = sv.load_models(args)
    sv.load_models = lambda _a: modelos  # cargar una sola vez para todos los clips
    print(f"Seed-VC cargado en {time.time() - t0:.0f} s (f0={args.f0_condition})", flush=True)

    clips = sorted(ENTRADA.glob("*.wav"))
    for n, clip in enumerate(clips, 1):
        destino = SALIDA / clip.name
        if destino.exists():
            continue
        t0 = time.time()
        args.source = str(clip)
        shutil.rmtree(TMP, ignore_errors=True)
        sv.main(args)
        salida = next(TMP.glob("*.wav"))
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(salida),
                        "-ac", "1", "-ar", "24000", str(destino)], check=True)
        txt = clip.with_suffix(".txt")
        if txt.exists():
            shutil.copy(txt, destino.with_suffix(".txt"))
        print(f"[{n}/{len(clips)}] {clip.name} en {time.time() - t0:.0f} s", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
