"""Mide qué tan pareja es una narración: volumen, tono (altura de la voz) y velocidad de cada frase.

Uso:  python scripts/medir_uniformidad.py salida/deggy_ep3_0*.wav
Cuanto más chica la "variación" entre frases, más uniforme suena. También mide los clips
de entrenamiento si se le pasa dataset/clips/*.wav, para comparar con tu voz real.
"""
import glob
import sys

import librosa
import numpy as np


def medir(ruta: str):
    y, sr = librosa.load(ruta, sr=16000)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=320)[0]
    voz = rms > max(rms.max() * 0.1, 1e-4)
    vol = 20 * np.log10(np.mean(rms[voz]) + 1e-9) if voz.any() else -99
    f0, sonora, _ = librosa.pyin(y, fmin=70, fmax=500, sr=sr, frame_length=1024, hop_length=320)
    f0 = f0[sonora & ~np.isnan(f0)]
    tono = float(np.median(f0)) if len(f0) else 0.0
    var_tono = float(np.std(12 * np.log2(f0 / tono))) if len(f0) > 5 else 0.0  # en semitonos
    return vol, tono, var_tono, len(y) / sr


def main() -> None:
    rutas = sorted(sum((glob.glob(p) for p in sys.argv[1:]), []))
    filas = [(r.split("/")[-1], *medir(r)) for r in rutas]
    print(f"{'archivo':32s} {'volumen dB':>10s} {'tono Hz':>8s} {'expresión st':>12s} {'dur s':>6s}")
    for f in filas:
        print(f"{f[0]:32s} {f[1]:10.1f} {f[2]:8.0f} {f[3]:12.1f} {f[4]:6.1f}")
    v = np.array([f[1] for f in filas]); t = np.array([f[2] for f in filas])
    print(f"\nVARIACIÓN entre frases -> volumen: ±{v.std():.1f} dB | tono: ±{12 * np.std(np.log2(t / np.median(t))):.1f} semitonos")


if __name__ == "__main__":
    main()
