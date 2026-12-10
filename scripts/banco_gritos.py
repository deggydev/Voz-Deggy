"""Arma un banco con los gritos de gol REALES de Deggy, para pegarlos en la narración.

Uso:  python scripts/banco_gritos.py
Busca en grabaciones/limpias/g11_gol_*.wav el tramo fuerte y sostenido más largo de cada grabación
(el "¡gooool!") y lo guarda en dataset/gritos/grito_NN.wav, con un pequeño fundido para que no "clickee".
Salida también: dataset/gritos/banco.json con la duración de cada grito (para elegir según el largo pedido).
"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "grabaciones" / "limpias"
SALIDA = RAIZ / "dataset" / "gritos"
VENTANA = 0.05


def tramos_fuertes(y: np.ndarray, sr: int):
    n = int(sr * VENTANA)
    k = len(y) // n
    db = 20 * np.log10(np.sqrt((y[: k * n].reshape(k, n) ** 2).mean(1)) + 1e-9)
    umbral = db.max() - 9  # "fuerte" = hasta 9 dB por debajo del pico de esa grabación
    fuerte = db > umbral
    # cierra huecos de hasta 0.15 s (respiraciones o variaciones dentro del mismo grito)
    for i in range(1, len(fuerte) - 3):
        if not fuerte[i] and fuerte[i - 1] and fuerte[i + 1: i + 4].any():
            fuerte[i] = True
    tramos, ini = [], None
    for i, f in enumerate(np.append(fuerte, False)):
        if f and ini is None:
            ini = i
        elif not f and ini is not None:
            tramos.append((ini * VENTANA, i * VENTANA, float(db[ini:i].mean())))
            ini = None
    return tramos


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    for viejo in SALIDA.glob("grito_*.wav"):
        viejo.unlink()
    banco = []
    for ruta in sorted(ENTRADA.glob("g11_gol_*.wav")):
        y, sr = sf.read(ruta, dtype="float32")
        for ini, fin, nivel in tramos_fuertes(y, sr):
            if fin - ini < 0.9:  # menos de ~1 s no es un grito largo
                continue
            a, b = max(0, int((ini - 0.12) * sr)), min(len(y), int((fin + 0.35) * sr))  # cola natural
            g = y[a:b].copy()
            f_in, f_out = int(0.02 * sr), int(0.25 * sr)
            g[:f_in] *= np.linspace(0, 1, f_in)
            g[-f_out:] *= np.linspace(1, 0, f_out)
            nombre = f"grito_{len(banco):02d}.wav"
            sf.write(SALIDA / nombre, g, sr)
            banco.append({"archivo": nombre, "origen": ruta.stem, "desde_s": round(ini, 2),
                          "duracion_s": round(len(g) / sr, 2), "nivel_db": round(nivel, 1)})
    (SALIDA / "banco.json").write_text(json.dumps(banco, indent=1, ensure_ascii=False), encoding="utf-8")
    for g in banco:
        print(f"{g['archivo']}  {g['duracion_s']:4.1f} s  de {g['origen']} (seg {g['desde_s']})  {g['nivel_db']} dB")
    print(f"{len(banco)} gritos -> {SALIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
