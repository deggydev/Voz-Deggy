"""Pone hinchada de fondo a una narración, como en una transmisión de verdad.

Uso:  python scripts/mezclar_hinchada.py salida/partido.wav --goles 123.9,195.9 [--salida salida/x.wav]
Hinchada: grabaciones/ambiente/hinchas.wav, o hinchas.mp3 (se convierte solo). Audio de uso interno.

Qué hace:
- Fondo de tribuna todo el partido, armado con trozos de distintas partes del audio (no se repite).
- "Ducking": la hinchada baja cuando habla el narrador y sube en las pausas.
- En cada gol (segundos donde empieza el grito) la tribuna explota: usa los momentos más fuertes
  del audio de hinchas, sube unos segundos y vuelve a su nivel.
- Entrada y salida suaves. Exporta WAV estéreo 44.1 kHz y MP3.
"""
import argparse
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

RAIZ = Path(__file__).resolve().parent.parent
HINCHAS = RAIZ / "grabaciones" / "ambiente" / "hinchas.wav"
SR = 44100
INTRO, OUTRO = 2.5, 4.0


def db2lin(db: float) -> float:
    return 10 ** (db / 20)


def rms_db(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)


def envolvente(x: np.ndarray, sr: int, ventana: float = 0.05) -> np.ndarray:
    """dB por ventana, devuelto a resolución de muestra."""
    n = int(sr * ventana)
    k = int(np.ceil(len(x) / n))
    pad = np.pad(x, (0, k * n - len(x)))
    db = 20 * np.log10(np.sqrt((pad.reshape(k, n) ** 2).mean(1)) + 1e-9)
    return np.repeat(db, n)[: len(x)]


def suavizar(g: np.ndarray, sr: int, ataque: float, caida: float) -> np.ndarray:
    """Suaviza una curva de ganancia: baja rápido (ataque) y sube lento (caída)."""
    paso = 64
    g_sub = g[::paso]
    a, c = np.exp(-paso / (ataque * sr)), np.exp(-paso / (caida * sr))
    out = np.empty_like(g_sub)
    v = g_sub[0]
    for i, x in enumerate(g_sub):
        coef = a if x < v else c
        v = coef * v + (1 - coef) * x
        out[i] = v
    return np.repeat(out, paso)[: len(g)]


def leer_hinchas():
    """Si solo está el MP3 (como viene en el ZIP), lo convierte una vez a WAV para leerlo por trozos."""
    if not HINCHAS.exists():
        mp3 = HINCHAS.with_suffix(".mp3")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-ac", "2", "-ar", str(SR), str(HINCHAS)],
                       check=True)
    info = sf.info(HINCHAS)
    return info.frames / info.samplerate


def trozo(inicio: float, dur: float) -> np.ndarray:
    y, _ = sf.read(HINCHAS, start=int(inicio * SR), frames=int(dur * SR), dtype="float32", always_2d=True)
    return y


def momentos_fuertes(total: float, cuantos: int = 8) -> list:
    """Segundos del audio de hinchas donde la tribuna está más fuerte (gritos de verdad)."""
    y, _ = librosa.load(HINCHAS, sr=8000, mono=True)
    db = 20 * np.log10(np.sqrt((y[: len(y) // 8000 * 8000].reshape(-1, 8000) ** 2).mean(1)) + 1e-9)
    picos = []
    for i in np.argsort(db)[::-1]:
        if all(abs(i - p) > 60 for p in picos) and 5 < i < total - 15:
            picos.append(int(i))
        if len(picos) == cuantos:
            break
    return picos


def cama(dur: float, total_h: float, rng) -> np.ndarray:
    """Fondo continuo hecho con trozos de ~30 s de distintas partes, unidos con fundidos de 2 s."""
    trozo_s, cruce = 30.0, 2.0
    n_cruce = int(cruce * SR)
    salida = np.zeros((0, 2), dtype=np.float32)
    while len(salida) < dur * SR:
        t = trozo(rng.uniform(10, total_h - trozo_s - 10), trozo_s)
        t = t / db2lin(rms_db(t)) * db2lin(-24)  # todos los trozos al mismo nivel
        if len(salida) == 0:
            salida = t
        else:
            f = np.linspace(0, 1, n_cruce)[:, None]
            mezcla = salida[-n_cruce:] * (1 - f) + t[:n_cruce] * f
            salida = np.concatenate([salida[:-n_cruce], mezcla, t[n_cruce:]])
    return salida[: int(dur * SR)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("narracion")
    ap.add_argument("--goles", default="", help="segundos donde empieza cada grito de gol, separados por coma")
    ap.add_argument("--salida", default=None)
    ap.add_argument("--fondo", type=float, default=-30.0, help="nivel de la hinchada mientras hablas (dB)")
    ap.add_argument("--pausas", type=float, default=-24.0, help="nivel de la hinchada en las pausas (dB)")
    ap.add_argument("--gol", type=float, default=-15.0, help="nivel de la tribuna en el gol (dB)")
    ap.add_argument("--semilla", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.semilla)

    voz, sr_v = librosa.load(RAIZ / args.narracion, sr=SR, mono=True)
    voz = np.pad(voz, (int(INTRO * SR), int(OUTRO * SR)))
    n = len(voz)
    total_h = leer_hinchas()

    # 1) cama de tribuna con ducking según la voz
    fondo = cama(n / SR, total_h, rng)
    habla = envolvente(voz, SR) > -40
    objetivo = np.where(habla, args.fondo, args.pausas)
    ganancia = db2lin(suavizar(objetivo, SR, ataque=0.08, caida=0.6) - (-24.0))
    fondo = fondo * ganancia[:, None]

    # 2) explosión de la tribuna en cada gol
    picos = momentos_fuertes(total_h)
    for k, t_gol in enumerate(float(x) for x in args.goles.split(",") if x.strip()):
        t = INTRO + t_gol
        p = picos[k % len(picos)]
        dur = 11.0
        roar = trozo(max(0, p - 1.5), dur)
        roar = roar / db2lin(rms_db(roar)) * db2lin(args.gol)
        sube, baja = int(0.4 * SR), int(4.0 * SR)
        env = np.ones(len(roar))
        env[:sube] = np.linspace(0, 1, sube)
        env[-baja:] = np.linspace(1, 0, baja)
        a = int((t - 0.3) * SR)
        b = min(n, a + len(roar))
        fondo[a:b] += roar[: b - a] * env[: b - a, None]
        # durante la explosión la cama de fondo no se baja por la voz
        fondo[a:b] *= 1.0

    # 3) entrada y salida suaves de la hinchada
    fi, fo = int(INTRO * SR), int(OUTRO * SR)
    fondo[:fi] *= np.linspace(0, 1, fi)[:, None]
    fondo[-fo:] *= np.linspace(1, 0, fo)[:, None]

    mezcla = fondo + voz[:, None] * db2lin(0.0)
    pico = np.abs(mezcla).max()
    if pico > db2lin(-1.0):
        mezcla *= db2lin(-1.0) / pico
    salida = RAIZ / (args.salida or args.narracion.replace(".wav", "_con_hinchada.wav"))
    sf.write(salida, mezcla, SR)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(salida), "-b:a", "192k",
                    str(salida.with_suffix(".mp3"))], check=True)
    print(f"Listo -> {salida.relative_to(RAIZ)} (+ .mp3)  {n / SR:.0f} s, goles en {args.goles or 'ninguno'}")


if __name__ == "__main__":
    main()
