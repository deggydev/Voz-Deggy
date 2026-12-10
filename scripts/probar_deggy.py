"""Prueba el modelo entrenado con frases de narración de fútbol.

Uso (contenedor voz-deggy:train, con GPU):
    python scripts/probar_deggy.py ETIQUETA [--frases textos/prueba_futbol.txt] [--temp 0.9]
                                   [--ref dataset/clips/xxx.wav]
- Sin --ref: usa modelos/deggy-tts (hablante "deggy" guardado en el modelo).
- Con --ref: usa modelos/deggy-tts-base (mismo entrenamiento, modo clonación) y copia el tono y la
  energía de ese clip tuyo en TODAS las frases, para que suenen parejas.
- --temp: cuánto "improvisa" el modelo. Más bajo = más parejo, pero más plano si se baja demasiado.
Salida: salida/deggy_<etiqueta>_NN.wav y salida/deggy_<etiqueta>_todo.wav (todo seguido).
"""
import argparse
import json
import re
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "salida"


def tope(texto: str) -> int:
    """Límite de tokens de audio (~12.5 por segundo), con margen extra por los alargues."""
    return int((len(texto) / 7 + 4) * 12.5)


def puntaje(wav: np.ndarray, sr: int, texto: str, tono_obj: float) -> tuple:
    """Qué tan lejos está una versión del tono de relator buscado (menos = mejor).
    Mira el tono mediano (en semitonos respecto al objetivo) y que la duración sea normal para el texto."""
    y = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    f0, sonora, _ = librosa.pyin(y, fmin=70, fmax=500, sr=16000, frame_length=1024, hop_length=320)
    f0 = f0[sonora & ~np.isnan(f0)]
    if len(f0) < 10:
        return 99.0, 0.0
    tono = float(np.median(f0))
    dist = abs(12 * np.log2(tono / tono_obj))
    dur, esperada = len(wav) / sr, len(texto) / 15.0  # ~15 letras por segundo narrando
    if dur < 0.6 * esperada or dur > 1.8 * esperada:
        dist += 6  # se comió o estiró demasiado el texto
    return dist, tono


def nivelar(wav: np.ndarray, db: float = -20.0) -> np.ndarray:
    """Mismo volumen para todas las frases (medido solo donde hay voz)."""
    rms = librosa.feature.rms(y=wav, frame_length=1024, hop_length=256)[0]
    voz = rms[rms > rms.max() * 0.1]
    ganancia = 10 ** ((db - 20 * np.log10(np.mean(voz) + 1e-9)) / 20)
    return np.clip(wav * ganancia, -0.99, 0.99).astype(np.float32)


# "¡Goooool!" con 3 o más letras alargadas -> se pega un grito real de Deggy (dataset/gritos).
GOL = re.compile(r"¡*\s*g(?:o{3,}|a{3,})l*\s*[!¡.,…]*", re.IGNORECASE)


class BancoGritos:
    """Gritos de gol reales, elegidos por largo: más letras alargadas en el texto = grito más largo."""

    def __init__(self) -> None:
        carpeta = RAIZ / "dataset" / "gritos"
        lista = json.loads((carpeta / "elegidos.json").read_text(encoding="utf-8-sig"))
        self.gritos = sorted(((g["duracion_s"], carpeta / g["archivo"]) for g in lista), key=lambda x: x[0])
        self.usados: dict = {}

    def elegir(self, marca: str) -> np.ndarray:
        letras = max(len(m) for m in re.findall(r"o+|a+", marca.lower()))
        objetivo = 2.0 if letras <= 5 else 4.0 if letras <= 9 else 6.0  # segundos
        cerca = sorted(self.gritos, key=lambda g: abs(g[0] - objetivo))[:3]
        # rota entre los 3 más cercanos para no repetir siempre el mismo grito
        k = self.usados.get(objetivo, 0)
        self.usados[objetivo] = k + 1
        y, _ = sf.read(cerca[k % len(cerca)][1], dtype="float32")
        return nivelar(y, -16.0)  # el grito va un poco más fuerte que la narración


def partes(frase: str) -> list:
    """Divide la frase en trozos de texto y marcas de gol: ["Tira por el medio...", GOL, "¡Qué golazo!"]."""
    salida, pos = [], 0
    for m in GOL.finditer(frase):
        if frase[pos:m.start()].strip():
            salida.append(("texto", frase[pos:m.start()].strip()))
        salida.append(("gol", m.group()))
        pos = m.end()
    if frase[pos:].strip():
        salida.append(("texto", frase[pos:].strip()))
    return salida


def texto_de_clip(ref: Path) -> str:
    for linea in (RAIZ / "dataset" / "train_raw.jsonl").read_text(encoding="utf-8").splitlines():
        fila = json.loads(linea)
        if Path(fila["audio"]).name == ref.name:
            return fila["text"]
    txt = ref.with_suffix(".txt")
    return txt.read_text(encoding="utf-8").strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etiqueta")
    ap.add_argument("--frases", default=str(RAIZ / "textos" / "prueba_futbol.txt"))
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--semilla", type=int, default=1234)
    ap.add_argument("--versiones", type=int, default=1, help="versiones por frase; se queda con la más pareja")
    ap.add_argument("--tono", type=float, default=150.0, help="tono objetivo en Hz (tu narración: ~125-190)")
    ap.add_argument("--sin-gritos", action="store_true", help="no pegar gritos reales: el modelo lo intenta solo")
    args = ap.parse_args()

    frases = [l.strip() for l in Path(args.frases).read_text(encoding="utf-8").splitlines() if l.strip()]
    SALIDA.mkdir(exist_ok=True)
    modelo = RAIZ / "modelos" / ("deggy-tts-base" if args.ref else "deggy-tts")
    t0 = time.time()
    tts = Qwen3TTSModel.from_pretrained(str(modelo), device_map="cuda:0", dtype=torch.bfloat16,
                                        attn_implementation="sdpa")
    print(f"Modelo {modelo.name} cargado en {time.time() - t0:.0f} s", flush=True)
    muestreo = dict(temperature=args.temp, top_k=50, subtalker_temperature=args.temp, subtalker_top_k=50)
    prompt = None
    if args.ref:
        ref = RAIZ / args.ref
        prompt = tts.create_voice_clone_prompt(ref_audio=str(ref), ref_text=texto_de_clip(ref))
    banco = None if args.sin_gritos else BancoGritos()

    def hablar(texto: str):
        mejor = None
        for v in range(args.versiones):
            torch.manual_seed(args.semilla + 1000 * v)
            if prompt is None:
                wavs, sr_ = tts.generate_custom_voice(text=texto, speaker="deggy", max_new_tokens=tope(texto),
                                                      **muestreo)
            else:
                wavs, sr_ = tts.generate_voice_clone(text=texto, voice_clone_prompt=prompt,
                                                     max_new_tokens=tope(texto), **muestreo)
            p, tono = puntaje(wavs[0], sr_, texto, args.tono) if args.versiones > 1 else (0.0, 0.0)
            if mejor is None or p < mejor[0]:
                mejor = (p, tono, wavs[0])
        return nivelar(mejor[2]), mejor[1]

    todo, sr = [], 24000
    for i, frase in enumerate(frases, 1):
        t = time.time()
        trozos = partes(frase) if banco else [("texto", frase)]
        audios, tonos = [], []
        for tipo, contenido in trozos:
            if tipo == "gol":
                audios.append(banco.elegir(contenido))
            else:
                a, tono = hablar(contenido)
                audios.append(a)
                tonos.append(tono)
            audios.append(np.zeros(int(0.12 * sr), dtype=np.float32))
        wav = np.concatenate(audios[:-1])
        mejor = (0, float(np.mean(tonos)) if tonos else 0.0)
        ruta = SALIDA / f"deggy_{args.etiqueta}_{i:02d}.wav"
        sf.write(ruta, wav, sr)
        todo += [wav, np.zeros(int(0.35 * sr), dtype=np.float32)]
        print(f"[{i}/{len(frases)}] {len(wav) / sr:.1f} s, tono {mejor[1]:.0f} Hz, en {time.time() - t:.0f} s "
              f"-> {ruta.name}", flush=True)
    sf.write(SALIDA / f"deggy_{args.etiqueta}_todo.wav", np.concatenate(todo), sr)
    print(f"Todo junto -> salida/deggy_{args.etiqueta}_todo.wav")


if __name__ == "__main__":
    main()
