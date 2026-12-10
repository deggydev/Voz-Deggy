"""Arma el dataset de entrenamiento a partir de las grabaciones limpias y sus transcripciones.

Uso (dentro del contenedor):  python scripts/armar_dataset.py
Entrada:  grabaciones/limpias/<nombre>.wav  +  dataset/transcripciones/<nombre>.json
Salida:   dataset/clips/<nombre>_NNNN.wav  y  dataset/train_raw.jsonl  (formato del fine-tuning de Qwen3-TTS)

Qué hace:
- Corta en clips de 3 a 12 s usando las pausas entre palabras (tiempos por palabra de Whisper).
- Descarta clips donde el filtro de ruido de Windows cortó la voz (tramos de silencio digital
  dentro del clip). Pasó en g07, g08 y g09, antes de apagar la supresión de ruido.
- Corrige nombres que Whisper escribe mal (dataset/correcciones.txt).
- Escribe los alargues según lo que dura cada palabra: un "gol" de 3 s queda "gooooool".
"""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

RAIZ = Path(__file__).resolve().parent.parent
LIMPIAS = RAIZ / "grabaciones" / "limpias"
TRANS = RAIZ / "dataset" / "transcripciones"
CLIPS = RAIZ / "dataset" / "clips"
SALIDA = RAIZ / "dataset" / "train_raw.jsonl"
CORRECCIONES = RAIZ / "dataset" / "correcciones.txt"
REF = "dataset/referencia/ref_jugada.wav"  # misma referencia para todos (recomendación de Qwen)

# Todas las de fútbol: g04 en adelante (g01-g03 son de habla normal, no de narración).
GRABACIONES = sorted(p.stem for p in LIMPIAS.glob("g*.wav")
                     if p.stem[:3] >= "g04" and (TRANS / f"{p.stem}.json").exists())
REPETIR_GOL = 3  # los clips con gol se repiten: son pocos y es lo que más cuesta aprender
CON_CORTES = {"g07_futbol", "g08_futbol", "g09_futbol_cortes"}

MIN_S, OBJ_S, MAX_S = 2.0, 8.0, 12.0
PAUSA_CORTE = 0.30      # pausa mínima entre palabras para poder cortar ahí
MARGEN_INI, MARGEN_FIN = 0.08, 0.20
CONF_MIN = 0.45         # confianza media mínima de Whisper en el clip
VOCALES = "aeiouáéíóú"

CORRECCIONES_BASE = """\
# palabra_mal = palabra_bien   (una por línea; sin distinguir mayúsculas)
víncula = Advíncula
vínculas = Advíncula
galese = Gallese
bayer = Bayern
munich = Múnich
"""


def cargar_correcciones() -> dict:
    if not CORRECCIONES.exists():
        CORRECCIONES.write_text(CORRECCIONES_BASE, encoding="utf-8")
    tabla = {}
    for linea in CORRECCIONES.read_text(encoding="utf-8").splitlines():
        linea = linea.split("#")[0].strip()
        if "=" in linea:
            mal, bien = (x.strip() for x in linea.split("=", 1))
            tabla[mal.lower()] = bien
    return tabla


def db_por_ventana(audio: np.ndarray, sr: int, ventana: float = 0.05) -> np.ndarray:
    n = int(sr * ventana)
    k = len(audio) // n
    bloques = audio[: k * n].reshape(k, n)
    rms = np.sqrt(np.mean(bloques ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms)


def tiene_corte(db: np.ndarray, ini: float, fin: float, ventana: float = 0.05) -> bool:
    """La voz fue cortada por el filtro: pasa de sonar fuerte a silencio digital (< -90 dB)
    de golpe, sin apagarse. Una pausa natural baja de a pocos y no cuenta."""
    a, b = max(1, int(ini / ventana)), int((fin + 0.3) / ventana)
    for k in range(a, min(b, len(db))):
        if db[k] < -90 and db[k - 1] > -40:
            return True
    return False


def voz_real(db: np.ndarray, ini: float, fin: float, ventana: float = 0.05) -> float:
    """Segundos en que la voz suena de verdad dentro de [ini, fin] (Whisper a veces le
    suma a la palabra la pausa que viene después)."""
    tramo = db[int(ini / ventana): int(fin / ventana) + 1]
    if len(tramo) == 0:
        return 0.0
    umbral = max(-42.0, tramo.max() - 18.0)
    return float((tramo > umbral).sum() * ventana)


def alargar(palabra: str, dur: float) -> str:
    """Si la palabra dura mucho más de lo normal, repite su última vocal (gol -> gooool)."""
    limpia = re.sub(r"[^\wáéíóúñü]", "", palabra.lower())
    if not limpia or not any(c in VOCALES for c in limpia):
        return palabra
    esperada = 0.065 * len(limpia) + 0.12
    if dur < max(0.85, 2.5 * esperada):
        return palabra
    extra = int(min(14, max(2, round((dur - esperada) / 0.15))))
    # posición de la última vocal dentro de la palabra original
    for i in range(len(palabra) - 1, -1, -1):
        if palabra[i].lower() in VOCALES:
            return palabra[: i + 1] + palabra[i] * extra + palabra[i + 1:]
    return palabra


def corregir(palabra: str, tabla: dict) -> str:
    m = re.match(r"^([¡¿\"'(]*)(.*?)([.,;:!?\"')]*)$", palabra)
    pre, nucleo, pos = m.groups()
    bien = tabla.get(nucleo.lower())
    if bien is None:
        return palabra
    if nucleo[:1].isupper():
        bien = bien[:1].upper() + bien[1:]
    return pre + bien + pos


def palabras_de(nombre: str) -> list:
    datos = json.loads((TRANS / f"{nombre}.json").read_text(encoding="utf-8"))
    palabras, previo = [], None
    for seg in datos:
        # Whisper a veces repite el mismo segmento (alucinación): se descarta
        if seg["texto"] == previo:
            continue
        previo = seg["texto"]
        for w in seg["palabras"]:
            if w["f"] > w["i"]:
                palabras.append(w)
    return palabras


def agrupar(palabras: list) -> list:
    """Agrupa palabras en clips: corta en pausas, apuntando a ~8 s y nunca más de 12 s."""
    clips, actual = [], []
    for i, w in enumerate(palabras):
        if actual:
            dur = w["f"] - actual[0]["i"]
            pausa = w["i"] - actual[-1]["f"]
            largo = actual[-1]["f"] - actual[0]["i"]
            if dur > MAX_S or (pausa >= PAUSA_CORTE and largo >= OBJ_S) or pausa >= 1.5:
                clips.append(actual)
                actual = []
        actual.append(w)
    if actual:
        clips.append(actual)
    return clips


def main() -> None:
    tabla = cargar_correcciones()
    CLIPS.mkdir(parents=True, exist_ok=True)
    for viejo in CLIPS.glob("*.wav"):
        viejo.unlink()
    filas, resumen, alargadas = [], [], []
    for nombre in GRABACIONES:
        audio, sr = sf.read(LIMPIAS / f"{nombre}.wav", dtype="float32")
        assert sr == 24000, f"{nombre}: se esperaba 24 kHz"
        db = db_por_ventana(audio, sr)
        total = len(audio) / sr
        motivos = {"corto": 0, "largo": 0, "corte_filtro": 0, "confianza": 0}
        n_ok, seg_ok = 0, 0.0
        for grupo in agrupar(palabras_de(nombre)):
            ini = max(0.0, grupo[0]["i"] - MARGEN_INI)
            fin = min(total, grupo[-1]["f"] + MARGEN_FIN)
            dur = fin - ini
            if dur < MIN_S:
                motivos["corto"] += 1
                continue
            if dur > MAX_S + 1:
                motivos["largo"] += 1
                continue
            if np.mean([w["conf"] for w in grupo]) < CONF_MIN:
                motivos["confianza"] += 1
                continue
            if nombre in CON_CORTES and tiene_corte(db, ini, fin):
                motivos["corte_filtro"] += 1
                continue
            textos = []
            for w in grupo:
                p = corregir(w["p"].strip(), tabla)
                sonando = voz_real(db, w["i"], w["f"])
                nueva = alargar(p, sonando) if w["conf"] >= 0.3 else p
                if nueva != p:
                    alargadas.append(f"{nombre} {w['i']:.1f}s  {p} -> {nueva}  (suena {sonando:.1f} s)")
                textos.append(nueva)
            texto = unicodedata.normalize("NFC", " ".join(textos))
            ruta = CLIPS / f"{nombre}_{n_ok:04d}.wav"
            sf.write(ruta, audio[int(ini * sr): int(fin * sr)], sr)
            fila = {"audio": f"dataset/clips/{ruta.name}", "text": texto, "ref_audio": REF}
            filas += [fila] * (REPETIR_GOL if re.search(r"\bgo+l", texto.lower()) else 1)
            n_ok += 1
            seg_ok += dur
        resumen.append(f"{nombre:20s} {n_ok:4d} clips  {seg_ok / 60:5.1f} min   descartados: {motivos}")

    with open(SALIDA, "w", encoding="utf-8") as f:
        for fila in filas:
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")
    print("\n".join(resumen))
    unicos = {x["audio"] for x in filas}
    total_min = sum(sf.info(RAIZ / a).duration for a in unicos) / 60
    goles = sum(1 for a in unicos if any(re.search(r"\bgo+l", x["text"].lower()) for x in filas if x["audio"] == a))
    print(f"\nTOTAL: {len(unicos)} clips distintos ({goles} con gol, repetidos x{REPETIR_GOL}), "
          f"{total_min:.1f} min, {len(filas)} filas -> {SALIDA.relative_to(RAIZ)}")
    print(f"\nPalabras alargadas ({len(alargadas)}), ejemplos:")
    print("\n".join(alargadas[:40]))


if __name__ == "__main__":
    main()
