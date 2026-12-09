"""Busca en una transcripción el tramo más FLUIDO (sin pausas largas) para usarlo de muestra.

Uso: python scripts/elegir_referencia.py <nombre_grabacion> <ref_salida> [min_s] [max_s]
Ej.: python scripts/elegir_referencia.py g03_larga ref_02 12 20
Corta en silencios entre palabras, puntúa por: pocas pausas > 0.5 s, más palabras por segundo
y buena confianza de Whisper. Escribe dataset/referencia/<ref>.wav y .txt.
"""
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def main() -> None:
    nombre, ref = sys.argv[1], sys.argv[2]
    min_s = float(sys.argv[3]) if len(sys.argv) > 3 else 12
    max_s = float(sys.argv[4]) if len(sys.argv) > 4 else 20
    segs = json.loads((RAIZ / "dataset" / "transcripciones" / f"{nombre}.json").read_text(encoding="utf-8"))
    pal = [w for s in segs for w in s["palabras"]]

    # Puntos de corte posibles: después de una palabra seguida de un silencio >= 0.25 s.
    cortes = [i for i in range(len(pal) - 1) if pal[i + 1]["i"] - pal[i]["f"] >= 0.25]
    mejor = None
    for a_idx, a in enumerate([-1] + cortes):
        ini = pal[a + 1]["i"]
        for b in cortes[a_idx:] + [len(pal) - 1]:
            fin = pal[b]["f"]
            dur = fin - ini
            if dur < min_s:
                continue
            if dur > max_s:
                break
            tramo = pal[a + 1 : b + 1]
            huecos = [tramo[k + 1]["i"] - tramo[k]["f"] for k in range(len(tramo) - 1)]
            pausas = sum(1 for h in huecos if h > 0.5)
            pausa_max = max(huecos, default=0)
            ritmo = len(tramo) / dur
            conf = sum(w["conf"] for w in tramo) / len(tramo)
            puntaje = ritmo * 1.0 + conf * 2 - pausas * 1.5 - max(0, pausa_max - 0.6) * 2
            if mejor is None or puntaje > mejor[0]:
                mejor = (puntaje, ini, fin, tramo, pausas, pausa_max, ritmo)

    puntaje, ini, fin, tramo, pausas, pausa_max, ritmo = mejor
    texto = "".join(w["p"] for w in tramo).strip()
    dest = RAIZ / "dataset" / "referencia"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{max(0, ini - 0.15):.2f}",
         "-to", f"{fin + 0.25:.2f}", "-i", str(RAIZ / "grabaciones" / "limpias" / f"{nombre}.wav"),
         "-af", "afade=t=in:d=0.05,areverse,afade=t=in:d=0.08,areverse", str(dest / f"{ref}.wav")],
        check=True,
    )
    (dest / f"{ref}.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"{ref}: {ini:.1f}-{fin:.1f} s ({fin - ini:.1f} s), {ritmo:.1f} palabras/s, "
          f"pausas>0.5s: {pausas}, pausa máx {pausa_max:.2f} s")
    print(f"Texto: {texto}")


if __name__ == "__main__":
    main()
