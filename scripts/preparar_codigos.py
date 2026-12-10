"""Paso 2 del fine-tuning: convierte cada clip en "códigos de sonido" (audio_codes) del tokenizer de Qwen3-TTS.

Uso (contenedor voz-deggy:train, con GPU):  python scripts/preparar_codigos.py
Entrada:  dataset/train_raw.jsonl   Salida: dataset/train_codes.jsonl
Basado en finetuning/prepare_data.py de QwenLM/Qwen3-TTS (Apache-2.0). Cambios: usa el tokenizer
que ya viene dentro del modelo base (sin descargar otro) y lotes chicos para la GPU de 4 GB.
"""
import glob
import json
from pathlib import Path

import torch
from qwen_tts import Qwen3TTSTokenizer

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "dataset" / "train_raw.jsonl"
SALIDA = RAIZ / "dataset" / "train_codes.jsonl"
LOTE = 4


def main() -> None:
    base = glob.glob(str(RAIZ / "modelos/hf/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots/*/"))[0]
    tok = Qwen3TTSTokenizer.from_pretrained(str(Path(base) / "speech_tokenizer"), device_map="cuda:0")
    filas = [json.loads(l) for l in ENTRADA.read_text(encoding="utf-8").splitlines() if l.strip()]
    with open(SALIDA, "w", encoding="utf-8") as f:
        for i in range(0, len(filas), LOTE):
            lote = filas[i:i + LOTE]
            with torch.inference_mode():
                res = tok.encode([str(RAIZ / x["audio"]) for x in lote])
            for fila, cod in zip(lote, res.audio_codes):
                fila["audio_codes"] = cod.cpu().tolist()
                f.write(json.dumps(fila, ensure_ascii=False) + "\n")
            print(f"{min(i + LOTE, len(filas))}/{len(filas)}", flush=True)
    print(f"listo -> {SALIDA.relative_to(RAIZ)}  (memoria GPU máx: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB)")


if __name__ == "__main__":
    main()
