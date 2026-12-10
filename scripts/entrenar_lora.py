"""Paso 3 del fine-tuning: entrena la voz de Deggy en Qwen3-TTS 0.6B con LoRA, para que entre en 4 GB.

Uso (contenedor voz-deggy:train, con GPU):
    python scripts/entrenar_lora.py [--epocas 8] [--lr 2e-4] [--rango 32]
    python scripts/entrenar_lora.py --exportar 5      # arma el modelo final con el adaptador de la época 5

Entrada:  dataset/train_codes.jsonl (paso 2)
Salida:   modelos/deggy_lora/epoca-N/  (adaptadores, ~50 MB c/u)  y  modelos/deggy-tts/  (modelo final)

Basado en finetuning/sft_12hz.py de QwenLM/Qwen3-TTS (Apache-2.0). Cambios para la GPU de 4 GB:
- En vez de entrenar los 915 M de parámetros, se congelan y solo se entrenan adaptadores LoRA
  en las capas de atención y MLP del talker y del code_predictor (~1-2 % del modelo).
- Atención "sdpa" (no hace falta flash-attn), lote 1 con acumulación de gradiente.
- Separa unos clips para validar y guarda el adaptador de cada época, para elegir la mejor de oído.
- El modelo final queda en modo "custom_voice" con el hablante "deggy" (igual que el script oficial).
"""
import argparse
import glob
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from transformers import AutoConfig

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts" / "qwen_ft"))
from dataset import TTSDataset  # noqa: E402  (código oficial de Qwen)
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel  # noqa: E402

DATOS = RAIZ / "dataset" / "train_codes.jsonl"
SALIDA_LORA = RAIZ / "modelos" / "deggy_lora"
SALIDA_MODELO = RAIZ / "modelos" / "deggy-tts"
HABLANTE = "deggy"
SPK_ID = 3000
OBJETIVO = (r"talker\.(model|code_predictor\.model)\.layers\.\d+\."
            r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)")


def ruta_base() -> str:
    """Modelo base de Qwen en modelos/hf; si no está (máquina nueva), lo descarga (~2.4 GB)."""
    hallado = glob.glob(str(RAIZ / "modelos/hf/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots/*/"))
    if hallado:
        return hallado[0]
    from huggingface_hub import snapshot_download
    return snapshot_download("Qwen/Qwen3-TTS-12Hz-0.6B-Base", cache_dir=str(RAIZ / "modelos/hf/hub"))


def cargar(rango: int, alfa: int, dropout: float = 0.05):
    base = ruta_base()
    tts = Qwen3TTSModel.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa")
    modelo = tts.model
    for p in modelo.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=rango, lora_alpha=alfa, lora_dropout=dropout, target_modules=OBJETIVO, bias="none")
    inject_adapter_in_model(cfg, modelo)
    for n, p in modelo.named_parameters():
        if "lora_" in n:
            p.requires_grad_(True)
            p.data = p.data.float()  # adaptadores en fp32: más estables, pesan poco
    return tts, modelo, base


def paso(modelo, lote, dispositivo):
    """Misma cuenta que el script oficial (sft_12hz.py)."""
    input_ids = lote["input_ids"].to(dispositivo)
    codec_ids = lote["codec_ids"].to(dispositivo)
    ref_mels = lote["ref_mels"].to(dispositivo)
    text_mask = lote["text_embedding_mask"].to(dispositivo)
    codec_emb_mask = lote["codec_embedding_mask"].to(dispositivo)
    attention_mask = lote["attention_mask"].to(dispositivo)
    labels = lote["codec_0_labels"].to(dispositivo)
    codec_mask = lote["codec_mask"].to(dispositivo)

    with torch.no_grad():
        spk = modelo.speaker_encoder(ref_mels.to(torch.bfloat16)).detach()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # En el 0.6B el texto (2048) se proyecta al tamaño del talker (1024), igual que al generar.
        emb = modelo.talker.text_projection(modelo.talker.model.text_embedding(input_ids[:, :, 0])) * text_mask
        emb_codec = modelo.talker.model.codec_embedding(input_ids[:, :, 1]) * codec_emb_mask
        emb_codec[:, 6, :] = spk
        emb = emb + emb_codec
        for i in range(1, 16):
            e = modelo.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
            emb = emb + e * codec_mask.unsqueeze(-1)
        # OJO: el script oficial pasa emb[:, :-1] y labels[:, 1:], pero la pérdida de transformers
        # (ForCausalLMLoss) YA corre las etiquetas una posición: quedaba corrida dos veces y el modelo
        # aprendía a predecir dos pasos adelante (salía ruido). Aquí va sin correr.
        out = modelo.talker(inputs_embeds=emb, attention_mask=attention_mask, labels=labels,
                            output_hidden_states=True)
        h = out.hidden_states[0][-1]
        # Los códigos 1-15 del cuadro en la posición q se predicen desde el estado de q-1,
        # igual que al generar (past_hidden + código 0 del cuadro nuevo).
        # Mismo problema en forward_finetune del code_predictor: su loss_function vuelve a correr las
        # etiquetas. Se usan sus logits (posición i -> código i) y la pérdida se calcula aquí.
        cods = codec_ids[codec_mask]
        sub_logits, _ = modelo.talker.forward_sub_talker_finetune(cods, h[:, :-1][codec_mask[:, 1:]])
        sub_loss = torch.nn.functional.cross_entropy(
            sub_logits.float().reshape(-1, sub_logits.shape[-1]), cods[:, 1:].reshape(-1))
        perdida = out.loss + 0.3 * sub_loss
    return perdida, spk


def guardar_adaptador(modelo, carpeta: Path, spk, args, info: dict) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    sd = {n: p.detach().cpu().contiguous() for n, p in modelo.named_parameters() if "lora_" in n}
    sd["__speaker_embedding__"] = spk[0].detach().float().cpu()
    save_file(sd, carpeta / "adaptador.safetensors")
    (carpeta / "info.json").write_text(json.dumps({"rango": args.rango, "alfa": args.alfa, **info}, indent=1))


def exportar(epoca: int, clonar: bool = False) -> None:
    """Une el adaptador con el modelo base y arma un modelo "custom_voice" con el hablante deggy.
    Con clonar=True deja el modelo en modo clonación (modelos/deggy-tts-base): conserva el
    speaker_encoder y sirve para copiar el tono de un clip de referencia en todas las frases."""
    destino = SALIDA_MODELO.parent / "deggy-tts-base" if clonar else SALIDA_MODELO
    carpeta = SALIDA_LORA / f"epoca-{epoca}"
    info = json.loads((carpeta / "info.json").read_text())
    escala = info["alfa"] / info["rango"]
    lora = load_file(carpeta / "adaptador.safetensors")
    spk = lora.pop("__speaker_embedding__")
    base = ruta_base()

    sd = load_file(str(Path(base) / "model.safetensors"))
    unidos = 0
    for k in list(lora):
        if ".lora_A." not in k:
            continue
        modulo = k.split(".lora_A.")[0]
        a = lora[k].float()
        b = lora[k.replace(".lora_A.", ".lora_B.")].float()
        w = sd[f"{modulo}.weight"]
        sd[f"{modulo}.weight"] = (w.float() + escala * (b @ a)).to(w.dtype)
        unidos += 1
    if destino.exists():
        shutil.rmtree(destino)
    shutil.copytree(base, destino)  # copia config, tokenizer de texto y speech_tokenizer
    if clonar:
        (destino / "model.safetensors").unlink()
        save_file(sd, str(destino / "model.safetensors"))
        print(f"Modelo de clonación (época {epoca}, {unidos} capas unidas) -> {destino.relative_to(RAIZ)}")
        return
    for k in [k for k in sd if k.startswith("speaker_encoder")]:
        del sd[k]
    emb = sd["talker.model.codec_embedding.weight"]
    emb[SPK_ID] = spk.to(emb.dtype)
    cfg = json.loads((SALIDA_MODELO / "config.json").read_text(encoding="utf-8"))
    cfg["tts_model_type"] = "custom_voice"
    cfg.setdefault("talker_config", {})["spk_id"] = {HABLANTE: SPK_ID}
    cfg["talker_config"]["spk_is_dialect"] = {HABLANTE: False}
    (SALIDA_MODELO / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    (SALIDA_MODELO / "model.safetensors").unlink()
    save_file(sd, str(SALIDA_MODELO / "model.safetensors"))
    print(f"Modelo final (época {epoca}, {unidos} capas unidas) -> {SALIDA_MODELO.relative_to(RAIZ)}")


def entrenar(args) -> None:
    torch.manual_seed(args.semilla)
    random.seed(args.semilla)
    dispositivo = "cuda:0"
    tts, modelo, base = cargar(args.rango, args.alfa)
    modelo.to(dispositivo)
    if args.checkpointing:
        modelo.talker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    total = sum(p.numel() for p in modelo.parameters())
    print(f"Parámetros que se entrenan: {entrenables / 1e6:.1f} M de {total / 1e6:.0f} M "
          f"({100 * entrenables / total:.1f} %)", flush=True)

    filas = [json.loads(l) for l in DATOS.read_text(encoding="utf-8").splitlines() if l.strip()]
    random.shuffle(filas)
    n_val = max(4, len(filas) // 20)
    val, train = filas[:n_val], filas[n_val:]
    config = AutoConfig.from_pretrained(base)
    ds_train = TTSDataset(train, tts.processor, config)
    ds_val = TTSDataset(val, tts.processor, config)
    dl_train = DataLoader(ds_train, batch_size=1, shuffle=True, collate_fn=ds_train.collate_fn, num_workers=0)
    dl_val = DataLoader(ds_val, batch_size=1, shuffle=False, collate_fn=ds_val.collate_fn, num_workers=0)

    params = [p for p in modelo.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    pasos_totales = math.ceil(len(dl_train) / args.acumular) * args.epocas
    calentar = max(1, pasos_totales // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / calentar) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / pasos_totales))))

    print(f"Clips: {len(train)} para entrenar, {len(val)} para validar | épocas: {args.epocas} | "
          f"pasos: {pasos_totales}", flush=True)
    spk = None
    inicio = time.time()
    for epoca in range(args.epocas):
        modelo.train()
        suma, n = 0.0, 0
        for i, lote in enumerate(dl_train):
            perdida, spk = paso(modelo, lote, dispositivo)
            (perdida / args.acumular).backward()
            suma += perdida.item()
            n += 1
            if (i + 1) % args.acumular == 0 or i + 1 == len(dl_train):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if i % 40 == 0:
                mem = torch.cuda.max_memory_allocated() / 2**30
                print(f"  época {epoca} clip {i}/{len(dl_train)}  pérdida {perdida.item():.3f}  "
                      f"GPU máx {mem:.2f} GB  {(time.time() - inicio) / 60:.1f} min", flush=True)
        modelo.eval()
        with torch.no_grad():
            v = [paso(modelo, lote, dispositivo)[0].item() for lote in dl_val]
        pv = sum(v) / len(v)
        print(f"ÉPOCA {epoca}: pérdida entrenamiento {suma / n:.3f} | validación {pv:.3f} | "
              f"{(time.time() - inicio) / 60:.1f} min", flush=True)
        guardar_adaptador(modelo, SALIDA_LORA / f"epoca-{epoca}", spk, args,
                          {"epoca": epoca, "perdida_train": suma / n, "perdida_val": pv})
    print("Entrenamiento terminado.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rango", type=int, default=32)
    ap.add_argument("--alfa", type=int, default=64)
    ap.add_argument("--acumular", type=int, default=8)
    ap.add_argument("--semilla", type=int, default=24)
    ap.add_argument("--checkpointing", action="store_true", help="ahorra memoria si la GPU no alcanza")
    ap.add_argument("--exportar", type=int, default=None, help="arma el modelo final con esa época")
    ap.add_argument("--clonar", action="store_true", help="con --exportar: arma el modelo en modo clonación")
    args = ap.parse_args()
    if args.exportar is not None:
        exportar(args.exportar, args.clonar)
    else:
        entrenar(args)


if __name__ == "__main__":
    main()
