"""
Exporta o Infinitum para rodar no navegador (o chat do site).

Gera dois arquivos:
    modelo.json  configuração, letras do tokenizador e onde está cada peso
    modelo.bin   os pesos em float16 (metade do tamanho do checkpoint)

Uso:
    python exportar_web.py --out_dir "{PASTA}" --ckpt checkpoint.pt --saida "{PASTA}/site"

Depois, coloque os dois arquivos na pasta docs/modelo/ do repositório.
"""

import argparse
import json
import os

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--ckpt", default="checkpoint.pt", help="checkpoint.pt (último passo) ou vigia.pt")
    p.add_argument("--saida", default="docs/modelo")
    p.add_argument("--nome", default="Infinitum Singularity", help="nome que aparece no site")
    args = p.parse_args()

    ckpt = torch.load(os.path.join(args.out_dir, args.ckpt), map_location="cpu")
    with open(os.path.join(args.out_dir, "tokenizer.json"), encoding="utf-8") as f:
        letras = json.load(f)

    estado = ckpt["model"]
    os.makedirs(args.saida, exist_ok=True)
    tensores, partes, pos = {}, [], 0
    for nome, t in estado.items():
        if nome == "head.weight":  # é o mesmo peso de tok_emb (pesos compartilhados)
            continue
        a = t.detach().float().numpy().astype(np.float16)
        tensores[nome] = {"shape": list(a.shape), "offset": pos}
        partes.append(a.tobytes())
        pos += a.size

    with open(os.path.join(args.saida, "modelo.bin"), "wb") as f:
        for parte in partes:
            f.write(parte)
    meta = {
        "nome": args.nome,
        "config": ckpt["config"],
        "passo": ckpt.get("step"),
        "letras": letras,
        "tensores": tensores,
        "total": pos,
    }
    with open(os.path.join(args.saida, "modelo.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"Exportado: {pos / 1e6:.1f} milhões de pesos, {pos * 2 / 1e6:.1f} MB em {args.saida}")


if __name__ == "__main__":
    main()
