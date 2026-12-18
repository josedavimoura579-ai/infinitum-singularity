"""
Guarda uma cópia do modelo atual como uma versão com nome, por exemplo 1.0.

Uso:
    python guardar_versao.py --out_dir "{PASTA}" --versao 1.0

Fica salvo em versoes/infinitum-1.0.pt (só o modelo, sem o otimizador) e
versoes/infinitum-1.0-tokenizer.json. O benchmark compara as versões com
--com_versoes, mesmo depois de você treinar um modelo novo do zero.
"""

import argparse
import os
import shutil

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--versao", required=True, help="nome da versão, ex.: 1.0")
    p.add_argument("--arquivo", default="checkpoint.pt", help="checkpoint.pt (último passo) ou vigia.pt (melhor no texto novo)")
    args = p.parse_args()

    versao = "".join(c for c in args.versao if c.isalnum() or c in ".-_")
    origem = os.path.join(args.out_dir, args.arquivo)
    if not os.path.exists(origem):
        print(f"Não achei {origem}. Treine o modelo antes de guardar uma versão.")
        return
    pasta = os.path.join(args.out_dir, "versoes")
    os.makedirs(pasta, exist_ok=True)
    destino = os.path.join(pasta, f"infinitum-{versao}.pt")
    if os.path.exists(destino):
        print(f"A versão {versao} já está guardada em {destino}. Escolha outro nome.")
        return
    ckpt = torch.load(origem, map_location="cpu")
    ckpt.pop("optimizer", None)
    torch.save(ckpt, destino)
    shutil.copy(os.path.join(args.out_dir, "tokenizer.json"),
                os.path.join(pasta, f"infinitum-{versao}-tokenizer.json"))
    print(f"Versão {versao} guardada em {destino}")


if __name__ == "__main__":
    main()
