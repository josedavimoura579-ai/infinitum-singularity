"""
Volta o Infinitum para uma versão anterior, desfazendo um aprendizado.

Uso:
    python restaurar.py --out_dir "{PASTA}"              # lista as cópias e restaura a mais recente
    python restaurar.py --out_dir "{PASTA}" --numero 2   # restaura a cópia número 2 da lista
"""

import argparse
import glob
import os

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--numero", type=int, default=None, help="número da cópia na lista (padrão: a mais recente)")
    p.add_argument("--arquivo", default="checkpoint.pt", help="o modelo que você usou no chat: checkpoint.pt ou vigia.pt")
    args = p.parse_args()

    copias = sorted(glob.glob(os.path.join(args.out_dir, "backups", "antes_de_aprender_*.pt")))
    if not copias:
        print("Nenhuma cópia de segurança encontrada.")
        return

    print("Cópias de segurança (da mais antiga para a mais recente):")
    for i, c in enumerate(copias, 1):
        print(f"  {i}. {os.path.basename(c)}")

    n = args.numero or len(copias)
    if not 1 <= n <= len(copias):
        print(f"Número inválido: escolha de 1 a {len(copias)}.")
        return
    escolhida = copias[n - 1]
    atual = os.path.join(args.out_dir, args.arquivo)
    copia = torch.load(escolhida, map_location="cpu")
    # mantém o otimizador do treino atual, para o treino poder continuar depois
    if os.path.exists(atual):
        ckpt = torch.load(atual, map_location="cpu")
        if "optimizer" in ckpt:
            copia["optimizer"] = ckpt["optimizer"]
    torch.save(copia, atual)
    print(f"\nRestaurado: {os.path.basename(escolhida)} agora é o modelo atual.")


if __name__ == "__main__":
    main()
