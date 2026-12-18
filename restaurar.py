"""
Volta o Infinitum para uma versão anterior, desfazendo um aprendizado.

Uso:
    python restaurar.py --out_dir "{PASTA}"              # lista as cópias e restaura a mais recente
    python restaurar.py --out_dir "{PASTA}" --numero 2   # restaura a cópia número 2 da lista
"""

import argparse
import glob
import os
import shutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--numero", type=int, default=None, help="número da cópia na lista (padrão: a mais recente)")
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
    shutil.copy(escolhida, os.path.join(args.out_dir, "checkpoint.pt"))
    print(f"\nRestaurado: {os.path.basename(escolhida)} agora é o modelo atual.")


if __name__ == "__main__":
    main()
