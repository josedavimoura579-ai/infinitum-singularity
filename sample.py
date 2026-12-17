"""
Infinitum Singularity — gerar texto com o modelo treinado.

Uso:
    python sample.py --out_dir checkpoints --prompt "Era uma vez"
"""

import argparse
import os

import torch

from model import Config, InfinitumSingularity
from tokenizer import CharTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--ckpt", default="best.pt", help="best.pt ou checkpoint.pt")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8, help="mais alto = mais criativo")
    p.add_argument("--top_k", type=int, default=40)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = os.path.join(args.out_dir, args.ckpt)
    if not os.path.exists(path):
        path = os.path.join(args.out_dir, "checkpoint.pt")
    ckpt = torch.load(path, map_location=device)
    model = InfinitumSingularity(Config(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = CharTokenizer.load(os.path.join(args.out_dir, "tokenizer.json"))

    ids = tok.encode(args.prompt) or [0]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
