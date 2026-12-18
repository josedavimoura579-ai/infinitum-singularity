"""
Infinitum Singularity — treino com checkpoints.

Uso básico:
    python train.py --data data/input.txt --out_dir checkpoints

O treino salva um checkpoint a cada --save_every passos.
Se você rodar o mesmo comando de novo, ele continua de onde parou.
Use --max_minutes para treinar em sessões curtas (ex.: 30 minutos por vez).
"""

import argparse
import math
import os
import time
from dataclasses import asdict

import torch

from model import Config, InfinitumSingularity
from tokenizer import CharTokenizer


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/input.txt", help="arquivo .txt com o texto de treino")
    p.add_argument("--out_dir", default="checkpoints", help="onde salvar os checkpoints")
    # tamanho do modelo
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    # treino
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max_steps", type=int, default=5000, help="total de passos do treino inteiro")
    p.add_argument("--max_minutes", type=float, default=0, help="para depois de X minutos (0 = sem limite)")
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device}")
    if device == "cpu":
        print("Aviso: sem GPU o treino fica bem mais lento.")

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "checkpoint.pt")
    tok_path = os.path.join(args.out_dir, "tokenizer.json")

    # ---- dados ----
    with open(args.data, encoding="utf-8") as f:
        text = f.read()
    print(f"Texto de treino: {len(text):,} caracteres")

    if os.path.exists(tok_path):
        tok = CharTokenizer.load(tok_path)
    else:
        tok = CharTokenizer.from_text(text)
        tok.save(tok_path)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    # validação: 1 de cada 10 pedaços, espalhados pelo texto todo
    # (assim ela tem conversas e livros, como o treino)
    pedacos = list(data.split(2048))
    train_data = torch.cat([p for i, p in enumerate(pedacos) if i % 10 != 9])
    val_pedacos = [p for i, p in enumerate(pedacos) if i % 10 == 9]
    val_data = torch.cat(val_pedacos) if val_pedacos else data[-(args.block_size * 4):]
    if len(val_data) < args.block_size * 2:
        val_data = data[-(args.block_size * 4):]

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - cfg.block_size - 1, (args.batch_size,))
        x = torch.stack([d[i:i + cfg.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + 1 + cfg.block_size] for i in ix])
        return x.to(device), y.to(device)

    # ---- modelo (novo ou retomado) ----
    step = 0
    best_val = float("inf")
    if os.path.exists(ckpt_path):
        print(f"Checkpoint encontrado em {ckpt_path} — retomando o treino.")
        ckpt = torch.load(ckpt_path, map_location=device)
        cfg = Config(**ckpt["config"])
        model = InfinitumSingularity(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]
        best_val = ckpt.get("best_val", best_val)
    else:
        cfg = Config(
            vocab_size=tok.vocab_size, block_size=args.block_size,
            n_layer=args.n_layer, n_head=args.n_head,
            n_embd=args.n_embd, dropout=args.dropout,
        )
        model = InfinitumSingularity(cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
        print("Começando um modelo novo do zero.")
    print(f"Parâmetros: {model.num_params() / 1e6:.2f} milhões")

    def save(path, com_otimizador=True):
        tmp = path + ".tmp"
        dados = {
            "model": model.state_dict(),
            "config": asdict(cfg),
            "step": step,
            "best_val": best_val,
        }
        if com_otimizador:  # o otimizador só é preciso para continuar o treino (ocupa o dobro do modelo)
            dados["optimizer"] = optimizer.state_dict()
        torch.save(dados, tmp)
        os.replace(tmp, path)  # troca de uma vez: um corte no meio não estraga o arquivo

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                x, y = get_batch(split)
                _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # taxa de aprendizado: sobe devagar no começo e vai diminuindo até o fim
    # (passos grandes no início, ajustes finos no final)
    aquecimento = min(200, max(1, args.max_steps // 20))
    lr_min = args.lr * 0.1

    def taxa(passo):
        if passo < aquecimento:
            return args.lr * (passo + 1) / aquecimento
        progresso = min(1.0, (passo - aquecimento) / max(1, args.max_steps - aquecimento))
        return lr_min + 0.5 * (1 + math.cos(math.pi * progresso)) * (args.lr - lr_min)

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start = time.time()
    model.train()

    while step < args.max_steps:
        if args.max_minutes and (time.time() - start) / 60 >= args.max_minutes:
            print(f"Limite de {args.max_minutes} minutos atingido. Salvando e parando.")
            break

        for grupo in optimizer.param_groups:
            grupo["lr"] = taxa(step)
        x, y = get_batch("train")
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        step += 1

        if step % 50 == 0:
            print(f"passo {step}/{args.max_steps} | loss {loss.item():.4f} | lr {taxa(step):.1e} | {(time.time() - start) / 60:.1f} min")

        if step % args.eval_every == 0:
            losses = estimate_loss()
            print(f"== avaliação passo {step}: treino {losses['train']:.4f} | validação {losses['val']:.4f}")
            if losses["val"] < best_val:
                best_val = losses["val"]
                save(os.path.join(args.out_dir, "best.pt"), com_otimizador=False)
                print("   novo melhor modelo salvo em best.pt")

        if step % args.save_every == 0:
            save(ckpt_path)
            print(f"   checkpoint salvo (passo {step})")

    save(ckpt_path)
    print(f"Fim da sessão no passo {step}. Checkpoint salvo em {ckpt_path}")


if __name__ == "__main__":
    main()
