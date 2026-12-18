"""
Infinitum Singularity — chat que aprende com você.

Uso no Colab:
    %run chat.py --out_dir "{PASTA}" --aprender

Comandos durante a conversa:
    /aprender   o Infinitum treina agora com a conversa até aqui
    /corrigir   ensina a resposta certa para a última pergunta
                (ex.: /corrigir Seu nome é Carla.)
    /limpar     começa uma conversa nova (ele esquece o contexto atual)
    /sair       termina (com --aprender, ele aprende antes de sair)

Toda conversa é salva em conversas.txt, na mesma pasta do modelo.
Quando ele pede uma explicação ("Não sei o que é X. Me explica?"), a sua
resposta seguinte fica guardada em conhecimentos.jsonl. Em todo aprendizado,
ele treina com tudo o que você já ensinou.
Antes de cada aprendizado, uma cópia de segurança do modelo vai para a pasta backups/.
Se ele aprender algo errado, use restaurar.py para voltar à versão anterior.
"""

import argparse
import glob
import os
import time

import torch

from model import Config, InfinitumSingularity
from tokenizer import CharTokenizer
import memoria

MAX_BACKUPS = 5


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--ckpt", default="checkpoint.pt", help="qual modelo usar: checkpoint.pt (último passo) ou vigia.pt (melhor no texto novo)")
    p.add_argument("--data", default=None, help="texto antigo para misturar no aprendizado (padrão: input.txt da pasta)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=30)
    p.add_argument("--max_chars", type=int, default=200, help="tamanho máximo de cada resposta")
    p.add_argument("--aprender", action="store_true", help="aprende com a conversa ao sair")
    p.add_argument("--passos", type=int, default=60, help="passos de treino em cada aprendizado")
    p.add_argument("--lr", type=float, default=1e-4)
    return p.parse_args()


class Infinitum:
    def __init__(self, args):
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ckpt_path = os.path.join(args.out_dir, args.ckpt)
        if not os.path.exists(self.ckpt_path):
            self.ckpt_path = os.path.join(args.out_dir, "checkpoint.pt")
        if not os.path.exists(self.ckpt_path):
            self.ckpt_path = os.path.join(args.out_dir, "best.pt")
        self.ckpt = torch.load(self.ckpt_path, map_location=self.device)
        self.cfg = Config(**self.ckpt["config"])
        self.model = InfinitumSingularity(self.cfg).to(self.device)
        self.model.load_state_dict(self.ckpt["model"])
        self.model.eval()
        self.tok = CharTokenizer.load(os.path.join(args.out_dir, "tokenizer.json"))
        self.nl = self.tok.stoi.get("\n")

    # ---------- conversar ----------

    @torch.no_grad()
    def responder(self, historico):
        """Continua o texto a partir de 'Infinitum:' até a quebra de linha."""
        ids = self.tok.encode(historico)[-self.cfg.block_size:]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        saida = []
        for _ in range(self.args.max_chars):
            logits, _ = self.model(x[:, -self.cfg.block_size:])
            logits = logits[:, -1, :] / max(self.args.temperature, 1e-5)
            v, _ = torch.topk(logits, min(self.args.top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
            prox = torch.multinomial(torch.softmax(logits, dim=-1), 1)
            if prox.item() == self.nl:
                break
            saida.append(prox.item())
            x = torch.cat((x, prox), dim=1)
        return self.tok.decode(saida).strip()

    # ---------- aprender ----------

    def backup(self):
        pasta = os.path.join(self.args.out_dir, "backups")
        os.makedirs(pasta, exist_ok=True)
        destino = os.path.join(pasta, f"antes_de_aprender_{time.strftime('%Y%m%d_%H%M%S')}.pt")
        # a cópia guarda só o modelo, sem o otimizador do treino: ocupa 3 vezes menos espaço
        torch.save({k: v for k, v in self.ckpt.items() if k != "optimizer"}, destino)
        antigos = sorted(glob.glob(os.path.join(pasta, "antes_de_aprender_*.pt")))
        for arq in antigos[:-MAX_BACKUPS]:
            os.remove(arq)
        return destino

    def aprender(self, conversa):
        ensinado = memoria.exemplos_de_treino(memoria.carregar(self.args.out_dir))
        if ensinado:
            conversa = conversa + "\n\n" + ensinado
        conv = self.tok.encode(conversa)
        if len(conv) < 20:
            print("(Conversa muito curta para aprender.)")
            return

        dados = self.args.data or os.path.join(self.args.out_dir, "input.txt")
        base = None
        if os.path.exists(dados):
            with open(dados, encoding="utf-8") as f:
                base = torch.tensor(self.tok.encode(f.read()), dtype=torch.long)
        else:
            print(f"(Aviso: {dados} não encontrado. Vou aprender só com a conversa, o que aumenta o risco de esquecer o resto.)")

        T = self.cfg.block_size
        conv = torch.tensor(conv, dtype=torch.long)
        while len(conv) < T + 2:  # conversa curta: repete até caber numa janela
            conv = torch.cat((conv, conv))

        def janelas(d, n):
            ix = torch.randint(len(d) - T - 1, (n,))
            x = torch.stack([d[i:i + T] for i in ix])
            y = torch.stack([d[i + 1:i + 1 + T] for i in ix])
            return x, y

        destino = self.backup()
        print(f"(Cópia de segurança salva em {destino})")
        print(f"(Aprendendo com a conversa: {self.args.passos} passos...)")

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=0.1)
        self.model.train()
        for _ in range(self.args.passos):
            # metade conversa nova, metade texto antigo: evita esquecer o que já sabia
            if base is not None:
                xc, yc = janelas(conv, 8)
                xb, yb = janelas(base, 8)
                x, y = torch.cat((xc, xb)), torch.cat((yc, yb))
            else:
                x, y = janelas(conv, 16)
            x, y = x.to(self.device), y.to(self.device)
            _, loss = self.model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
        self.model.eval()

        # salva só os pesos novos no mesmo arquivo que foi carregado
        # (o resto do checkpoint, como o passo e o otimizador do treino, fica igual)
        self.ckpt["model"] = self.model.state_dict()
        caminho = self.ckpt_path
        tmp = caminho + ".tmp"
        torch.save(self.ckpt, tmp)
        os.replace(tmp, caminho)
        self.ckpt_path = caminho
        print("(Pronto! Aprendi com essa conversa.)")


def main():
    args = get_args()
    ia = Infinitum(args)
    log = os.path.join(args.out_dir, "conversas.txt")

    print("∞ Infinitum Singularity")
    print("Digite sua mensagem. Comandos: /aprender, /corrigir <resposta certa>, /limpar, /sair")
    print("Quando ele pedir uma explicação, a sua resposta seguinte vira algo que ele aprende.\n")

    historico = ""    # o que o modelo enxerga
    sessao = ""       # tudo desta conversa, para aprender depois
    ultima = None     # (mensagem, resposta) mais recente, para /corrigir
    pendente = None   # pergunta que ele pediu para você explicar

    while True:
        try:
            msg = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            msg = "/sair"
        if not msg:
            continue

        if msg == "/sair":
            if args.aprender and sessao:
                ia.aprender(sessao)
            print("Infinitum: Até a próxima!")
            break
        if msg == "/aprender":
            ia.aprender(sessao)
            continue
        if msg.startswith("/corrigir"):
            certa = msg[len("/corrigir"):].strip()
            if not ultima or not certa:
                print("(Use assim: /corrigir a resposta certa)")
                continue
            errada = f"Você: {ultima[0]}\nInfinitum: {ultima[1]}\n"
            nova = f"Você: {ultima[0]}\nInfinitum: {certa}\n"
            # troca a resposta errada pela certa no que ele vai aprender
            if sessao.endswith(errada):
                sessao = sessao[: -len(errada)] + nova
            if historico.endswith(errada):
                historico = historico[: -len(errada)] + nova
            ultima = (ultima[0], certa)
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"(correção) {nova}")
            print("(Anotado! Vou aprender essa resposta no próximo aprendizado.)")
            continue
        if msg == "/limpar":
            if sessao:
                with open(log, "a", encoding="utf-8") as f:
                    f.write("\n")
            historico = ""
            ultima = None
            pendente = None
            print("(Conversa nova.)")
            continue

        if pendente and msg.lower().strip(" .!") in ("não sei", "também não sei", "sei não", "não faço ideia", "nao sei"):
            pendente = None
        if pendente:
            memoria.salvar(args.out_dir, pendente, msg)
            tema, _ = memoria.resposta_aprendida(pendente, msg)
            print(f"(Guardado: {'o que é ' + tema if tema else pendente} → vou aprender isso.)")
            pendente = None

        historico += f"Você: {msg}\nInfinitum:"
        resposta = ia.responder(historico)
        print(f"Infinitum: {resposta}")
        turno = f"Você: {msg}\nInfinitum: {resposta}\n"
        historico = historico[: -len("Infinitum:")] + f"Infinitum: {resposta}\n"
        sessao += turno
        ultima = (msg, resposta)
        if memoria.e_pedido_de_explicacao(resposta):
            pendente = msg
        with open(log, "a", encoding="utf-8") as f:
            f.write(turno)


if __name__ == "__main__":
    main()
