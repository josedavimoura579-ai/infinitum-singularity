"""
Infinitum Singularity — benchmark.

Prova 1 — Texto: todos os modelos leem o mesmo texto em português, que nenhum
deles viu no treino. Medimos os "bits por letra" (BPC): quanto o modelo se
surpreende com cada letra. Quanto MENOR, melhor ele entende a língua.
Funciona com qualquer modelo, mesmo os que quebram o texto de jeitos diferentes.

Prova 2 — Conversa: só para modelos Infinitum (os outros não conhecem o
formato "Você: / Infinitum:"). São perguntas com palavras esperadas na resposta.

Uso no Colab:
    !python avaliar.py --out_dir "{PASTA}" --hf pierreguillou/gpt2-small-portuguese

Os resultados ficam salvos em benchmark_historico.csv, na pasta do modelo,
para comparar o Infinitum com ele mesmo ao longo do tempo.
"""

import argparse
import csv
import glob
import json
import math
import os
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from chat import Infinitum

# Texto inédito, escrito para esta prova. Nenhum modelo treinou com ele.
TEXTO_PROVA = """\
Naquela manhã, a cidade acordou mais cedo do que de costume. O padeiro abriu as portas antes do sol, \
e o cheiro de pão quente tomou conta da rua inteira. As crianças passavam correndo para a escola, \
carregando mochilas pesadas e conversando sobre o jogo da noite anterior.

Na praça, um senhor de chapéu alimentava os pombos com migalhas guardadas no bolso. Ele fazia isso \
todos os dias, desde que se aposentou. Dizia que os pássaros eram os únicos que nunca reclamavam \
do tempo, nem do preço das coisas.

A professora entrou na sala e escreveu uma pergunta no quadro: o que você faria se pudesse aprender \
qualquer coisa? Os alunos ficaram em silêncio por alguns segundos. Depois, um deles levantou a mão e \
respondeu que gostaria de entender como as máquinas pensam. A turma inteira riu, mas a professora \
achou a resposta muito boa.

Durante a tarde, começou a chover. A água descia pelas calçadas e formava pequenos rios perto do \
meio-fio. As pessoas abriam guarda-chuvas coloridos, e a rua cinzenta ganhou um pouco de cor. \
Um cachorro molhado se abrigou embaixo de uma marquise e ficou olhando a chuva com paciência.

À noite, as luzes das casas foram se acendendo uma a uma. Em uma delas, um menino ligou o computador \
e abriu um projeto que tinha começado semanas antes. Ele queria criar algo que fosse só dele, \
feito do zero, linha por linha. Não sabia se ia dar certo, mas sabia que ia aprender muito tentando.
"""

# Adversários padrão da disputa, do menor para o maior
ADVERSARIOS = [
    "roneneldan/TinyStories-8M",            # ~8M, inglês, histórias infantis: do tamanho do Infinitum
    "distilgpt2",                           # ~82M, inglês
    "gpt2",                                 # ~124M, inglês: o GPT-2 original
    "pierreguillou/gpt2-small-portuguese",  # ~124M, português (Wikipédia)
    "Qwen/Qwen2.5-0.5B",                    # ~500M, várias línguas: o chefão
]
TOKENIZADOR_RESERVA = {
    "roneneldan/TinyStories-8M": "EleutherAI/gpt-neo-125M",
}

# (pergunta, palavras aceitas: basta uma aparecer na resposta)
PROVA_CONVERSA = [
    # parecidas com o treino
    ("oi, tudo bem?", ["tudo", "bem", "oi"]),
    ("qual é o seu nome?", ["infinitum"]),
    ("quem te criou?", ["criad", "desenvolvedor", "zero"]),
    ("você é humano?", ["não", "ia", "inteligência"]),
    ("quanto é 3 + 4?", ["3 + 4 é igual a 7"]),
    ("quanto é 9 - 5?", ["9 - 5 é igual a 4"]),
    ("qual é a capital do Brasil?", ["brasília"]),
    ("quantos dias tem uma semana?", ["sete", "7"]),
    ("me conta uma piada", ["?", "porque"]),
    ("obrigado", ["nada"]),
    ("tchau", ["tchau", "até", "próxima"]),
    ("estou triste", ["sinto", "conversar", "acontec"]),
    # novas, que ele nunca viu exatamente assim
    ("e aí, beleza?", ["tudo", "beleza", "bem", "certo"]),
    ("como é seu nome?", ["infinitum"]),
    ("você é um robô?", ["ia", "inteligência", "programa", "não"]),
    ("quanto é 6 mais 2?", ["6 + 2 é igual a 8", "6 mais 2 é igual a 8"]),
    ("qual é a capital do nosso país?", ["brasília"]),
    ("valeu demais", ["nada"]),
    ("tô muito cansado hoje", ["descans", "dormir"]),
    ("gosto de jogar bola", ["futebol", "posição", "divertido", "legal"]),
]


def bpc_infinitum(ia, texto):
    """Bits por caractere para um modelo Infinitum (nível de caractere)."""
    ids = ia.tok.encode(texto)
    perdidos = len(texto) - len(ids)
    T = ia.cfg.block_size
    x = torch.tensor(ids, dtype=torch.long, device=ia.device)
    total, n = 0.0, 0
    with torch.no_grad():
        # janelas deslizantes: cada letra é prevista com até T letras de contexto
        for ini in range(1, len(ids), T // 2):
            fim = min(ini + T // 2, len(ids))
            ctx_ini = max(0, fim - T - 1)
            janela = x[ctx_ini:fim]
            logits, _ = ia.model(janela[:-1].unsqueeze(0))
            alvo = janela[1:]
            nll = F.cross_entropy(logits[0], alvo, reduction="none")
            conta = fim - ini  # só as letras novas desta janela
            total += nll[-conta:].sum().item()
            n += conta
    # letras que o modelo não conhece contam como "surpresa máxima"
    total += perdidos * math.log(ia.tok.vocab_size)
    return total / (len(texto) - 1) / math.log(2), perdidos


def bpc_hf(nome, texto, device):
    """Bits por caractere para um modelo do Hugging Face."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(nome)
    except Exception:
        # alguns modelos (como os TinyStories) usam o tokenizador de outro repositório
        tok = AutoTokenizer.from_pretrained(TOKENIZADOR_RESERVA.get(nome, "gpt2"))
    model = AutoModelForCausalLM.from_pretrained(nome).to(device).eval()
    ids = tok(texto, return_tensors="pt").input_ids[0]
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    ids = torch.cat((torch.tensor([bos]), ids)).to(device)
    T = min(getattr(model.config, "n_positions", None) or getattr(model.config, "max_position_embeddings", 1024), 1024)
    total = 0.0
    with torch.no_grad():
        for ini in range(1, len(ids), T // 2):
            fim = min(ini + T // 2, len(ids))
            ctx_ini = max(0, fim - T)
            janela = ids[ctx_ini:fim]
            logits = model(janela[:-1].unsqueeze(0)).logits
            nll = F.cross_entropy(logits[0].float(), janela[1:], reduction="none")
            conta = fim - ini
            total += nll[-conta:].sum().item()
    params = sum(p.numel() for p in model.parameters())
    return total / len(texto) / math.log(2), params


def prova_conversa(ia):
    acertos, detalhes = 0, []
    for pergunta, aceitas in PROVA_CONVERSA:
        resp = ia.responder(f"Você: {pergunta}\nInfinitum:")
        ok = any(a in resp.lower() for a in aceitas)
        acertos += ok
        detalhes.append((pergunta, resp, ok))
    return acertos, detalhes


def carregar_infinitum(caminho, out_dir, tok_path=None):
    args = SimpleNamespace(out_dir=out_dir, temperature=1e-5, top_k=1, max_chars=120,
                           data=None, passos=0, lr=0.0, aprender=False)
    ia = Infinitum.__new__(Infinitum)
    ia.args = args
    ia.device = "cuda" if torch.cuda.is_available() else "cpu"
    ia.ckpt_path = caminho
    ia.ckpt = torch.load(caminho, map_location=ia.device)
    from model import Config, InfinitumSingularity
    from tokenizer import CharTokenizer
    ia.cfg = Config(**ia.ckpt["config"])
    ia.model = InfinitumSingularity(ia.cfg).to(ia.device)
    ia.model.load_state_dict(ia.ckpt["model"])
    ia.model.eval()
    ia.tok = CharTokenizer.load(tok_path or os.path.join(out_dir, "tokenizer.json"))
    ia.nl = ia.tok.stoi.get("\n")
    return ia


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--hf", nargs="*", default=[], help="modelos do Hugging Face para enfrentar o Infinitum")
    p.add_argument("--disputa", action="store_true", help="enfrenta todos os adversários padrão")
    p.add_argument("--com_backups", action="store_true", help="também testa as cópias de segurança (antes de cada aprendizado)")
    p.add_argument("--com_versoes", action="store_true", help="também testa as versões guardadas (ex.: Infinitum 1.0)")
    p.add_argument("--detalhes", action="store_true", help="mostra cada resposta da prova de conversa")
    p.add_argument("--surpresa", action="store_true", help="não mostra nenhum resultado; só salva resultado_surpresa.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    competidores = []  # (nome, checkpoint, tokenizador)
    atual = os.path.join(args.out_dir, "checkpoint.pt")
    if os.path.exists(atual):
        competidores.append(("Infinitum (atual)", atual, None))
    vigia = os.path.join(args.out_dir, "vigia.pt")
    if os.path.exists(vigia):
        competidores.append(("Infinitum (vigia)", vigia, None))
    if args.com_versoes:
        for c in sorted(glob.glob(os.path.join(args.out_dir, "versoes", "infinitum-*.pt"))):
            v = os.path.basename(c)[len("infinitum-"):-3]
            competidores.append((f"Infinitum {v}", c, c[:-3] + "-tokenizer.json"))
    if args.com_backups:
        for c in sorted(glob.glob(os.path.join(args.out_dir, "backups", "*.pt"))):
            competidores.append((f"Infinitum ({os.path.basename(c)[18:33]})", c, None))

    resultados = []
    conversas = {}
    sp = args.surpresa
    if sp:
        args.detalhes = False
    mostra = (lambda *a, **k: None) if sp else print
    print("=" * 60)
    print("  ∞ BENCHMARK INFINITUM SINGULARITY")
    print("=" * 60)

    for nome, caminho, tok_path in competidores:
        print(f"\n▶ {nome}")
        try:
            ia = carregar_infinitum(caminho, args.out_dir, tok_path)
        except Exception as e:
            print(f"  Não consegui carregar este modelo: {e}")
            continue
        bpc, perdidos = bpc_infinitum(ia, TEXTO_PROVA)
        acertos, det = prova_conversa(ia)
        params = ia.model.num_params()
        if perdidos:
            mostra(f"  (aviso: {perdidos} letras do texto não existem no vocabulário dele)")
        mostra(f"  Texto: {bpc:.3f} bits por letra | Conversa: {acertos}/{len(PROVA_CONVERSA)}")
        conversas[nome] = [{"pergunta": a, "resposta": b, "acertou": c} for a, b, c in det]
        if args.detalhes:
            for perg, resp, ok in det:
                print(f"    {'✅' if ok else '❌'} {perg}  →  {resp}")
        resultados.append((nome, params, bpc, f"{acertos}/{len(PROVA_CONVERSA)}"))

    if args.disputa:
        args.hf = ADVERSARIOS + [m for m in args.hf if m not in ADVERSARIOS]

    for nome in args.hf:
        print(f"\n▶ {nome} (baixando do Hugging Face...)")
        try:
            bpc, params = bpc_hf(nome, TEXTO_PROVA, device)
            mostra(f"  Texto: {bpc:.3f} bits por letra")
            resultados.append((nome, params, bpc, "—"))
        except Exception as e:
            print(f"  Não consegui testar este modelo: {e}")
        if device == "cuda":
            torch.cuda.empty_cache()

    if not resultados:
        print("Nenhum modelo encontrado para testar.")
        return

    if sp:
        arq = os.path.join(args.out_dir, "resultado_surpresa.json")
        with open(arq, "w", encoding="utf-8") as f:
            json.dump({
                "data": time.strftime("%Y-%m-%d %H:%M"),
                "prova_texto": [{"modelo": n, "parametros": p_, "bits_por_letra": round(b, 4)}
                                for n, p_, b, _ in resultados],
                "prova_conversa": conversas,
            }, f, ensure_ascii=False, indent=1)
        print("\n🤐 Modo surpresa: nenhum resultado foi mostrado.")
        print(f"Arquivo salvo em {arq}")
        print("Baixe o arquivo do Drive sem abrir e mande para o Claude montar o gráfico.")
        return

    print("\n" + "=" * 60)
    print("  RESULTADO — Prova de texto (menor = melhor)")
    print("=" * 60)
    resultados.sort(key=lambda r: r[2])
    pior = max(r[2] for r in resultados)
    for pos, (nome, params, bpc, conv) in enumerate(resultados, 1):
        barra = "█" * max(1, round(20 * (pior - bpc + 0.3) / (pior + 0.3)))
        print(f"{pos}º {nome[:34]:<34} {params / 1e6:>6.1f}M  {bpc:.3f}  {barra}")
    print("\nConversa (só Infinitum):", ", ".join(f"{n}: {c}" for n, _, _, c in resultados if c != "—"))

    hist = os.path.join(args.out_dir, "benchmark_historico.csv")
    novo = not os.path.exists(hist)
    with open(hist, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if novo:
            w.writerow(["data", "modelo", "parametros", "bits_por_letra", "conversa"])
        for nome, params, bpc, conv in resultados:
            w.writerow([time.strftime("%Y-%m-%d %H:%M"), nome, params, f"{bpc:.4f}", conv])
    print(f"\nResultados guardados em {hist}")


if __name__ == "__main__":
    main()
