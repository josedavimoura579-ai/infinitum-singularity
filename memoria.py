"""
Memória do Infinitum: o que você ensina para ele e as conversas que vocês tiveram.

- conhecimentos.jsonl: cada linha é algo que você explicou quando ele pediu
  ("Não sei o que é X. Me explica?"). Ao aprender, ele treina com várias
  formas da mesma pergunta, todas com a sua explicação como resposta.
- conversas.txt: o histórico das conversas. Para um treino novo do zero,
  limpar_conversas() aplica as correções (/corrigir) no lugar das respostas
  erradas, para ele não reaprender os erros.
"""

import json
import os
import re
import time

PEDIDOS = ("me explica", "me explicar", "me ensinar", "pode me ensinar")

# perguntas de onde dá para tirar o assunto
_PADROES_TEMA = [
    r"^(?:você sabe |sabe |vc sabe )?o que (?:é|e) (?:um |uma |o |a )?(?P<t>.+?)(?: mesmo)?$",
    r"^me (?:fala|explica|conta) (?:sobre|o que é) (?P<t>.+)$",
    r"^(?:conhece|lembra o que é) (?P<t>.+)$",
    r"^(?P<t>.+?) é o quê$",
]
_PREFIXOS_EXPLICACAO = ("então, ", "entao, ", "bom, ", "é tipo ", "e tipo ", "é ", "e ")

VARIACOES = ["o que é {t}?", "você sabe o que é {t}?", "me fala sobre {t}", "lembra o que é {t}?",
             "{t} é o quê?", "me explica o que é {t}"]


def e_pedido_de_explicacao(resposta):
    r = resposta.lower()
    return any(p in r for p in PEDIDOS)


def _limpa(texto):
    return texto.strip().rstrip("?!.").strip()


def extrair_tema(pergunta):
    """'o que é python?' -> 'python'. Devolve None se não reconhecer a pergunta."""
    p = _limpa(pergunta)
    for padrao in _PADROES_TEMA:
        m = re.match(padrao, p, flags=re.IGNORECASE)
        if m:
            # mantém o artigo se a pessoa usou ("o que é um vulcão" -> "um vulcão")
            artigo = re.search(r"o que (?:é|e) (um |uma |o |a )", p, flags=re.IGNORECASE)
            tema = m.group("t").strip()
            return (artigo.group(1) + tema) if artigo else tema
    return None


def limpar_explicacao(explicacao, tema):
    e = _limpa(explicacao)
    if tema and e.lower().startswith(tema.lower() + " é "):
        e = e[len(tema) + 3:]
    mudou = True
    while mudou:  # tira "então, é tipo ..." aos poucos
        mudou = False
        for pre in _PREFIXOS_EXPLICACAO:
            if e.lower().startswith(pre):
                e, mudou = e[len(pre):], True
        if tema and e.lower().startswith(tema.lower() + " é "):
            e, mudou = e[len(tema) + 3:], True
    return e.strip()


def resposta_aprendida(pergunta, explicacao):
    """Monta a resposta que ele deve dar da próxima vez."""
    tema = extrair_tema(pergunta)
    e = limpar_explicacao(explicacao, tema)
    if tema:
        return tema, f"{tema[:1].upper() + tema[1:]} é {e}."
    return None, e[:1].upper() + e[1:] + "."


def salvar(pasta, pergunta, explicacao):
    caminho = os.path.join(pasta, "conhecimentos.jsonl")
    with open(caminho, "a", encoding="utf-8") as f:
        f.write(json.dumps({"pergunta": pergunta, "explicacao": explicacao,
                            "data": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False) + "\n")


def carregar(pasta):
    caminho = os.path.join(pasta, "conhecimentos.jsonl")
    itens = []
    if os.path.exists(caminho):
        with open(caminho, encoding="utf-8") as f:
            for linha in f:
                linha = linha.strip()
                if linha:
                    try:
                        itens.append(json.loads(linha))
                    except json.JSONDecodeError:
                        pass
    return itens


def exemplos_de_treino(itens):
    """Transforma cada coisa ensinada em várias mini-conversas."""
    blocos = []
    for it in itens:
        tema, resp = resposta_aprendida(it["pergunta"], it["explicacao"])
        perguntas = [v.format(t=tema) for v in VARIACOES] if tema else [it["pergunta"]]
        for p in perguntas:
            blocos.append(f"Você: {p}\nInfinitum: {resp}")
    return "\n\n".join(blocos)


def limpar_conversas(texto, so_correcoes=True):
    """Aplica as correções do /corrigir: a resposta errada sai, a certa fica.

    Com so_correcoes=True (padrão), devolve só as trocas que você corrigiu:
    as outras respostas foram escritas pelo próprio modelo e podem estar erradas.
    """
    corrigidas = []
    sessoes, atual = [], []
    linhas = texto.split("\n")
    i = 0
    while i < len(linhas):
        linha = linhas[i]
        if not linha.strip():
            if atual:
                sessoes.append(atual)
                atual = []
            i += 1
            continue
        correcao = linha.startswith("(correção) ")
        if correcao:
            linha = linha[len("(correção) "):]
        if linha.startswith("Você: ") and i + 1 < len(linhas) and linhas[i + 1].startswith("Infinitum: "):
            par = (linha, linhas[i + 1])
            if correcao:
                # troca a última resposta à mesma mensagem
                for k in range(len(atual) - 1, -1, -1):
                    if atual[k][0] == par[0]:
                        atual[k] = par
                        break
                else:
                    atual.append(par)
                corrigidas.append(par)
            else:
                atual.append(par)
            i += 2
        else:
            i += 1
    if atual:
        sessoes.append(atual)
    if so_correcoes:
        return "\n\n".join(f"{v}\n{r}" for v, r in corrigidas)
    return "\n\n".join("\n".join(f"{v}\n{r}" for v, r in s) for s in sessoes)
