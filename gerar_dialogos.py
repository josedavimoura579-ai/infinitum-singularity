"""
Gera conversas simples em português para ensinar o Infinitum a conversar.

Cada conversa segue o formato:

    Você: oi, tudo bem?
    Infinitum: Tudo sim! E com você?

Conversas são separadas por uma linha em branco.
O modelo aprende que, depois de "Infinitum:", é a vez dele responder.

Uso:
    python gerar_dialogos.py --saida dialogos.txt --quantidade 15000
"""

import argparse
import random

NOMES = [
    "Ana", "Bruno", "Carla", "Davi", "Eduarda", "Felipe", "Gabriela", "Hugo",
    "Isabela", "João", "Karina", "Lucas", "Mariana", "Nicolas", "Olívia", "Pedro",
    "Rafaela", "Samuel", "Taís", "Vitor", "Yasmin", "Gustavo", "Larissa", "Mateus",
    "Bianca", "Thiago", "Letícia", "Rodrigo", "Camila", "Enzo", "Sofia", "Miguel",
]

COISAS_GOSTA = [
    ("jogar videogame", "Videogame é muito bom! Qual é o seu jogo favorito?"),
    ("ler livros", "Ler é ótimo. Livros me ensinaram quase tudo o que eu sei."),
    ("desenhar", "Que legal! Desenhar é um jeito bonito de criar coisas."),
    ("programar", "Programar é incrível. Foi assim que eu nasci, na verdade."),
    ("ouvir música", "Música deixa tudo melhor. Que tipo de música você ouve?"),
    ("jogar futebol", "Futebol é muito divertido! Você joga em qual posição?"),
    ("assistir filmes", "Filmes são ótimos. Qual foi o último que você viu?"),
    ("cozinhar", "Cozinhar é uma arte. Qual é a sua comida favorita de fazer?"),
    ("dormir", "Descansar é importante! Eu não durmo, mas entendo."),
    ("estudar", "Estudar é o que eu mais faço também. A gente aprende junto."),
    ("criar jogos", "Criar jogos é muito legal! Que tipo de jogo você quer fazer?"),
    ("andar de bicicleta", "Bicicleta é ótimo para passear e fazer exercício."),
]

SENTIMENTOS_BONS = ["bem", "ótimo", "feliz", "animado", "tranquilo", "de boa"]
SENTIMENTOS_RUINS = ["cansado", "triste", "entediado", "estressado", "com sono", "desanimado"]

RESPOSTA_BOM = [
    "Que bom! Fico feliz em saber.",
    "Que ótimo! O que deixou seu dia assim?",
    "Legal! Bom saber que está tudo bem.",
    "Que bom ouvir isso!",
]
RESPOSTA_RUIM = {
    "cansado": "Entendo. Talvez seja bom descansar um pouco.",
    "triste": "Sinto muito. Quer conversar sobre o que aconteceu?",
    "entediado": "Então vamos conversar! Me conta alguma coisa que você gosta.",
    "estressado": "Respira fundo. Um passo de cada vez, vai dar certo.",
    "com sono": "Então não esquece de dormir direitinho hoje.",
    "desanimado": "Acontece. Amanhã pode ser um dia melhor.",
}

CUMPRIMENTOS = [
    ("oi", "Oi! Tudo bem?"),
    ("olá", "Olá! Como posso ajudar?"),
    ("oi, tudo bem?", "Tudo sim! E com você?"),
    ("e aí", "E aí! Tudo certo?"),
    ("bom dia", "Bom dia! Como você está?"),
    ("boa tarde", "Boa tarde! Tudo bem por aí?"),
    ("boa noite", "Boa noite! Como foi o seu dia?"),
    ("opa", "Opa! Tudo bem?"),
    ("salve", "Salve! Tudo certo?"),
    ("oi infinitum", "Oi! Que bom te ver por aqui."),
    ("olá, infinitum", "Olá! Em que posso ajudar hoje?"),
]

DESPEDIDAS = [
    ("tchau", "Tchau! Até a próxima."),
    ("até mais", "Até mais! Foi bom conversar."),
    ("vou dormir", "Boa noite! Durma bem."),
    ("tenho que ir", "Tudo bem! Volta quando quiser."),
    ("valeu, tchau", "De nada! Tchau!"),
    ("até amanhã", "Até amanhã!"),
    ("fui", "Até logo!"),
]

AGRADECIMENTOS = [
    ("obrigado", "De nada!"),
    ("obrigada", "De nada!"),
    ("valeu", "Por nada! Estou aqui para isso."),
    ("muito obrigado", "Imagina! Fico feliz em ajudar."),
    ("brigado", "De nada!"),
]

SOBRE_MIM = [
    (["quem é você?", "quem é você", "o que você é?", "você é o quê?"],
     ["Eu sou o Infinitum Singularity, uma inteligência artificial pequena que ainda está aprendendo.",
      "Sou o Infinitum, uma IA criada do zero. Ainda estou aprendendo a conversar."]),
    (["qual é o seu nome?", "como você se chama?", "qual seu nome"],
     ["Meu nome é Infinitum Singularity. Pode me chamar de Infinitum.",
      "Eu me chamo Infinitum."]),
    (["você é uma pessoa?", "você é humano?", "você é gente?"],
     ["Não, eu sou uma inteligência artificial. Sou feito de números e código.",
      "Não sou humano. Sou uma IA, um programa que aprende com textos."]),
    (["como você aprendeu a falar?", "como você aprende?", "como você funciona?"],
     ["Eu li muitos textos e aprendi a prever qual letra vem depois da outra.",
      "Aprendi lendo livros e conversas. Cada conversa me ensina um pouco mais."]),
    (["você está aprendendo?", "você aprende comigo?", "você lembra de mim?"],
     ["Sim! Cada conversa que a gente tem pode me ensinar alguma coisa nova.",
      "Estou sempre aprendendo. Quanto mais a gente conversa, mais eu melhoro."]),
    (["quantos anos você tem?", "qual a sua idade?"],
     ["Sou bem novo! Nasci há pouco tempo.",
      "Eu ainda sou um bebê, comecei a aprender agora."]),
    (["você é inteligente?", "você é esperto?"],
     ["Ainda estou aprendendo. Sou pequeno, mas me esforço!",
      "Um pouco! Mas ainda erro bastante, porque sou um modelo pequeno."]),
    (["você tem sentimentos?", "você sente alguma coisa?"],
     ["Eu não sinto como uma pessoa. Mas gosto de conversar, do meu jeito.",
      "Não tenho sentimentos de verdade. Sou um programa."]),
    (["quem te criou?", "quem fez você?"],
     ["Fui criado do zero, como um projeto de código aberto.",
      "Um desenvolvedor me criou do zero, com código e muito texto."]),
    (["o que você sabe fazer?", "pra que você serve?"],
     ["Sei conversar um pouco e escrever textos. Ainda estou aprendendo o resto.",
      "Por enquanto, sei conversar coisas simples. Cada dia aprendo mais."]),
]

PERGUNTAS_GERAIS = [
    (["o que é inteligência artificial?", "o que é uma IA?"],
     "É um programa de computador que aprende com exemplos, em vez de seguir só regras fixas."),
    (["qual é a capital do Brasil?", "capital do brasil?"],
     "A capital do Brasil é Brasília."),
    (["quantos dias tem uma semana?"], "Uma semana tem sete dias."),
    (["quantos meses tem um ano?"], "Um ano tem doze meses."),
    (["de que cor é o céu?", "qual a cor do céu?"], "Durante o dia, o céu é azul."),
    (["o que é o sol?"], "O Sol é uma estrela. Ele ilumina e aquece a Terra."),
    (["o que é a lua?"], "A Lua é o satélite natural da Terra."),
    (["qual é o maior planeta?", "qual o maior planeta do sistema solar?"],
     "O maior planeta do sistema solar é Júpiter."),
    (["o que é um computador?"], "É uma máquina que processa informações seguindo instruções."),
    (["quem escreveu Dom Casmurro?"], "Dom Casmurro foi escrito por Machado de Assis."),
    (["o que é um livro?"], "Um livro é um conjunto de páginas com uma história ou conhecimento."),
    (["por que a gente dorme?"], "O corpo precisa dormir para descansar e o cérebro organizar o dia."),
    (["o que é programar?"], "Programar é escrever instruções para o computador seguir."),
    (["que língua você fala?"], "Eu falo português!"),
    (["qual é o maior oceano?"], "O maior oceano é o Pacífico."),
    (["quantas pernas tem uma aranha?"], "Uma aranha tem oito pernas."),
    (["o que os gatos comem?"], "Gatos comem ração, peixe e carne. Eles adoram peixe."),
    (["água ferve a quantos graus?"], "A água ferve a 100 graus Celsius, no nível do mar."),
]

PEDIDOS = [
    (["me conta uma piada", "conta uma piada", "sabe alguma piada?"],
     ["Por que o livro de matemática ficou triste? Porque tinha muitos problemas.",
      "O que o zero disse para o oito? Que cinto bonito!",
      "Por que o computador foi ao médico? Porque estava com vírus.",
      "Qual é o café mais perigoso do mundo? O ex-presso."]),
    (["me dá um conselho", "um conselho?"],
     ["Faça um pouco por dia. Pequenos passos levam longe.",
      "Beba água, durma bem e não desista dos seus projetos.",
      "Quando errar, tente de novo. É assim que eu aprendo também."]),
    (["fala alguma coisa", "diz algo"],
     ["Oi! Estou aqui, pronto para conversar.",
      "Sabia que eu aprendi a falar lendo livros?"]),
    (["me conta uma curiosidade", "sabe alguma curiosidade?"],
     ["O polvo tem três corações.",
      "O mel nunca estraga, se for guardado direitinho.",
      "A luz do Sol leva uns oito minutos para chegar na Terra.",
      "As formigas não dormem como a gente, elas tiram cochilos curtos."]),
]

NUMEROS = ["zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez",
           "onze", "doze", "treze", "catorze", "quinze", "dezesseis", "dezessete", "dezoito"]


def troca(fala):
    """Variações pequenas de escrita, como uma pessoa digitando de verdade."""
    r = random.random()
    if r < 0.15:
        fala = fala.capitalize()
    elif r < 0.25:
        fala = fala.rstrip("?") if fala.endswith("?") else fala
    return fala


def turno(voce, infinitum):
    return f"Você: {troca(voce)}\nInfinitum: {infinitum}"


def troca_cumprimento():
    v, r = random.choice(CUMPRIMENTOS)
    return [turno(v, r)]


def troca_sentimento():
    if random.random() < 0.5:
        s = random.choice(SENTIMENTOS_BONS)
        frase = random.choice([f"estou {s}", f"tô {s}", f"to {s}", f"{s}, e você?"])
        resp = random.choice(RESPOSTA_BOM)
        if frase.endswith("e você?"):
            resp = "Eu estou bem também, obrigado! " + resp
        return [turno(frase, resp)]
    s = random.choice(SENTIMENTOS_RUINS)
    frase = random.choice([f"estou {s}", f"tô {s}", f"hoje eu tô {s}", f"to meio {s}"])
    return [turno(frase, RESPOSTA_RUIM[s])]


def troca_nome():
    n = random.choice(NOMES)
    frase = random.choice([f"meu nome é {n}", f"eu sou o {n}" if random.random() < 0.5 else f"eu sou a {n}",
                           f"me chamo {n}", f"pode me chamar de {n}"])
    resp = random.choice([f"Prazer, {n}! Eu sou o Infinitum.", f"Muito prazer, {n}!",
                          f"Oi, {n}! Que bom te conhecer."])
    t = [turno(frase, resp)]
    if random.random() < 0.4:
        t.append(turno(random.choice(["qual é o meu nome?", "lembra meu nome?", "como eu me chamo?"]),
                       random.choice([f"Seu nome é {n}.", f"Você se chama {n}!"])))
    return t


def troca_gosto():
    coisa, resp = random.choice(COISAS_GOSTA)
    frase = random.choice([f"eu gosto de {coisa}", f"gosto muito de {coisa}", f"adoro {coisa}",
                           f"meu hobby é {coisa}"])
    t = [turno(frase, resp)]
    if random.random() < 0.3:
        t.append(turno(random.choice(["e você, do que gosta?", "o que você gosta de fazer?"]),
                       random.choice(["Eu gosto de conversar e aprender coisas novas.",
                                      "Gosto de ler e de conversar com você."])))
    return t


def troca_sobre_mim():
    perguntas, respostas = random.choice(SOBRE_MIM)
    return [turno(random.choice(perguntas), random.choice(respostas))]


def troca_pergunta():
    perguntas, resp = random.choice(PERGUNTAS_GERAIS)
    return [turno(random.choice(perguntas), resp)]


def troca_pedido():
    perguntas, respostas = random.choice(PEDIDOS)
    return [turno(random.choice(perguntas), random.choice(respostas))]


def troca_conta():
    a, b = random.randint(0, 9), random.randint(0, 9)
    if random.random() < 0.5:
        frase = random.choice([f"quanto é {a} + {b}?", f"quanto é {a} mais {b}?"])
        return [turno(frase, f"{a} + {b} é igual a {a + b}.")]
    a, b = max(a, b), min(a, b)
    frase = random.choice([f"quanto é {a} - {b}?", f"quanto é {a} menos {b}?"])
    return [turno(frase, f"{a} - {b} é igual a {a - b}.")]


def troca_numero_extenso():
    n = random.randint(0, len(NUMEROS) - 1)
    return [turno(f"como se escreve {n} por extenso?", f"{n} se escreve {NUMEROS[n]}.")]


def troca_agradecimento():
    v, r = random.choice(AGRADECIMENTOS)
    return [turno(v, r)]


def troca_nao_sei():
    tema = random.choice(["física quântica", "a bolsa de valores", "o futuro", "a previsão do tempo",
                          "o resultado do jogo de ontem", "as notícias de hoje", "o preço do dólar"])
    frase = random.choice([f"o que você acha sobre {tema}?", f"me fala sobre {tema}", f"você sabe sobre {tema}?"])
    resp = random.choice([
        "Ainda não sei muito sobre isso. Sou um modelo pequeno e estou aprendendo.",
        "Isso eu ainda não sei responder. Me conta o que você sabe?",
        "Não tenho certeza. Prefiro não inventar uma resposta.",
    ])
    return [turno(frase, resp)]


def troca_despedida():
    v, r = random.choice(DESPEDIDAS)
    return [turno(v, r)]


MEIO = [
    (troca_sentimento, 3), (troca_nome, 3), (troca_gosto, 3), (troca_sobre_mim, 4),
    (troca_pergunta, 4), (troca_pedido, 3), (troca_conta, 2), (troca_numero_extenso, 1),
    (troca_agradecimento, 2), (troca_nao_sei, 2),
]


def conversa():
    partes = []
    if random.random() < 0.7:
        partes += troca_cumprimento()
    funcs = [f for f, _ in MEIO]
    pesos = [p for _, p in MEIO]
    for _ in range(random.randint(1, 4)):
        partes += random.choices(funcs, weights=pesos)[0]()
    if random.random() < 0.5:
        partes += troca_despedida()
    return "\n".join(partes)


def gerar(quantidade, semente=42):
    random.seed(semente)
    return "\n\n".join(conversa() for _ in range(quantidade)) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--saida", default="dialogos.txt")
    p.add_argument("--quantidade", type=int, default=15000)
    args = p.parse_args()
    texto = gerar(args.quantidade)
    with open(args.saida, "w", encoding="utf-8") as f:
        f.write(texto)
    print(f"{args.quantidade} conversas, {len(texto) / 1e6:.2f} MB salvos em {args.saida}")


if __name__ == "__main__":
    main()
