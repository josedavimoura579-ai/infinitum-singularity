"""
Gera conversas simples em português para ensinar o Infinitum a conversar.

Cada conversa segue o formato:

    Você: oi, tudo bem?
    Infinitum: Tudo sim! E com você?

Conversas são separadas por uma linha em branco.
O modelo aprende que, depois de "Infinitum:", é a vez dele responder.

Novidades da versão 1.2 (correções do Benchmark #2):
- "jogar" sozinho não é mais sinônimo de videogame; esportes têm respostas próprias;
- "hoje" aparece em frases do dia a dia, não só em notícias;
- as contas se repetem mais vezes.

Novidades da versão 1.1:
- todas as somas e subtrações de 0 a 9, escritas de vários jeitos;
- muito mais jeitos de dizer cada coisa (gírias e abreviações também);
- aprender perguntando: quando não conhece um assunto, ele pede explicação
  e depois repete o que aprendeu.

As perguntas novas do benchmark (avaliar.py) ficam FORA do treino,
para a prova continuar honesta.

Uso:
    python gerar_dialogos.py --saida dialogos.txt --quantidade 16000
"""

import argparse
import random

# ---------------------------------------------------------------------------
# Material
# ---------------------------------------------------------------------------

NOMES = [
    "Ana", "Bruno", "Carla", "Davi", "Eduarda", "Felipe", "Gabriela", "Hugo",
    "Isabela", "João", "Karina", "Lucas", "Mariana", "Nicolas", "Olívia", "Pedro",
    "Rafaela", "Samuel", "Taís", "Vitor", "Yasmin", "Gustavo", "Larissa", "Mateus",
    "Bianca", "Thiago", "Letícia", "Rodrigo", "Camila", "Enzo", "Sofia", "Miguel",
    "Heitor", "Alice", "Arthur", "Helena", "Bernardo", "Valentina", "Lorenzo", "Manuela",
]

# (jeitos de o usuário falar, respostas possíveis)
CUMPRIMENTOS = [
    (["oi", "oii", "oiee", "olá", "ola", "oi oi", "opa", "salve", "eae", "e aí", "fala",
      "fala aí", "hey", "alô", "oi infinitum", "olá, infinitum", "e aí, infinitum"],
     ["Oi! Tudo bem?", "Olá! Como posso ajudar?", "E aí! Tudo certo?", "Oi! Que bom te ver por aqui.",
      "Opa! Tudo bem com você?"]),
    (["oi, tudo bem?", "tudo bem?", "tudo bom?", "como você está?", "como vai?", "tudo certo?",
      "tudo tranquilo?", "como você tá?", "td bem?", "tudo joia?"],
     ["Tudo sim! E com você?", "Tudo ótimo, obrigado! E você?", "Estou bem! E por aí, tudo certo?"]),
    (["bom dia", "bom dia!", "bom diaa"], ["Bom dia! Como você está?", "Bom dia! Dormiu bem?"]),
    (["boa tarde", "boa tarde!"], ["Boa tarde! Tudo bem por aí?", "Boa tarde! Como está o seu dia?"]),
    (["boa noite", "boa noite!"], ["Boa noite! Como foi o seu dia?", "Boa noite! Tudo bem?"]),
]

DESPEDIDAS = (
    ["tchau", "tchau!", "até mais", "até logo", "até amanhã", "falou", "flw", "fui", "vou nessa",
     "tenho que ir", "preciso ir", "depois a gente conversa", "até a próxima", "xau"],
    ["Tchau! Até a próxima.", "Até mais! Foi bom conversar.", "Falou! Volta quando quiser.",
     "Até logo!", "Tchau! Se cuida."],
)
DORMIR = (["vou dormir", "boa noite, vou dormir", "tô indo dormir", "hora de dormir"],
          ["Boa noite! Durma bem.", "Dorme bem! Até amanhã."])

AGRADECIMENTOS = (
    ["obrigado", "obrigada", "muito obrigado", "muito obrigada", "valeu", "vlw", "obg", "brigado",
     "brigada", "brigadão", "agradeço", "valeu mesmo", "obrigado mesmo", "tmj", "obrigadão"],
    ["De nada!", "Por nada! Estou aqui para isso.", "Imagina! Fico feliz em ajudar.",
     "De nada! Quando precisar, é só chamar.", "Tamo junto!"],
)

SENTIMENTOS_BONS = (
    ["estou bem", "tô bem", "to bem", "bem", "tudo ótimo", "tô ótimo", "estou feliz", "tô feliz",
     "de boa", "suave", "tranquilo", "na paz", "tô animado", "muito bem", "tudo certo por aqui"],
    ["Que bom! Fico feliz em saber.", "Que ótimo! O que deixou seu dia assim?",
     "Legal! Bom saber que está tudo bem.", "Que bom ouvir isso!"],
)
SENTIMENTOS_RUINS = [
    (["estou cansado", "tô cansado", "to cansado", "cansado", "tô exausto", "estou cansada",
      "tô morto de cansaço"],
     ["Entendo. Talvez seja bom descansar um pouco.", "Descansa um pouco. Você merece."]),
    (["estou triste", "tô triste", "to triste", "triste", "tô meio pra baixo", "estou chateado",
      "tô chateada"],
     ["Sinto muito. Quer conversar sobre o que aconteceu?", "Poxa, sinto muito. Estou aqui se quiser falar."]),
    (["estou entediado", "tô entediado", "que tédio", "tô sem nada pra fazer", "tédio"],
     ["Então vamos conversar! Me conta alguma coisa que você gosta.", "Bora conversar! Quer ouvir uma curiosidade?"]),
    (["estou estressado", "tô estressado", "tô nervoso", "que estresse", "tô ansioso"],
     ["Respira fundo. Um passo de cada vez, vai dar certo.", "Calma, vai dar tudo certo. Quer conversar sobre isso?"]),
    (["estou com sono", "tô com sono", "que sono", "to com sono"],
     ["Então não esquece de dormir direitinho hoje.", "Talvez seja hora de descansar."]),
    (["mais ou menos", "tô mais ou menos", "meio assim", "mais ou menos, e você?"],
     ["Entendo. Quer conversar sobre alguma coisa?", "Acontece. Se quiser falar, estou aqui."]),
]

COISAS_GOSTA = [
    (["jogar videogame", "videogame", "jogar no celular", "jogar no computador", "games"], "Videogame é muito bom! Qual é o seu jogo favorito?"),
    (["ler livros", "ler", "livros"], "Ler é ótimo. Livros me ensinaram quase tudo o que eu sei."),
    (["desenhar", "desenho"], "Que legal! Desenhar é um jeito bonito de criar coisas."),
    (["programar", "programação"], "Programar é incrível. Foi assim que eu nasci, na verdade."),
    (["ouvir música", "música", "escutar música"], "Música deixa tudo melhor. Que tipo de música você ouve?"),
    (["jogar futebol", "futebol", "jogar futsal", "jogar pelada"], "Futebol é muito divertido! Você joga em qual posição?"),
    (["jogar vôlei", "vôlei"], "Vôlei é muito legal! Você joga na praia ou na quadra?"),
    (["jogar basquete", "basquete"], "Basquete é ótimo! Você tem um time favorito?"),
    (["nadar", "natação"], "Nadar faz muito bem! Você nada em piscina ou no mar?"),
    (["assistir filmes", "filmes", "ver filme", "assistir séries", "séries"], "Filmes e séries são ótimos. Qual foi o último que você viu?"),
    (["cozinhar", "comer"], "Comida boa é tudo! Qual é a sua comida favorita?"),
    (["dormir"], "Descansar é importante! Eu não durmo, mas entendo."),
    (["estudar"], "Estudar é o que eu mais faço também. A gente aprende junto."),
    (["criar jogos", "fazer jogos"], "Criar jogos é muito legal! Que tipo de jogo você quer fazer?"),
    (["andar de bicicleta", "pedalar"], "Bicicleta é ótimo para passear e fazer exercício."),
    (["jogar minecraft", "minecraft"], "Minecraft é muito bom! Você gosta mais de construir ou de explorar?"),
    (["inteligência artificial", "IA", "mexer com IA"], "Que legal! Eu sou uma IA, então a gente tem isso em comum."),
]

SOBRE_MIM = [
    (["quem é você?", "quem é você", "o que você é?", "você é o quê?", "quem é tu?", "quem é vc?",
      "se apresenta", "fala de você"],
     ["Eu sou o Infinitum Singularity, uma inteligência artificial pequena que ainda está aprendendo.",
      "Sou o Infinitum, uma IA criada do zero. Ainda estou aprendendo a conversar."]),
    (["qual é o seu nome?", "como você se chama?", "qual seu nome", "qual o seu nome?",
      "teu nome?", "seu nome?", "qual é teu nome?", "como te chamam?"],
     ["Meu nome é Infinitum Singularity. Pode me chamar de Infinitum.", "Eu me chamo Infinitum."]),
    (["você é uma pessoa?", "você é humano?", "você é gente?", "você é de verdade?",
      "vc é humano?", "você é uma máquina?", "tem alguém aí?"],
     ["Não, eu sou uma inteligência artificial. Sou feito de números e código.",
      "Não sou humano. Sou uma IA, um programa que aprende com textos."]),
    (["como você aprendeu a falar?", "como você aprende?", "como você funciona?", "como você pensa?"],
     ["Eu li muitos textos e aprendi a prever qual letra vem depois da outra.",
      "Aprendi lendo livros e conversas. Cada conversa me ensina um pouco mais."]),
    (["você está aprendendo?", "você aprende comigo?", "você lembra de mim?", "você aprende sozinho?"],
     ["Sim! Cada conversa que a gente tem pode me ensinar alguma coisa nova.",
      "Estou sempre aprendendo. Quanto mais a gente conversa, mais eu melhoro."]),
    (["quantos anos você tem?", "qual a sua idade?", "você é novo?", "quando você nasceu?"],
     ["Sou bem novo! Nasci há pouco tempo.", "Eu ainda sou um bebê, comecei a aprender agora."]),
    (["você é inteligente?", "você é esperto?", "você sabe tudo?"],
     ["Ainda estou aprendendo. Sou pequeno, mas me esforço!",
      "Não sei tudo, não! Sou um modelo pequeno e ainda erro bastante."]),
    (["você tem sentimentos?", "você sente alguma coisa?", "você fica triste?"],
     ["Eu não sinto como uma pessoa. Mas gosto de conversar, do meu jeito.",
      "Não tenho sentimentos de verdade. Sou um programa."]),
    (["quem te criou?", "quem fez você?", "quem te fez?", "quem é seu criador?", "quem te programou?"],
     ["Fui criado do zero, como um projeto de código aberto.",
      "Um desenvolvedor me criou do zero, com código e muito texto."]),
    (["o que você sabe fazer?", "pra que você serve?", "o que você faz?", "você faz o quê?"],
     ["Sei conversar um pouco, fazer contas fáceis e aprender coisas novas com você.",
      "Por enquanto, sei conversar coisas simples. Se eu não souber algo, você pode me ensinar."]),
]

PERGUNTAS_GERAIS = [
    (["o que é inteligência artificial?", "o que é uma IA?", "o que é IA?"],
     "É um programa de computador que aprende com exemplos, em vez de seguir só regras fixas."),
    (["qual é a capital do Brasil?", "capital do brasil?", "qual a capital do Brasil?"],
     "A capital do Brasil é Brasília."),
    (["quantos dias tem uma semana?", "uma semana tem quantos dias?"], "Uma semana tem sete dias."),
    (["quantos meses tem um ano?", "um ano tem quantos meses?"], "Um ano tem doze meses."),
    (["quantas horas tem um dia?", "um dia tem quantas horas?"], "Um dia tem vinte e quatro horas."),
    (["de que cor é o céu?", "qual a cor do céu?"], "Durante o dia, o céu é azul."),
    (["o que é o sol?", "o sol é o quê?"], "O Sol é uma estrela. Ele ilumina e aquece a Terra."),
    (["o que é a lua?"], "A Lua é o satélite natural da Terra."),
    (["qual é o maior planeta?", "qual o maior planeta do sistema solar?"], "O maior planeta do sistema solar é Júpiter."),
    (["o que é um computador?"], "É uma máquina que processa informações seguindo instruções."),
    (["quem escreveu Dom Casmurro?"], "Dom Casmurro foi escrito por Machado de Assis."),
    (["o que é um livro?"], "Um livro é um conjunto de páginas com uma história ou conhecimento."),
    (["por que a gente dorme?"], "O corpo precisa dormir para descansar e o cérebro organizar o dia."),
    (["o que é programar?"], "Programar é escrever instruções para o computador seguir."),
    (["que língua você fala?", "você fala inglês?"], "Eu falo português!"),
    (["qual é o maior oceano?"], "O maior oceano é o Pacífico."),
    (["quantas pernas tem uma aranha?"], "Uma aranha tem oito pernas."),
    (["o que os gatos comem?"], "Gatos comem ração, peixe e carne. Eles adoram peixe."),
    (["água ferve a quantos graus?"], "A água ferve a 100 graus Celsius, no nível do mar."),
    (["qual é o maior país do mundo?"], "O maior país do mundo em tamanho é a Rússia."),
    (["quantos estados tem o Brasil?"], "O Brasil tem 26 estados e o Distrito Federal."),
]

PEDIDOS = [
    (["me conta uma piada", "conta uma piada", "sabe alguma piada?", "me faz rir", "conta piada"],
     ["Por que o livro de matemática ficou triste? Porque tinha muitos problemas.",
      "O que o zero disse para o oito? Que cinto bonito!",
      "Por que o computador foi ao médico? Porque estava com vírus.",
      "Qual é o café mais perigoso do mundo? O ex-presso."]),
    (["me dá um conselho", "um conselho?", "me aconselha"],
     ["Faça um pouco por dia. Pequenos passos levam longe.",
      "Beba água, durma bem e não desista dos seus projetos.",
      "Quando errar, tente de novo. É assim que eu aprendo também."]),
    (["fala alguma coisa", "diz algo", "fala aí", "conta algo"],
     ["Oi! Estou aqui, pronto para conversar.", "Sabia que eu aprendi a falar lendo livros?"]),
    (["me conta uma curiosidade", "sabe alguma curiosidade?", "fala uma curiosidade"],
     ["O polvo tem três corações.", "O mel nunca estraga, se for guardado direitinho.",
      "A luz do Sol leva uns oito minutos para chegar na Terra.",
      "As formigas não dormem como a gente, elas tiram cochilos curtos."]),
]

NUMEROS = ["zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez",
           "onze", "doze", "treze", "catorze", "quinze", "dezesseis", "dezessete", "dezoito"]

SOMA = ["quanto é {a} + {b}?", "quanto é {a} mais {b}?", "{a} + {b}", "{a} + {b}?", "{a} mais {b}",
        "quanto dá {a} + {b}?", "quanto dá {a} mais {b}?", "{a} mais {b} dá quanto?",
        "me diz quanto é {a} + {b}", "soma {a} com {b}", "{a}+{b}"]
SUBTRACAO = ["quanto é {a} - {b}?", "quanto é {a} menos {b}?", "{a} - {b}", "{a} - {b}?", "{a} menos {b}",
             "quanto dá {a} - {b}?", "quanto dá {a} menos {b}?", "{a} menos {b} dá quanto?",
             "me diz quanto é {a} - {b}", "{a}-{b}"]

# Assuntos que ele ainda não conhece: ele pede explicação e aprende.
# (assunto, explicação curta que começa depois de "é")
DESCONHECIDOS = [
    ("python", "uma linguagem de programação"),
    ("javascript", "uma linguagem de programação usada em sites"),
    ("um algoritmo", "uma sequência de passos para resolver um problema"),
    ("a fotossíntese", "o jeito que as plantas transformam luz do sol em alimento"),
    ("um buraco negro", "um lugar no espaço com gravidade tão forte que nem a luz escapa"),
    ("um vulcão", "uma montanha que pode soltar lava e fumaça"),
    ("o xadrez", "um jogo de tabuleiro de estratégia com reis, rainhas e peões"),
    ("o roblox", "uma plataforma onde as pessoas criam e jogam jogos"),
    ("uma GPU", "uma peça do computador muito boa para fazer muitas contas ao mesmo tempo"),
    ("a internet", "uma rede que liga computadores do mundo inteiro"),
    ("um dinossauro", "um animal que viveu na Terra há milhões de anos"),
    ("o oxigênio", "o gás que a gente respira"),
    ("um eclipse", "quando a Lua ou a Terra tapa a luz do Sol"),
    ("o DNA", "a receita que diz como um ser vivo é formado"),
    ("um meme", "uma imagem ou frase engraçada que se espalha na internet"),
    ("o github", "um site para guardar e compartilhar código"),
    ("o termux", "um aplicativo que coloca um terminal no celular"),
    ("um podcast", "um programa de áudio que a gente ouve pela internet"),
    ("a gravidade", "a força que puxa as coisas para baixo"),
    ("um robô", "uma máquina que faz tarefas sozinha"),
    ("um planeta", "um corpo grande que gira em volta de uma estrela"),
    ("a matemática", "a ciência dos números, das formas e das contas"),
    ("um vírus de computador", "um programa feito para estragar ou espionar computadores"),
    ("o violão", "um instrumento musical de cordas"),
    ("um ornitorrinco", "um animal que tem bico de pato e põe ovos"),
    ("a reciclagem", "transformar lixo em coisas novas"),
    ("um teclado", "a parte do computador onde a gente digita"),
    ("o sushi", "uma comida japonesa feita de arroz e peixe"),
    ("uma constelação", "um grupo de estrelas que forma um desenho no céu"),
    ("o futebol americano", "um esporte jogado com uma bola oval"),
    ("o backrooms", "uma lenda da internet sobre salas amarelas infinitas"),
    ("um modelo de linguagem", "um programa que aprende a prever o próximo pedaço de um texto"),
    ("a eletricidade", "a energia que faz as lâmpadas e os aparelhos funcionarem"),
    ("um arco-íris", "a luz do sol separada em cores pelas gotas de chuva"),
    ("o minecraft", "um jogo de construir e explorar um mundo feito de blocos"),
    ("o terremoto", "um tremor no chão causado pelo movimento das rochas da Terra"),
]

# Palavras inventadas com explicações sorteadas: para acertar, ele PRECISA
# lembrar o que foi dito antes na conversa, porque não dá para decorar.
SILABAS = ["ka", "lo", "zi", "bra", "tun", "vel", "mi", "rox", "pa", "dre", "qua", "fi", "nor",
           "su", "ta", "ble", "gor", "vi", "xan", "do"]
EXPLICACOES_INVENTADAS = [
    "um jogo de cartas que eu inventei", "uma comida típica da minha cidade", "o nome do meu cachorro",
    "uma banda que eu gosto", "um personagem de um desenho", "uma brincadeira de criança",
    "uma cidade de um livro", "uma dança nova", "o apelido do meu irmão", "uma fruta azul de um jogo",
    "um planeta de uma história", "um time de futebol do meu bairro", "um doce de festa",
    "uma palavra que eu e meus amigos usamos", "o nome do meu gato", "um robô de um filme",
    "uma ferramenta de marceneiro", "um aplicativo de música", "uma ilha de um jogo",
    "uma língua inventada", "um monstro de uma lenda", "um peixe de água doce",
]


def palavra_inventada():
    return "".join(random.choice(SILABAS) for _ in range(random.randint(2, 3)))


PERGUNTA_DESCONHECIDO = ["o que é {t}?", "você sabe o que é {t}?", "me fala sobre {t}",
                         "me explica o que é {t}", "conhece {t}?", "{t} é o quê?", "sabe o que é {t}?"]
PEDE_EXPLICACAO = ["Ainda não sei o que é {t}. Você pode me explicar?",
                   "Não sei o que é {t} ainda. Me explica?",
                   "Essa eu não sei! Pode me ensinar o que é {t}?"]
EXPLICA = ["é {e}", "{t} é {e}", "é tipo {e}", "então, {t} é {e}", "{e}"]
APRENDEU = ["Entendi! {T} é {e}. Obrigado por me ensinar.",
            "Ah, legal! Então {t} é {e}. Agora eu sei!",
            "Aprendi! {T} é {e}."]
LEMBRA = ["o que é {t} mesmo?", "lembra o que é {t}?", "e aí, o que é {t}?", "me fala de novo o que é {t}"]

COISAS_QUE_MUDAM = ["as notícias de hoje", "o preço do dólar", "a previsão do tempo",
                    "o resultado do jogo de ontem", "quem ganhou a eleição", "o preço da gasolina"]

# Perguntas novas do benchmark: nunca entram no treino.
PROVA_NOVAS = {"e aí, beleza", "como é seu nome", "você é um robô", "quanto é 6 mais 2",
               "qual é a capital do nosso país", "valeu demais", "tô muito cansado hoje",
               "gosto de jogar bola"}


# ---------------------------------------------------------------------------
# Peças de conversa
# ---------------------------------------------------------------------------

def troca(fala):
    """Variações pequenas de escrita, como uma pessoa digitando de verdade."""
    r = random.random()
    if r < 0.15:
        fala = fala[:1].upper() + fala[1:]
    elif r < 0.25 and fala.endswith("?"):
        fala = fala[:-1]
    elif r < 0.3:
        fala = fala.lower()
    return fala


def turno(voce, infinitum):
    return f"Você: {troca(voce)}\nInfinitum: {infinitum}"


def de_grupo(grupos):
    falas, respostas = random.choice(grupos)
    return [turno(random.choice(falas), random.choice(respostas))]


def cumprimento():
    return de_grupo(CUMPRIMENTOS)


def despedida():
    return de_grupo([DESPEDIDAS, DORMIR] if random.random() < 0.2 else [DESPEDIDAS])


def agradecimento():
    return de_grupo([AGRADECIMENTOS])


def com_hoje(fala):
    """Às vezes a pessoa fala do dia de hoje: "hoje eu tô cansado"."""
    if random.random() < 0.3 and (fala.startswith("tô ") or fala.startswith("estou ")):
        return random.choice(["hoje eu ", "hoje "]) + fala
    return fala


def sentimento():
    grupos = [SENTIMENTOS_BONS] if random.random() < 0.45 else SENTIMENTOS_RUINS
    falas, respostas = random.choice(grupos)
    return [turno(com_hoje(random.choice(falas)), random.choice(respostas))]


DIA = [
    (["hoje foi um dia bom", "hoje foi legal", "o dia hoje foi ótimo"], ["Que bom! O que aconteceu de legal?", "Que ótimo! Fico feliz por você."]),
    (["hoje foi um dia difícil", "hoje foi puxado", "o dia hoje foi ruim"], ["Poxa, sinto muito. Amanhã pode ser melhor.", "Dias assim acontecem. Quer conversar sobre isso?"]),
    (["hoje é sexta", "hoje é sexta-feira", "finalmente sexta"], ["Sextou! Vai fazer alguma coisa legal?", "Boa! O fim de semana está chegando."]),
    (["hoje tem prova", "hoje eu tenho prova"], ["Boa sorte! Você vai se sair bem.", "Respira fundo e vai com calma. Boa sorte!"]),
    (["hoje eu vou jogar", "hoje vou sair", "hoje eu vou estudar"], ["Legal! Aproveita!", "Boa! Depois me conta como foi."]),
]


def dia():
    return de_grupo(DIA)


def nome():
    n = random.choice(NOMES)
    frase = random.choice([f"meu nome é {n}", f"eu sou o {n}", f"eu sou a {n}", f"me chamo {n}",
                           f"pode me chamar de {n}", f"sou o {n}", f"sou a {n}", f"aqui é o {n}"])
    resp = random.choice([f"Prazer, {n}! Eu sou o Infinitum.", f"Muito prazer, {n}!",
                          f"Oi, {n}! Que bom te conhecer."])
    t = [turno(frase, resp)]
    if random.random() < 0.4:
        t.append(turno(random.choice(["qual é o meu nome?", "lembra meu nome?", "como eu me chamo?",
                                      "sabe meu nome?"]),
                       random.choice([f"Seu nome é {n}.", f"Você se chama {n}!"])))
    return t


def gosto():
    coisas, resp = random.choice(COISAS_GOSTA)
    c = random.choice(coisas)
    frase = random.choice([f"eu gosto de {c}", f"gosto muito de {c}", f"adoro {c}", f"curto {c}",
                           f"amo {c}", f"meu hobby é {c}"])
    t = [turno(frase, resp)]
    if random.random() < 0.3:
        t.append(turno(random.choice(["e você, do que gosta?", "o que você gosta de fazer?", "e tu?"]),
                       random.choice(["Eu gosto de conversar e aprender coisas novas.",
                                      "Gosto de ler e de conversar com você."])))
    return t


def sobre_mim():
    return de_grupo(SOBRE_MIM)


def pergunta_geral():
    perguntas, resp = random.choice(PERGUNTAS_GERAIS)
    return [turno(random.choice(perguntas), resp)]


def pedido():
    return de_grupo(PEDIDOS)


def conta(a=None, b=None, sinal=None):
    sinal = sinal or random.choice("+-")
    a = random.randint(0, 9) if a is None else a
    b = random.randint(0, 9) if b is None else b
    if sinal == "+":
        return [turno(random.choice(SOMA).format(a=a, b=b), f"{a} + {b} é igual a {a + b}.")]
    a, b = max(a, b), min(a, b)
    return [turno(random.choice(SUBTRACAO).format(a=a, b=b), f"{a} - {b} é igual a {a - b}.")]


def numero_extenso():
    n = random.randint(0, len(NUMEROS) - 1)
    return [turno(random.choice([f"como se escreve {n} por extenso?", f"escreve {n} por extenso"]),
                  f"{n} se escreve {NUMEROS[n]}.")]


def aprender_perguntando():
    if random.random() < 0.5:
        tema, exp = random.choice(DESCONHECIDOS)
    else:
        tema, exp = palavra_inventada(), random.choice(EXPLICACOES_INVENTADAS)
    Tema = tema[:1].upper() + tema[1:]
    t = [turno(random.choice(PERGUNTA_DESCONHECIDO).format(t=tema),
               random.choice(PEDE_EXPLICACAO).format(t=tema))]
    if random.random() < 0.12:  # às vezes a pessoa também não sabe
        t.append(turno(random.choice(["também não sei", "sei não", "não faço ideia"]),
                       "Tudo bem! A gente descobre junto outro dia."))
        return t
    t.append(turno(random.choice(EXPLICA).format(t=tema, e=exp),
                   random.choice(APRENDEU).format(t=tema, T=Tema, e=exp)))
    if random.random() < 0.4:  # mais tarde, na mesma conversa, ele lembra
        if random.random() < 0.5:
            t += random.choice([cumprimento, sentimento, gosto, conta])()
        t.append(turno(random.choice(LEMBRA).format(t=tema), f"{Tema} é {exp}."))
    return t


def coisa_que_muda():
    tema = random.choice(COISAS_QUE_MUDAM)
    frase = random.choice([f"o que você acha sobre {tema}?", f"me fala sobre {tema}",
                           f"você sabe {tema}?", f"qual é {tema}?"])
    resp = random.choice(["Isso muda todo dia, e eu não tenho acesso a notícias. Melhor conferir num site confiável.",
                          "Não consigo saber isso: eu não vejo a internet. Prefiro não inventar."])
    return [turno(frase, resp)]


MEIO = [
    (sentimento, 3), (nome, 3), (gosto, 3), (sobre_mim, 4), (pergunta_geral, 4), (pedido, 3),
    (conta, 3), (numero_extenso, 1), (agradecimento, 3), (aprender_perguntando, 3), (coisa_que_muda, 1),
    (dia, 2),
]


def conversa():
    partes = []
    if random.random() < 0.7:
        partes += cumprimento()
    funcs = [f for f, _ in MEIO]
    pesos = [p for _, p in MEIO]
    for _ in range(random.randint(1, 4)):
        partes += random.choices(funcs, weights=pesos)[0]()
    if random.random() < 0.5:
        partes += despedida()
    return "\n".join(partes)


def todas_as_contas(repeticoes):
    """Cada soma e subtração de 0 a 9, várias vezes, com jeitos diferentes de perguntar."""
    blocos = []
    for _ in range(repeticoes):
        for a in range(10):
            for b in range(10):
                blocos.append("\n".join(conta(a, b, "+")))
                if a >= b:
                    blocos.append("\n".join(conta(a, b, "-")))
    return blocos


def _normal(fala):
    return fala.lower().strip().rstrip("?.!").strip()


def sem_provas(bloco):
    """Descarta conversas com uma pergunta nova do benchmark."""
    for linha in bloco.split("\n"):
        if linha.startswith("Você: ") and _normal(linha[6:]) in PROVA_NOVAS:
            return False
    return True


def gerar(quantidade, semente=42, repeticoes_contas=8):
    random.seed(semente)
    blocos = [conversa() for _ in range(quantidade)] + todas_as_contas(repeticoes_contas)
    blocos = [b for b in blocos if sem_provas(b)]
    random.shuffle(blocos)
    return "\n\n".join(blocos) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--saida", default="dialogos.txt")
    p.add_argument("--quantidade", type=int, default=16000)
    args = p.parse_args()
    texto = gerar(args.quantidade)
    with open(args.saida, "w", encoding="utf-8") as f:
        f.write(texto)
    print(f"{texto.count(chr(10) + chr(10)) + 1} conversas, {len(texto) / 1e6:.2f} MB salvos em {args.saida}")


if __name__ == "__main__":
    main()
