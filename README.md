<div align="center">

# ∞ Infinitum Singularity

**Um modelo de linguagem treinado do zero, sem depender da API de nenhuma outra IA.**

🚧 *Em desenvolvimento: ainda não existe um modelo treinado. Por enquanto, o repositório tem o código para criar e treinar o modelo.*

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/josedavimoura579-ai/infinitum-singularity/blob/main/treinar_no_colab.ipynb)

</div>

---

## Sobre o projeto

O Infinitum Singularity é um **modelo de linguagem pequeno** (*small language model*) no estilo GPT, escrito do zero em PyTorch.
Ele lê texto caractere por caractere e aprende a prever o que vem a seguir.
Depois de treinado, consegue escrever textos novos no estilo do que leu.

O objetivo é construir uma IA própria, passo a passo, entendendo cada parte de como ela funciona.

### Conversa que aprende com você

O Infinitum treina com milhares de diálogos simples em português, então aprende a conversar em turnos (*Você* / *Infinitum*).
Ele é pequeno: responde bem a cumprimentos e perguntas simples, mas ainda erra bastante.

Durante a conversa ele pode **aprender com você**:

- cada conversa é salva e, ao final, ele treina alguns passos com ela;
- o texto antigo entra junto nesse treino, para ele não esquecer o que já sabia;
- com `/corrigir`, você ensina a resposta certa quando ele erra;
- quando não sabe algo, ele pede: *“Não sei o que é X. Me explica?”*, e guarda a sua explicação em `conhecimentos.jsonl`;
- antes de cada aprendizado, uma cópia de segurança é salva e pode ser restaurada.

## A família Infinitum

Os modelos têm nomes das partes de um buraco negro, de dentro para fora. Quanto mais longe do centro, maior o modelo.

| Família | No espaço | Modelo |
|---|---|---|
| **Singularity** | o ponto minúsculo e infinitamente denso no centro | pequeno (este repositório) |
| Horizon | o horizonte de eventos, de onde nada escapa | médio (ideia) |
| Photon | a esfera de fótons, onde a luz gira em volta | grande (ideia) |
| Accretion | o disco de matéria brilhante em volta | muito grande (ideia) |
| Quasar | o buraco negro gigante que brilha mais que galáxias | o maior (ideia) |

## Versões

| Versão | O que mudou |
|---|---|
| 1.0 | Primeiro modelo: conversas simples e livros do Machado de Assis. Benchmark #1: 3º lugar na prova de texto, 17/20 na de conversa. |
| 1.1 | Todas as contas de 0 a 9; muitos jeitos de dizer cada coisa; pede explicação quando não sabe; enxerga 512 letras de uma vez (antes 256); validação misturada; correções e ensinamentos entram no treino do zero. Benchmark #2: ficou atrás da 1.0 (2,74 bits por letra; 14/20 na conversa). |
| 1.2 | Corrige o que o Benchmark #2 achou: “jogar” não vira mais videogame, “hoje” aparece em frases do dia a dia, livros de volta à proporção da 1.0 (com Quincas Borba), contas repetidas mais vezes, treino mais longo (9.000 passos) e taxa de aprendizado que diminui até o fim. Benchmark #3: 19/20 na conversa (recorde, 8/8 nas novas), mas 3,35 bits por letra no texto: sinal de decoreba. |

### Vigia da decoreba

Durante o treino, o `train.py` lê o `vigia.txt`, um texto que não está no treino nem no benchmark, e mede os bits por letra a cada avaliação. Se o modelo começa a decorar o treino, esse número para de cair e sobe. O modelo do melhor momento fica salvo em `vigia.pt`, e o benchmark testa os dois.

## Arquitetura

| | |
|---|---|
| Tipo | Transformer *decoder-only* (estilo GPT) |
| Tamanho padrão | ~10 milhões de parâmetros |
| Camadas | 6 blocos, 6 cabeças de atenção |
| Contexto | 512 caracteres (1.1) |
| Tokenização | por caractere (funciona com acentos) |
| Treino | PyTorch, com precisão mista na GPU |

Todos esses valores podem ser alterados nos argumentos do `train.py`.

## Usar no Google Colab

O Colab oferece GPU gratuita. O projeto tem três notebooks:

| Notebook | Para quê | |
|---|---|---|
| 🏋️ Treinar | treina o modelo do zero ou continua de onde parou | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/josedavimoura579-ai/infinitum-singularity/blob/main/treinar_no_colab.ipynb) |
| 💬 Conversar | conversa com o Infinitum e ensina coisas novas | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/josedavimoura579-ai/infinitum-singularity/blob/main/conversar.ipynb) |
| 🏆 Benchmark | a disputa contra outros modelos pequenos | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/josedavimoura579-ai/infinitum-singularity/blob/main/benchmark.ipynb) |

Em todos eles:

1. Ative a GPU em *Ambiente de execução → Alterar o tipo de ambiente de execução → GPU (T4)*.
2. Rode as células de cima para baixo.

Tudo fica salvo na pasta `infinitum` do seu Google Drive: o modelo, as conversas, as cópias de segurança e os resultados do benchmark.
O treino roda em sessões de 30 minutos. Se o Colab desconectar, rode de novo e ele continua de onde parou.

### Texto de treino

Sem um arquivo seu, o notebook junta dois tipos de texto:

- **Conversas** geradas pelo `gerar_dialogos.py`, para ele aprender a conversar.
- **Livros do Machado de Assis** (domínio público, do Projeto Gutenberg), para dar vocabulário em português.

Para usar o seu próprio texto, coloque um arquivo `input.txt` na pasta `infinitum` do Google Drive.

## Treinar no computador

```bash
pip install -r requirements.txt
python train.py --data data/input.txt --out_dir checkpoints --max_minutes 30
python chat.py --out_dir checkpoints --aprender
```

Funciona sem GPU, mas fica bem mais lento.

## Benchmark

O `avaliar.py` aplica duas provas:

- **Texto:** mede os *bits por letra* num texto inédito em português. Quanto menor, melhor. Serve para comparar com qualquer modelo do Hugging Face.
- **Conversa:** 20 perguntas com respostas esperadas. Só para o Infinitum.

```bash
python avaliar.py --out_dir checkpoints --disputa --com_backups
```

## Arquivos

```
model.py                 arquitetura do modelo
tokenizer.py             transforma texto em números e de volta
train.py                 treino com checkpoints e retomada automática
sample.py                gera texto com um modelo treinado
gerar_dialogos.py        cria as conversas de treino em português
chat.py                  conversa com o modelo e aprende com você
restaurar.py             desfaz um aprendizado, voltando a uma cópia de segurança
memoria.py               guarda o que você ensina e aplica as correções no treino
guardar_versao.py        guarda o modelo atual como uma versão (ex.: 1.0)
vigia.txt                texto fora do treino que vigia a decoreba
avaliar.py               benchmark: compara o Infinitum com versões antigas e outros modelos
treinar_no_colab.ipynb   notebook de treino
conversar.ipynb          notebook para conversar
benchmark.ipynb          notebook do benchmark
```

## Roadmap

- [x] Arquitetura do modelo
- [x] Treino com checkpoints e retomada
- [x] Notebook para o Google Colab
- [x] Primeiro treino completo
- [x] Treino em português
- [x] Chat com aprendizado contínuo
- [x] Benchmark
- [x] Mais conversas de treino, mais variadas (1.1)
- [x] Aprender perguntando (1.1)
- [x] Benchmark #2: 1.0 contra 1.1
- [x] Benchmark #3: 1.2
- [x] Vigia da decoreba
- [ ] Benchmark #4: último passo contra vigia
- [ ] Tokenizador por subpalavras (BPE)
- [ ] Modelo maior
