<div align="center">

# ∞ Infinitum Singularity

**Um modelo de linguagem próprio, treinado do zero.**

Sem API de ninguém. Os pesos são meus.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/josedavimoura579-ai/infinitum-singularity/blob/main/treinar_no_colab.ipynb)

</div>

---

## O que é

O Infinitum Singularity é um **modelo de linguagem pequeno** (*small language model*) no estilo GPT.
Ele lê texto, caractere por caractere, e aprende a prever o que vem a seguir.
Depois de treinado, ele consegue escrever textos novos no estilo do que leu.

A versão 1.0 começou como um experimento no celular e se perdeu.
Esta é a retomada: agora com o código no GitHub e o progresso salvo no Google Drive, para não perder nada de novo.

## Por dentro

| | |
|---|---|
| Arquitetura | Transformer *decoder-only* (estilo GPT) |
| Tamanho padrão | ~10 milhões de parâmetros |
| Camadas | 6 blocos, 6 cabeças de atenção |
| Contexto | 256 caracteres |
| Tokenização | por caractere (funciona com acentos) |
| Treino | PyTorch, com precisão mista na GPU |

## Como treinar

O jeito mais fácil é pelo **Google Colab**, que dá GPU de graça:

1. Toque no botão **Abrir no Colab** lá em cima.
2. Ative a GPU: *Ambiente de execução → Alterar o tipo → GPU (T4)*.
3. Rode as células de cima para baixo.

O treino roda em sessões de 30 minutos. A cada 250 passos, um **checkpoint** é salvo no Google Drive.
Se o Colab desconectar, é só rodar tudo de novo: ele continua de onde parou.

### Usar o seu próprio texto

Coloque um arquivo `input.txt` na pasta `infinitum` do seu Google Drive.
O modelo vai aprender com ele. Livros, conversas, histórias, o que você quiser.
Quanto mais texto, melhor: o ideal é 1 MB ou mais.

## Arquivos

```
model.py                 arquitetura do modelo
tokenizer.py             transforma texto em números e de volta
train.py                 treino com checkpoints e retomada automática
sample.py                gera texto com o modelo treinado
treinar_no_colab.ipynb   notebook pronto para o Google Colab
```

## Rodando no computador

```bash
pip install -r requirements.txt
python train.py --data data/input.txt --out_dir checkpoints --max_minutes 30
python sample.py --out_dir checkpoints --prompt "Era uma vez"
```

Sem GPU funciona, mas fica bem mais lento.

## Próximos passos

- [ ] Primeiro treino completo
- [ ] Treinar com um texto grande em português
- [ ] Tokenizador por subpalavras (BPE)
- [ ] Modelo maior
- [ ] Ajuste para conversa (versão chat)

---

<div align="center">
<sub>Infinitum Singularity · criado por josedavimoura579-ai, com uma ajudinha do Claude</sub>
</div>
