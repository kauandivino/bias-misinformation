"""Adendo A3: ajuste fino do BERTimbau-base (família F2) em GPU gratuita (Kaggle/Colab).

Dividido em duas partes:
- **GPU** (``finetune``): ajusta o encoder com uma cabeça linear sobre a média da última camada (a
  MESMA representação do detector do A1), na matriz reduzida pré-registrada, e grava predições e
  representações. Roda no Kaggle/Colab a partir do corpus RECONSTRUÍDO das fontes originais (nenhum
  texto sai desta máquina; ADR 0007), conferido pelos hashes congelados.
- **CPU** (``integrate``, ``analysis``): importa e verifica as saídas, aplica o avaliador CONGELADO
  de hipóteses (H2, H3a), reaplica as análises do A2 (sondas por camada e LEACE) com o código
  congelado de ``provbias.e4`` e compara pareadamente TF-IDF × congelado × ajustado.

O pacote fica fora dos pacotes congelados para não alterar as dependências dos estágios já
confirmados (E1/E2, A1, A2).
"""
