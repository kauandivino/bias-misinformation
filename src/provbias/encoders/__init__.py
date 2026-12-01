"""Família linear sobre representações pré-treinadas CONGELADAS (adendo de pré-registro A1).

Pacote separado de ``provbias.experiments``/``provbias.models`` de propósito: o código congelado do
pré-registro original (E1/E2 com TF-IDF) não é tocado, e os estágios DVC já confirmados continuam
válidos. Aqui só muda a REPRESENTAÇÃO do texto; protocolos, splits, baselines, métricas, bootstrap
e critérios de decisão são os mesmos (reutilizados, não reimplementados).
"""
