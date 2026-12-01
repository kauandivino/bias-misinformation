"""Estudo 4 (adendo A2): proveniência nas representações do BERTimbau congelado.

Módulos (todos só LEEM artefatos já congelados; nenhuma extração nova):
- ``common``: caminhos, visões de caminhos e portão do adendo A2;
- ``ridge``: sonda linear ridge em forma fechada com caminho de regularização;
- ``boot``: bootstrap ponderado para macro-F1 multiclasse e decomposição do AUROC em pares
  dentro/entre fontes;
- ``probes``: sondagem camada a camada (E4.1);
- ``tension``: tensão E1 × E2 (T1, T2) e brechas do A1 (G2 agregação do LODO, G3 truncamento);
- ``erasure``: apagamento linear da fonte (LEACE condicional, marginal e controle aleatório; E4.3);
- ``cgrid``: brecha G1 (grade de C estendida) reaproveitando o avaliador congelado de hipóteses;
- ``report``: decisões e relatório do adendo.

O pacote fica FORA de ``provbias.encoders``/``experiments``/``eval``/``models`` para não alterar as
dependências dos estágios congelados (E1/E2 e A1).
"""
