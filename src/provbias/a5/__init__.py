"""Adendo A5 — mitigação do atalho de proveniência DURANTE o treino (projeto/preregistro_A5.md).

Ajusta o BERTimbau-base com a MESMA receita do A3 (``a3.finetune``), trocando só o objetivo de treino:

- ``rw``  — reponderação fonte × rótulo (cada fonte com as duas classes em pesos iguais);
- ``poe`` — produto de especialistas com o prior P(y | fonte) do treino como modelo de viés;
- ``adv`` — adversário de fonte com inversão de gradiente sobre a representação do detector;
- ``dro`` — Group DRO sobre os grupos (fonte, rótulo).

A referência (ERM) são os ajustes do A3 (mesma semente por fold). A parte de GPU (``a5-finetune``)
roda no Kaggle com duas GPUs em paralelo; a análise (``a5-analysis``) roda nesta máquina.
"""
