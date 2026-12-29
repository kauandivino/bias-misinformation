"""Adendo A7 — detector mitigado e rótulos locais JUNTOS (projeto/preregistro_A7.md).

Só CPU, sem treinar nenhum detector. O A6 mostrou que, com 50 rótulos da fonte nova, um classificador
treinado só neles supera o detector transferido com o limiar ajustado. O A7 treina um classificador
sobre os dois sinais ao mesmo tempo (embedding congelado do item + escore do detector) nos MESMOS k
rótulos e pergunta se ele supera cada sinal separado:

- contra só os rótulos (H9a): o detector ainda acrescenta algo?
- contra o detector com limiar ajustado (H9b): treinar rende mais que ajustar o limiar?
- detector mitigado contra detector comum, no uso conjunto (H9c): a mitigação ainda importa?
"""
