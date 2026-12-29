"""Adendo A6 — mitigação no treino + poucos rótulos no limiar (projeto/preregistro_A6.md).

Só CPU, sem treinar nenhum detector: combina as predições fora da fonte (LODO) do A5 com o ajuste de
limiar de k rótulos do A4 (motor ``provbias.a4.engine``, importado sem mudança) e compara a receita
completa com a mesma receita sem cada ingrediente:

- sem a mitigação: ERM + k rótulos no limiar (H8a);
- sem o detector de outras fontes: classificador treinado SÓ nos mesmos k rótulos (H8b);
- sem os rótulos: detector mitigado com limiar 0,5 (leitura R1).
"""
