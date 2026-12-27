"""Adendo A4 — calibração e limiar de decisão fora da fonte (projeto/preregistro_A4.md).

Pergunta: quanto do macro-F1 perdido no LODO (deixa-uma-fonte-de-fora) vem do LIMIAR de decisão, e não
do ranqueamento, e quanto dessa perda métodos realizáveis (sem rótulos ou com poucos rótulos da fonte
nova) recuperam? Usa só as predições já congeladas do E2 (TF-IDF), do A1 (BERTimbau congelado) e do A3
(BERTimbau ajustado); nenhum modelo é retreinado. Todas as correções são transformações MONÓTONAS do
escore: o AUROC não muda (verificação V3), só a decisão.
"""
