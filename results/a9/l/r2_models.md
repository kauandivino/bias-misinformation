| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| TF-IDF | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.003 | -0.015 | 0.009 | 0.000 | compatível com igualdade |
| TF-IDF | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.097 | 0.084 | 0.111 | 0.000 | positivo |
| TF-IDF | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.032 | 0.023 | 0.040 | 0.000 | positivo |
| BERTimbau congelado | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.038 | -0.052 | -0.023 | 0.000 | negativo |
| BERTimbau congelado | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.126 | 0.113 | 0.138 | 0.000 | positivo |
| BERTimbau congelado | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.052 | 0.045 | 0.059 | 0.000 | positivo |
