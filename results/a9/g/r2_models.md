| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| BERTimbau | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.013 | -0.028 | 0.004 | 0.005 | compatível com igualdade |
| BERTimbau | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.103 | 0.085 | 0.121 | 0.007 | positivo |
| BERTimbau | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.051 | 0.044 | 0.057 | 0.000 | positivo |
| XLM-R | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.005 | -0.019 | 0.010 | 0.003 | compatível com igualdade |
| XLM-R | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.074 | 0.056 | 0.094 | 0.007 | positivo |
| XLM-R | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.032 | -0.003 | 0.069 | 0.018 | compatível com igualdade |
| RoBERTaCrawlPT | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.046 | -0.068 | -0.025 | 0.008 | negativo |
| RoBERTaCrawlPT | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.136 | 0.116 | 0.156 | 0.005 | positivo |
| RoBERTaCrawlPT | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | -0.025 | -0.051 | 0.002 | 0.013 | compatível com igualdade |
