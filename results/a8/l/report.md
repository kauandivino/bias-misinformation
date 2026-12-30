# A8, parte L — detectores lineares (CPU)

Média de 5 fontes nunca vistas no treino do detector e de 2 modelos. Decisões com IC de 99% em k = 20; leituras com IC de 95%.


## Conclusões

- soma: **inconclusiva**
- mitigacao: **refutada**

## Decisões

| hipotese | estatistica | estimativa | ic_low | ic_high | dp_semente | nivel | sesoi | decisao | direcao |
|---|---|---|---|---|---|---|---|---|---|
| H10a·L | soma(PoE) − só os rótulos | 0.020 | 0.012 | 0.028 | 0.000 | 0.990 | 0.020 | inconclusiva | positivo |
| H10b·L | soma(PoE) − detector PoE com o limiar ajustado | 0.062 | 0.049 | 0.076 | 0.000 | 0.990 | 0.020 | suportada | positivo |
| H10c·L | soma(PoE) − soma(ERM) | 0.012 | 0.008 | 0.016 | 0.000 | 0.990 | 0.020 | refutada | positivo |


## N1 — controle negativo: soma com o escore embaralhado − só os rótulos

| medida | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|
| macro-F1 | -0.067 | -0.076 | -0.057 | 0.000 | negativo |
| AUROC | -0.075 | -0.091 | -0.058 | 0.000 | negativo |


## Sensibilidades (S1–S5)

| sensibilidade | hipotese | estimativa | ic_low | ic_high | decisao | direcao |
|---|---|---|---|---|---|---|
| S1: sem a fonte covid19br | H10a·L | 0.013 | 0.005 | 0.021 | inconclusiva | positivo |
| S1: sem a fonte covid19br | H10b·L | 0.066 | 0.050 | 0.081 | suportada | positivo |
| S1: sem a fonte covid19br | H10c·L | 0.009 | 0.005 | 0.012 | refutada | positivo |
| S1: sem a fonte fakebr | H10a·L | 0.022 | 0.014 | 0.031 | suportada | positivo |
| S1: sem a fonte fakebr | H10b·L | 0.056 | 0.040 | 0.073 | suportada | positivo |
| S1: sem a fonte fakebr | H10c·L | 0.011 | 0.006 | 0.016 | refutada | positivo |
| S1: sem a fonte fakewhatsapp_br | H10a·L | 0.014 | 0.006 | 0.024 | inconclusiva | positivo |
| S1: sem a fonte fakewhatsapp_br | H10b·L | 0.072 | 0.057 | 0.088 | suportada | positivo |
| S1: sem a fonte fakewhatsapp_br | H10c·L | 0.009 | 0.005 | 0.013 | refutada | positivo |
| S1: sem a fonte llm4br300 | H10a·L | 0.026 | 0.017 | 0.035 | suportada | positivo |
| S1: sem a fonte llm4br300 | H10b·L | 0.049 | 0.038 | 0.060 | suportada | positivo |
| S1: sem a fonte llm4br300 | H10c·L | 0.016 | 0.011 | 0.021 | inconclusiva | positivo |
| S1: sem a fonte selau_pfn | H10a·L | 0.023 | 0.014 | 0.033 | suportada | positivo |
| S1: sem a fonte selau_pfn | H10b·L | 0.068 | 0.052 | 0.084 | suportada | positivo |
| S1: sem a fonte selau_pfn | H10c·L | 0.014 | 0.009 | 0.019 | refutada | positivo |
| S2: sem TF-IDF | H10a·L | 0.014 | 0.006 | 0.024 | inconclusiva | positivo |
| S2: sem TF-IDF | H10b·L | 0.069 | 0.053 | 0.085 | suportada | positivo |
| S2: sem TF-IDF | H10c·L | 0.011 | 0.006 | 0.016 | refutada | positivo |
| S2: sem BERTimbau congelado | H10a·L | 0.025 | 0.018 | 0.033 | suportada | positivo |
| S2: sem BERTimbau congelado | H10b·L | 0.056 | 0.043 | 0.070 | suportada | positivo |
| S2: sem BERTimbau congelado | H10c·L | 0.012 | 0.008 | 0.017 | refutada | positivo |
| S3: um sorteio por réplica | H10a·L | 0.020 | 0.000 | 0.044 | inconclusiva | positivo |
| S3: um sorteio por réplica | H10b·L | 0.062 | 0.023 | 0.095 | suportada | positivo |
| S3: um sorteio por réplica | H10c·L | 0.012 | 0.001 | 0.024 | inconclusiva | positivo |
| S4: sem quase-duplicatas dos rotulados | H10a·L | 0.020 | 0.012 | 0.028 | inconclusiva | positivo |
| S4: sem quase-duplicatas dos rotulados | H10b·L | 0.062 | 0.048 | 0.076 | suportada | positivo |
| S4: sem quase-duplicatas dos rotulados | H10c·L | 0.012 | 0.008 | 0.016 | refutada | positivo |
| S5: tamanho de interesse 0,03 (= A6, A7) | H10a·L | 0.020 | 0.012 | 0.028 | refutada | positivo |
| S5: tamanho de interesse 0,03 (= A6, A7) | H10b·L | 0.062 | 0.049 | 0.076 | suportada | positivo |
| S5: tamanho de interesse 0,03 (= A6, A7) | H10c·L | 0.012 | 0.008 | 0.016 | refutada | positivo |


## R1 — níveis de macro-F1 por k

| membro | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| média | 10 | só os rótulos | 0.658 | 0.638 | 0.676 | 0.000 |
| média | 10 | PoE, limiar ajustado | 0.651 | 0.640 | 0.661 | 0.000 |
| média | 10 | soma com PoE | 0.693 | 0.676 | 0.707 | 0.000 |
| média | 10 | ERM, limiar ajustado | 0.631 | 0.619 | 0.641 | 0.000 |
| média | 10 | soma com ERM | 0.680 | 0.662 | 0.695 | 0.000 |
| média | 20 | só os rótulos | 0.701 | 0.686 | 0.715 | 0.000 |
| média | 20 | PoE, limiar ajustado | 0.659 | 0.650 | 0.667 | 0.000 |
| média | 20 | soma com PoE | 0.721 | 0.709 | 0.732 | 0.000 |
| média | 20 | ERM, limiar ajustado | 0.639 | 0.630 | 0.648 | 0.000 |
| média | 20 | soma com ERM | 0.709 | 0.696 | 0.721 | 0.000 |
| média | 50 | só os rótulos | 0.749 | 0.738 | 0.758 | 0.000 |
| média | 50 | PoE, limiar ajustado | 0.665 | 0.656 | 0.673 | 0.000 |
| média | 50 | soma com PoE | 0.752 | 0.743 | 0.759 | 0.000 |
| média | 50 | ERM, limiar ajustado | 0.646 | 0.639 | 0.653 | 0.000 |
| média | 50 | soma com ERM | 0.741 | 0.733 | 0.749 | 0.000 |
| TF-IDF | 10 | só os rótulos | 0.658 | 0.638 | 0.676 | 0.000 |
| TF-IDF | 10 | PoE, limiar ajustado | 0.663 | 0.651 | 0.673 | 0.000 |
| TF-IDF | 10 | soma com PoE | 0.698 | 0.681 | 0.712 | 0.000 |
| TF-IDF | 10 | ERM, limiar ajustado | 0.643 | 0.629 | 0.653 | 0.000 |
| TF-IDF | 10 | soma com ERM | 0.684 | 0.667 | 0.700 | 0.000 |
| TF-IDF | 20 | só os rótulos | 0.701 | 0.686 | 0.715 | 0.000 |
| TF-IDF | 20 | PoE, limiar ajustado | 0.671 | 0.661 | 0.680 | 0.000 |
| TF-IDF | 20 | soma com PoE | 0.726 | 0.714 | 0.737 | 0.000 |
| TF-IDF | 20 | ERM, limiar ajustado | 0.652 | 0.643 | 0.661 | 0.000 |
| TF-IDF | 20 | soma com ERM | 0.714 | 0.701 | 0.726 | 0.000 |
| TF-IDF | 50 | só os rótulos | 0.749 | 0.738 | 0.758 | 0.000 |
| TF-IDF | 50 | PoE, limiar ajustado | 0.677 | 0.667 | 0.686 | 0.000 |
| TF-IDF | 50 | soma com PoE | 0.758 | 0.749 | 0.765 | 0.000 |
| TF-IDF | 50 | ERM, limiar ajustado | 0.659 | 0.652 | 0.666 | 0.000 |
| TF-IDF | 50 | soma com ERM | 0.747 | 0.738 | 0.755 | 0.000 |
| BERTimbau congelado | 10 | só os rótulos | 0.658 | 0.638 | 0.676 | 0.000 |
| BERTimbau congelado | 10 | PoE, limiar ajustado | 0.639 | 0.626 | 0.652 | 0.000 |
| BERTimbau congelado | 10 | soma com PoE | 0.688 | 0.671 | 0.703 | 0.000 |
| BERTimbau congelado | 10 | ERM, limiar ajustado | 0.620 | 0.606 | 0.631 | 0.000 |
| BERTimbau congelado | 10 | soma com ERM | 0.675 | 0.657 | 0.691 | 0.000 |
| BERTimbau congelado | 20 | só os rótulos | 0.701 | 0.686 | 0.715 | 0.000 |
| BERTimbau congelado | 20 | PoE, limiar ajustado | 0.647 | 0.635 | 0.658 | 0.000 |
| BERTimbau congelado | 20 | soma com PoE | 0.716 | 0.703 | 0.727 | 0.000 |
| BERTimbau congelado | 20 | ERM, limiar ajustado | 0.627 | 0.616 | 0.637 | 0.000 |
| BERTimbau congelado | 20 | soma com ERM | 0.704 | 0.691 | 0.716 | 0.000 |
| BERTimbau congelado | 50 | só os rótulos | 0.749 | 0.738 | 0.758 | 0.000 |
| BERTimbau congelado | 50 | PoE, limiar ajustado | 0.653 | 0.642 | 0.664 | 0.000 |
| BERTimbau congelado | 50 | soma com PoE | 0.746 | 0.737 | 0.754 | 0.000 |
| BERTimbau congelado | 50 | ERM, limiar ajustado | 0.633 | 0.623 | 0.643 | 0.000 |
| BERTimbau congelado | 50 | soma com ERM | 0.736 | 0.727 | 0.744 | 0.000 |


## R1 — contrastes por k

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| média | 10 | soma(PoE) − só os rótulos | 0.035 | 0.028 | 0.042 | 0.000 | positivo |
| média | 10 | soma(PoE) − detector PoE com o limiar ajustado | 0.042 | 0.031 | 0.052 | 0.000 | positivo |
| média | 10 | soma(PoE) − soma(ERM) | 0.013 | 0.010 | 0.017 | 0.000 | positivo |
| média | 20 | soma(PoE) − só os rótulos | 0.020 | 0.014 | 0.026 | 0.000 | positivo |
| média | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.062 | 0.052 | 0.073 | 0.000 | positivo |
| média | 20 | soma(PoE) − soma(ERM) | 0.012 | 0.009 | 0.015 | 0.000 | positivo |
| média | 50 | soma(PoE) − só os rótulos | 0.002 | -0.002 | 0.008 | 0.000 | compatível com igualdade |
| média | 50 | soma(PoE) − detector PoE com o limiar ajustado | 0.087 | 0.078 | 0.095 | 0.000 | positivo |
| média | 50 | soma(PoE) − soma(ERM) | 0.010 | 0.008 | 0.013 | 0.000 | positivo |


## R2 — por modelo

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| TF-IDF | 10 | soma(PoE) − só os rótulos | 0.040 | 0.033 | 0.047 | 0.000 | positivo |
| TF-IDF | 10 | soma(PoE) − detector PoE com o limiar ajustado | 0.035 | 0.024 | 0.046 | 0.000 | positivo |
| TF-IDF | 10 | soma(PoE) − soma(ERM) | 0.013 | 0.010 | 0.017 | 0.000 | positivo |
| TF-IDF | 20 | soma(PoE) − só os rótulos | 0.025 | 0.019 | 0.031 | 0.000 | positivo |
| TF-IDF | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.056 | 0.045 | 0.067 | 0.000 | positivo |
| TF-IDF | 20 | soma(PoE) − soma(ERM) | 0.012 | 0.009 | 0.015 | 0.000 | positivo |
| TF-IDF | 50 | soma(PoE) − só os rótulos | 0.008 | 0.004 | 0.014 | 0.000 | positivo |
| TF-IDF | 50 | soma(PoE) − detector PoE com o limiar ajustado | 0.081 | 0.071 | 0.091 | 0.000 | positivo |
| TF-IDF | 50 | soma(PoE) − soma(ERM) | 0.011 | 0.007 | 0.014 | 0.000 | positivo |
| BERTimbau congelado | 10 | soma(PoE) − só os rótulos | 0.030 | 0.022 | 0.037 | 0.000 | positivo |
| BERTimbau congelado | 10 | soma(PoE) − detector PoE com o limiar ajustado | 0.049 | 0.036 | 0.060 | 0.000 | positivo |
| BERTimbau congelado | 10 | soma(PoE) − soma(ERM) | 0.013 | 0.009 | 0.016 | 0.000 | positivo |
| BERTimbau congelado | 20 | soma(PoE) − só os rótulos | 0.014 | 0.008 | 0.022 | 0.000 | positivo |
| BERTimbau congelado | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.069 | 0.057 | 0.081 | 0.000 | positivo |
| BERTimbau congelado | 20 | soma(PoE) − soma(ERM) | 0.011 | 0.008 | 0.015 | 0.000 | positivo |
| BERTimbau congelado | 50 | soma(PoE) − só os rótulos | -0.004 | -0.009 | 0.003 | 0.000 | compatível com igualdade |
| BERTimbau congelado | 50 | soma(PoE) − detector PoE com o limiar ajustado | 0.093 | 0.082 | 0.104 | 0.000 | positivo |
| BERTimbau congelado | 50 | soma(PoE) − soma(ERM) | 0.010 | 0.006 | 0.013 | 0.000 | positivo |


## R3 — por fonte

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| covid19br | 20 | soma(PoE) − só os rótulos | 0.048 | 0.030 | 0.065 | 0.000 | positivo |
| covid19br | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.048 | 0.029 | 0.067 | 0.000 | positivo |
| covid19br | 20 | soma(PoE) − soma(ERM) | 0.025 | 0.012 | 0.035 | 0.000 | positivo |
| fakebr | 20 | soma(PoE) − só os rótulos | 0.010 | -0.003 | 0.027 | 0.000 | compatível com igualdade |
| fakebr | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.087 | 0.073 | 0.100 | 0.000 | positivo |
| fakebr | 20 | soma(PoE) − soma(ERM) | 0.014 | 0.010 | 0.018 | 0.000 | positivo |
| fakewhatsapp_br | 20 | soma(PoE) − só os rótulos | 0.041 | 0.027 | 0.055 | 0.000 | positivo |
| fakewhatsapp_br | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.022 | 0.004 | 0.039 | 0.000 | positivo |
| fakewhatsapp_br | 20 | soma(PoE) − soma(ERM) | 0.022 | 0.016 | 0.029 | 0.000 | positivo |
| llm4br300 | 20 | soma(PoE) − só os rótulos | -0.006 | -0.016 | 0.003 | 0.000 | compatível com igualdade |
| llm4br300 | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.115 | 0.078 | 0.149 | 0.000 | positivo |
| llm4br300 | 20 | soma(PoE) − soma(ERM) | -0.005 | -0.012 | 0.000 | 0.000 | compatível com igualdade |
| selau_pfn | 20 | soma(PoE) − só os rótulos | 0.006 | -0.003 | 0.015 | 0.000 | compatível com igualdade |
| selau_pfn | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.039 | 0.020 | 0.060 | 0.000 | positivo |
| selau_pfn | 20 | soma(PoE) − soma(ERM) | 0.003 | 0.002 | 0.004 | 0.000 | positivo |


## R4 — ranqueamento (AUROC): contrastes

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| média | 20 | soma(PoE) − só os rótulos | 0.032 | 0.011 | 0.057 | 0.000 | positivo |
| média | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.070 | 0.037 | 0.095 | 0.000 | positivo |
| média | 20 | soma(PoE) − soma(ERM) | 0.016 | 0.008 | 0.026 | 0.000 | positivo |


## R4 — ranqueamento (AUROC): níveis

| membro | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| média | 20 | só os rótulos | 0.775 | 0.722 | 0.819 | 0.000 |
| média | 20 | PoE, limiar ajustado | 0.737 | 0.729 | 0.746 | 0.000 |
| média | 20 | soma com PoE | 0.807 | 0.775 | 0.833 | 0.000 |
| média | 20 | ERM, limiar ajustado | 0.707 | 0.700 | 0.713 | 0.000 |
| média | 20 | soma com ERM | 0.791 | 0.754 | 0.821 | 0.000 |
| TF-IDF | 20 | só os rótulos | 0.775 | 0.722 | 0.819 | 0.000 |
| TF-IDF | 20 | PoE, limiar ajustado | 0.755 | 0.747 | 0.764 | 0.000 |
| TF-IDF | 20 | soma com PoE | 0.815 | 0.784 | 0.841 | 0.000 |
| TF-IDF | 20 | ERM, limiar ajustado | 0.724 | 0.717 | 0.731 | 0.000 |
| TF-IDF | 20 | soma com ERM | 0.800 | 0.763 | 0.830 | 0.000 |
| BERTimbau congelado | 20 | só os rótulos | 0.775 | 0.722 | 0.819 | 0.000 |
| BERTimbau congelado | 20 | PoE, limiar ajustado | 0.720 | 0.708 | 0.731 | 0.000 |
| BERTimbau congelado | 20 | soma com PoE | 0.799 | 0.766 | 0.825 | 0.000 |
| BERTimbau congelado | 20 | ERM, limiar ajustado | 0.689 | 0.679 | 0.698 | 0.000 |
| BERTimbau congelado | 20 | soma com ERM | 0.782 | 0.744 | 0.813 | 0.000 |


## R5 — risco de um único sorteio

| membro | fonte | k | frac_abaixo_so_rotulos | frac_abaixo_detector | frac_abaixo_dos_dois | p05_vs_melhor |
|---|---|---|---|---|---|---|
| TF-IDF | covid19br | 10 | 0.000 | 0.276 | 0.000 | -0.053 |
| TF-IDF | covid19br | 20 | 0.001 | 0.084 | 0.000 | -0.012 |
| TF-IDF | covid19br | 50 | 0.003 | 0.001 | 0.000 | 0.009 |
| TF-IDF | fakebr | 10 | 0.031 | 0.027 | 0.000 | -0.002 |
| TF-IDF | fakebr | 20 | 0.327 | 0.000 | 0.000 | -0.017 |
| TF-IDF | fakebr | 50 | 0.963 | 0.000 | 0.000 | -0.044 |
| TF-IDF | fakewhatsapp_br | 10 | 0.000 | 0.462 | 0.000 | -0.059 |
| TF-IDF | fakewhatsapp_br | 20 | 0.000 | 0.261 | 0.000 | -0.041 |
| TF-IDF | fakewhatsapp_br | 50 | 0.004 | 0.028 | 0.000 | 0.003 |
| TF-IDF | llm4br300 | 10 | 0.432 | 0.001 | 0.000 | -0.014 |
| TF-IDF | llm4br300 | 20 | 0.501 | 0.000 | 0.000 | -0.015 |
| TF-IDF | llm4br300 | 50 | 0.430 | 0.000 | 0.000 | -0.012 |
| TF-IDF | selau_pfn | 10 | 0.126 | 0.143 | 0.000 | -0.022 |
| TF-IDF | selau_pfn | 20 | 0.301 | 0.081 | 0.000 | -0.013 |
| TF-IDF | selau_pfn | 50 | 0.568 | 0.013 | 0.000 | -0.013 |
| BERTimbau congelado | covid19br | 10 | 0.006 | 0.164 | 0.000 | -0.038 |
| BERTimbau congelado | covid19br | 20 | 0.039 | 0.034 | 0.000 | -0.004 |
| BERTimbau congelado | covid19br | 50 | 0.280 | 0.000 | 0.000 | -0.014 |
| BERTimbau congelado | fakebr | 10 | 0.059 | 0.043 | 0.000 | -0.007 |
| BERTimbau congelado | fakebr | 20 | 0.381 | 0.000 | 0.000 | -0.025 |
| BERTimbau congelado | fakebr | 50 | 0.962 | 0.000 | 0.000 | -0.047 |
| BERTimbau congelado | fakewhatsapp_br | 10 | 0.039 | 0.288 | 0.000 | -0.048 |
| BERTimbau congelado | fakewhatsapp_br | 20 | 0.059 | 0.143 | 0.000 | -0.026 |
| BERTimbau congelado | fakewhatsapp_br | 50 | 0.227 | 0.010 | 0.000 | -0.015 |
| BERTimbau congelado | llm4br300 | 10 | 0.575 | 0.010 | 0.000 | -0.035 |
| BERTimbau congelado | llm4br300 | 20 | 0.604 | 0.004 | 0.000 | -0.037 |
| BERTimbau congelado | llm4br300 | 50 | 0.651 | 0.000 | 0.000 | -0.033 |
| BERTimbau congelado | selau_pfn | 10 | 0.245 | 0.138 | 0.000 | -0.022 |
| BERTimbau congelado | selau_pfn | 20 | 0.494 | 0.098 | 0.001 | -0.020 |
| BERTimbau congelado | selau_pfn | 50 | 0.811 | 0.023 | 0.001 | -0.021 |


## Detectores fora da fonte

| modelo | metodo | semente | fonte | auroc | macro_f1_limiar_05 |
|---|---|---|---|---|---|
| BERTimbau congelado | erm | 0 | média | 0.689 | 0.606 |
| BERTimbau congelado | poe | 0 | média | 0.720 | 0.605 |
| TF-IDF | erm | 0 | média | 0.724 | 0.587 |
| TF-IDF | poe | 0 | média | 0.755 | 0.591 |
| TF-IDF | poe | 0 | covid19br | 0.775 | 0.507 |
| TF-IDF | erm | 0 | covid19br | 0.675 | 0.442 |
| BERTimbau congelado | poe | 0 | covid19br | 0.725 | 0.571 |
| BERTimbau congelado | erm | 0 | covid19br | 0.627 | 0.550 |
| TF-IDF | poe | 0 | fakebr | 0.781 | 0.707 |
| TF-IDF | erm | 0 | fakebr | 0.735 | 0.673 |
| BERTimbau congelado | poe | 0 | fakebr | 0.795 | 0.721 |
| BERTimbau congelado | erm | 0 | fakebr | 0.738 | 0.605 |
| TF-IDF | poe | 0 | fakewhatsapp_br | 0.678 | 0.514 |
| TF-IDF | erm | 0 | fakewhatsapp_br | 0.599 | 0.472 |
| BERTimbau congelado | poe | 0 | fakewhatsapp_br | 0.624 | 0.532 |
| BERTimbau congelado | erm | 0 | fakewhatsapp_br | 0.578 | 0.543 |
| TF-IDF | poe | 0 | llm4br300 | 0.918 | 0.840 |
| TF-IDF | erm | 0 | llm4br300 | 0.987 | 0.939 |
| BERTimbau congelado | poe | 0 | llm4br300 | 0.859 | 0.792 |
| BERTimbau congelado | erm | 0 | llm4br300 | 0.934 | 0.900 |
| TF-IDF | poe | 0 | selau_pfn | 0.624 | 0.388 |
| TF-IDF | erm | 0 | selau_pfn | 0.624 | 0.408 |
| BERTimbau congelado | poe | 0 | selau_pfn | 0.594 | 0.408 |
| BERTimbau congelado | erm | 0 | selau_pfn | 0.569 | 0.434 |


## Ajustes lineares (PoE)

| fonte | representacao | C | val_macro_f1 | auroc_poe | auroc_erm |
|---|---|---|---|---|---|
| covid19br | tfidf | 4.000 | 0.732 | 0.775 | 0.675 |
| covid19br | bert | 0.100 | 0.718 | 0.725 | 0.627 |
| fakebr | tfidf | 4.000 | 0.647 | 0.781 | 0.735 |
| fakebr | bert | 1.000 | 0.628 | 0.795 | 0.738 |
| fakewhatsapp_br | tfidf | 4.000 | 0.728 | 0.678 | 0.599 |
| fakewhatsapp_br | bert | 1.000 | 0.735 | 0.624 | 0.578 |
| llm4br300 | tfidf | 4.000 | 0.703 | 0.918 | 0.987 |
| llm4br300 | bert | 0.100 | 0.694 | 0.859 | 0.934 |
| selau_pfn | tfidf | 4.000 | 0.837 | 0.624 | 0.624 |
| selau_pfn | bert | 0.010 | 0.824 | 0.594 | 0.569 |


## Verificações

- V2_a7: {'ok': True, 'max_abs_diff': 0.0, 'n': 45000}
- N1_placebo_ok: True
