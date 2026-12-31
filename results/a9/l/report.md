# A9, parte L — detectores lineares (CPU)

Média de 4 fontes que nunca entraram no projeto antes e de 2 modelos. Decisões com IC de 98.75% em k = 20; leituras com IC de 95%.


## Conclusões

- soma: **refutada**
- mitigacao: **suportada**
- depende: **{'H12c·L': ['S1: sem BRACE.br']}**

## Decisões

| hipotese | estatistica | estimativa | ic_low | ic_high | dp_semente | nivel | sesoi | decisao | direcao |
|---|---|---|---|---|---|---|---|---|---|
| H12a·L | soma(PoE) − só os rótulos (macro-F1) | -0.020 | -0.036 | -0.005 | 0.000 | 0.988 | 0.020 | refutada | negativo |
| H12b·L | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.111 | 0.098 | 0.125 | 0.000 | 0.988 | 0.020 | suportada | positivo |
| H12c·L | detector PoE − detector ERM, sem rótulos (AUROC) | 0.042 | 0.033 | 0.050 | 0.000 | 0.988 | 0.020 | suportada | positivo |


## N1 — controle negativo: soma com o escore embaralhado − só os rótulos

| medida | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|
| macro-F1 | -0.082 | -0.095 | -0.069 | 0.000 | negativo |
| AUROC | -0.089 | -0.108 | -0.065 | 0.000 | negativo |


## Sensibilidades (S1–S6)

| sensibilidade | hipotese | estimativa | ic_low | ic_high | decisao | direcao |
|---|---|---|---|---|---|---|
| S1: sem WhaVax | H12a·L | -0.041 | -0.058 | -0.024 | refutada | negativo |
| S1: sem WhaVax | H12b·L | 0.143 | 0.126 | 0.159 | suportada | positivo |
| S1: sem WhaVax | H12c·L | 0.046 | 0.037 | 0.057 | suportada | positivo |
| S1: sem FakeTweet.Br | H12a·L | -0.020 | -0.033 | -0.006 | refutada | negativo |
| S1: sem FakeTweet.Br | H12b·L | 0.126 | 0.113 | 0.140 | suportada | positivo |
| S1: sem FakeTweet.Br | H12c·L | 0.053 | 0.046 | 0.060 | suportada | positivo |
| S1: sem FakeTrue.Br | H12a·L | -0.001 | -0.019 | 0.019 | refutada | compatível com igualdade |
| S1: sem FakeTrue.Br | H12b·L | 0.076 | 0.058 | 0.093 | suportada | positivo |
| S1: sem FakeTrue.Br | H12c·L | 0.058 | 0.047 | 0.069 | suportada | positivo |
| S1: sem BRACE.br | H12a·L | -0.019 | -0.039 | 0.001 | refutada | compatível com igualdade |
| S1: sem BRACE.br | H12b·L | 0.101 | 0.085 | 0.118 | suportada | positivo |
| S1: sem BRACE.br | H12c·L | 0.009 | -0.002 | 0.021 | inconclusiva | compatível com igualdade |
| S2: sem TF-IDF | H12a·L | -0.038 | -0.055 | -0.019 | refutada | negativo |
| S2: sem TF-IDF | H12b·L | 0.126 | 0.109 | 0.143 | suportada | positivo |
| S2: sem TF-IDF | H12c·L | 0.052 | 0.042 | 0.061 | suportada | positivo |
| S2: sem BERTimbau congelado | H12a·L | -0.003 | -0.018 | 0.013 | refutada | compatível com igualdade |
| S2: sem BERTimbau congelado | H12b·L | 0.097 | 0.081 | 0.114 | suportada | positivo |
| S2: sem BERTimbau congelado | H12c·L | 0.032 | 0.021 | 0.042 | suportada | positivo |
| S3: um sorteio por réplica | H12a·L | -0.020 | -0.054 | 0.024 | inconclusiva | compatível com igualdade |
| S3: um sorteio por réplica | H12b·L | 0.111 | 0.066 | 0.142 | suportada | positivo |
| S4: sem quase-duplicatas dos rotulados | H12a·L | -0.020 | -0.035 | -0.005 | refutada | negativo |
| S4: sem quase-duplicatas dos rotulados | H12b·L | 0.111 | 0.098 | 0.125 | suportada | positivo |
| S5: tamanho de interesse 0,03 | H12a·L | -0.020 | -0.036 | -0.005 | refutada | negativo |
| S5: tamanho de interesse 0,03 | H12b·L | 0.111 | 0.098 | 0.125 | suportada | positivo |
| S5: tamanho de interesse 0,03 | H12c·L | 0.042 | 0.033 | 0.050 | suportada | positivo |
| S6: WhaVax sem os empates dos anotadores | H12a·L | -0.020 | -0.035 | -0.005 | refutada | negativo |
| S6: WhaVax sem os empates dos anotadores | H12b·L | 0.112 | 0.099 | 0.126 | suportada | positivo |
| S6: WhaVax sem os empates dos anotadores | H12c·L | 0.042 | 0.034 | 0.051 | suportada | positivo |


## R1 — níveis de macro-F1 por k

| grupo | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| média | 10 | só os rótulos | 0.712 | 0.689 | 0.736 | 0.000 |
| média | 10 | PoE, limiar ajustado | 0.618 | 0.603 | 0.633 | 0.000 |
| média | 10 | soma com PoE | 0.707 | 0.688 | 0.726 | 0.000 |
| média | 10 | ERM, limiar ajustado | 0.585 | 0.571 | 0.600 | 0.000 |
| média | 10 | soma com ERM | 0.693 | 0.674 | 0.713 | 0.000 |
| média | 20 | só os rótulos | 0.756 | 0.736 | 0.776 | 0.000 |
| média | 20 | PoE, limiar ajustado | 0.625 | 0.611 | 0.638 | 0.000 |
| média | 20 | soma com PoE | 0.736 | 0.720 | 0.752 | 0.000 |
| média | 20 | ERM, limiar ajustado | 0.592 | 0.578 | 0.605 | 0.000 |
| média | 20 | soma com ERM | 0.722 | 0.706 | 0.738 | 0.000 |
| média | 50 | só os rótulos | 0.807 | 0.789 | 0.821 | 0.000 |
| média | 50 | PoE, limiar ajustado | 0.630 | 0.616 | 0.644 | 0.000 |
| média | 50 | soma com PoE | 0.767 | 0.752 | 0.781 | 0.000 |
| média | 50 | ERM, limiar ajustado | 0.596 | 0.582 | 0.610 | 0.000 |
| média | 50 | soma com ERM | 0.753 | 0.738 | 0.767 | 0.000 |


## R1 — contrastes por k

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| média | 10 | soma(PoE) − só os rótulos (macro-F1) | -0.004 | -0.018 | 0.008 | 0.000 | compatível com igualdade |
| média | 10 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.089 | 0.077 | 0.101 | 0.000 | positivo |
| média | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.020 | -0.033 | -0.008 | 0.000 | negativo |
| média | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.111 | 0.100 | 0.123 | 0.000 | positivo |
| média | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.042 | 0.035 | 0.049 | 0.000 | positivo |
| média | 50 | soma(PoE) − só os rótulos (macro-F1) | -0.040 | -0.051 | -0.028 | 0.000 | negativo |
| média | 50 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.137 | 0.126 | 0.148 | 0.000 | positivo |


## R2 — por modelo

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| TF-IDF | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.003 | -0.015 | 0.009 | 0.000 | compatível com igualdade |
| TF-IDF | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.097 | 0.084 | 0.111 | 0.000 | positivo |
| TF-IDF | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.032 | 0.023 | 0.040 | 0.000 | positivo |
| BERTimbau congelado | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.038 | -0.052 | -0.023 | 0.000 | negativo |
| BERTimbau congelado | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.126 | 0.113 | 0.138 | 0.000 | positivo |
| BERTimbau congelado | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.052 | 0.045 | 0.059 | 0.000 | positivo |


## R3 — por fonte

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| WhaVax | 20 | soma(PoE) − só os rótulos (macro-F1) | 0.041 | 0.018 | 0.070 | 0.000 | positivo |
| WhaVax | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.017 | -0.006 | 0.039 | 0.000 | compatível com igualdade |
| WhaVax | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.028 | 0.014 | 0.041 | 0.000 | positivo |
| FakeTweet.Br | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.021 | -0.054 | 0.014 | 0.000 | compatível com igualdade |
| FakeTweet.Br | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.067 | 0.036 | 0.097 | 0.000 | positivo |
| FakeTweet.Br | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.008 | -0.014 | 0.029 | 0.000 | compatível com igualdade |
| FakeTrue.Br | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.078 | -0.096 | -0.062 | 0.000 | negativo |
| FakeTrue.Br | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.218 | 0.200 | 0.235 | 0.000 | positivo |
| FakeTrue.Br | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | -0.008 | -0.014 | -0.002 | 0.000 | negativo |
| BRACE.br | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.023 | -0.033 | -0.013 | 0.000 | negativo |
| BRACE.br | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.143 | 0.128 | 0.158 | 0.000 | positivo |
| BRACE.br | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.140 | 0.134 | 0.146 | 0.000 | positivo |


## R3 — níveis por fonte e k

| grupo | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| WhaVax | 10 | só os rótulos | 0.560 | 0.517 | 0.605 | 0.000 |
| WhaVax | 10 | PoE, limiar ajustado | 0.617 | 0.591 | 0.646 | 0.000 |
| WhaVax | 10 | soma com PoE | 0.618 | 0.585 | 0.651 | 0.000 |
| WhaVax | 10 | ERM, limiar ajustado | 0.589 | 0.562 | 0.619 | 0.000 |
| WhaVax | 10 | soma com ERM | 0.601 | 0.569 | 0.636 | 0.000 |
| WhaVax | 20 | só os rótulos | 0.601 | 0.559 | 0.639 | 0.000 |
| WhaVax | 20 | PoE, limiar ajustado | 0.625 | 0.596 | 0.653 | 0.000 |
| WhaVax | 20 | soma com PoE | 0.642 | 0.610 | 0.672 | 0.000 |
| WhaVax | 20 | ERM, limiar ajustado | 0.593 | 0.566 | 0.622 | 0.000 |
| WhaVax | 20 | soma com ERM | 0.626 | 0.593 | 0.658 | 0.000 |
| WhaVax | 50 | só os rótulos | 0.652 | 0.619 | 0.683 | 0.000 |
| WhaVax | 50 | PoE, limiar ajustado | 0.629 | 0.602 | 0.656 | 0.000 |
| WhaVax | 50 | soma com PoE | 0.670 | 0.640 | 0.699 | 0.000 |
| WhaVax | 50 | ERM, limiar ajustado | 0.596 | 0.569 | 0.624 | 0.000 |
| WhaVax | 50 | soma com ERM | 0.654 | 0.623 | 0.685 | 0.000 |
| FakeTweet.Br | 10 | só os rótulos | 0.615 | 0.559 | 0.674 | 0.000 |
| FakeTweet.Br | 10 | PoE, limiar ajustado | 0.573 | 0.529 | 0.617 | 0.000 |
| FakeTweet.Br | 10 | soma com PoE | 0.613 | 0.564 | 0.662 | 0.000 |
| FakeTweet.Br | 10 | ERM, limiar ajustado | 0.565 | 0.521 | 0.612 | 0.000 |
| FakeTweet.Br | 10 | soma com ERM | 0.610 | 0.560 | 0.660 | 0.000 |
| FakeTweet.Br | 20 | só os rótulos | 0.669 | 0.611 | 0.716 | 0.000 |
| FakeTweet.Br | 20 | PoE, limiar ajustado | 0.581 | 0.535 | 0.625 | 0.000 |
| FakeTweet.Br | 20 | soma com PoE | 0.648 | 0.597 | 0.692 | 0.000 |
| FakeTweet.Br | 20 | ERM, limiar ajustado | 0.576 | 0.530 | 0.620 | 0.000 |
| FakeTweet.Br | 20 | soma com ERM | 0.643 | 0.593 | 0.690 | 0.000 |
| FakeTweet.Br | 50 | só os rótulos | 0.744 | 0.692 | 0.788 | 0.000 |
| FakeTweet.Br | 50 | PoE, limiar ajustado | 0.584 | 0.537 | 0.629 | 0.000 |
| FakeTweet.Br | 50 | soma com PoE | 0.693 | 0.643 | 0.735 | 0.000 |
| FakeTweet.Br | 50 | ERM, limiar ajustado | 0.583 | 0.533 | 0.628 | 0.000 |
| FakeTweet.Br | 50 | soma com ERM | 0.688 | 0.639 | 0.732 | 0.000 |
| FakeTrue.Br | 10 | só os rótulos | 0.845 | 0.793 | 0.886 | 0.000 |
| FakeTrue.Br | 10 | PoE, limiar ajustado | 0.580 | 0.562 | 0.597 | 0.000 |
| FakeTrue.Br | 10 | soma com PoE | 0.777 | 0.739 | 0.806 | 0.000 |
| FakeTrue.Br | 10 | ERM, limiar ajustado | 0.589 | 0.570 | 0.606 | 0.000 |
| FakeTrue.Br | 10 | soma com ERM | 0.777 | 0.740 | 0.807 | 0.000 |
| FakeTrue.Br | 20 | só os rótulos | 0.881 | 0.845 | 0.912 | 0.000 |
| FakeTrue.Br | 20 | PoE, limiar ajustado | 0.585 | 0.570 | 0.599 | 0.000 |
| FakeTrue.Br | 20 | soma com PoE | 0.802 | 0.779 | 0.823 | 0.000 |
| FakeTrue.Br | 20 | ERM, limiar ajustado | 0.596 | 0.581 | 0.610 | 0.000 |
| FakeTrue.Br | 20 | soma com ERM | 0.803 | 0.778 | 0.824 | 0.000 |
| FakeTrue.Br | 50 | só os rótulos | 0.916 | 0.895 | 0.934 | 0.000 |
| FakeTrue.Br | 50 | PoE, limiar ajustado | 0.590 | 0.576 | 0.603 | 0.000 |
| FakeTrue.Br | 50 | soma com PoE | 0.826 | 0.811 | 0.839 | 0.000 |
| FakeTrue.Br | 50 | ERM, limiar ajustado | 0.601 | 0.589 | 0.614 | 0.000 |
| FakeTrue.Br | 50 | soma com ERM | 0.827 | 0.811 | 0.840 | 0.000 |
| BRACE.br | 10 | só os rótulos | 0.826 | 0.778 | 0.868 | 0.000 |
| BRACE.br | 10 | PoE, limiar ajustado | 0.701 | 0.677 | 0.719 | 0.000 |
| BRACE.br | 10 | soma com PoE | 0.821 | 0.780 | 0.853 | 0.000 |
| BRACE.br | 10 | ERM, limiar ajustado | 0.596 | 0.579 | 0.610 | 0.000 |
| BRACE.br | 10 | soma com ERM | 0.784 | 0.747 | 0.814 | 0.000 |
| BRACE.br | 20 | só os rótulos | 0.875 | 0.842 | 0.905 | 0.000 |
| BRACE.br | 20 | PoE, limiar ajustado | 0.709 | 0.694 | 0.722 | 0.000 |
| BRACE.br | 20 | soma com PoE | 0.852 | 0.825 | 0.875 | 0.000 |
| BRACE.br | 20 | ERM, limiar ajustado | 0.601 | 0.589 | 0.613 | 0.000 |
| BRACE.br | 20 | soma com ERM | 0.817 | 0.794 | 0.837 | 0.000 |
| BRACE.br | 50 | só os rótulos | 0.916 | 0.894 | 0.934 | 0.000 |
| BRACE.br | 50 | PoE, limiar ajustado | 0.717 | 0.706 | 0.728 | 0.000 |
| BRACE.br | 50 | soma com PoE | 0.880 | 0.864 | 0.892 | 0.000 |
| BRACE.br | 50 | ERM, limiar ajustado | 0.606 | 0.595 | 0.616 | 0.000 |
| BRACE.br | 50 | soma com ERM | 0.842 | 0.829 | 0.855 | 0.000 |


## R4 — por tipo de fonte

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| mesma origem para os dois rótulos | 20 | soma(PoE) − só os rótulos (macro-F1) | 0.010 | -0.010 | 0.032 | 0.000 | compatível com igualdade |
| mesma origem para os dois rótulos | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.042 | 0.023 | 0.061 | 0.000 | positivo |
| mesma origem para os dois rótulos | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.018 | 0.005 | 0.031 | 0.000 | positivo |
| origem diferente por rótulo | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.051 | -0.062 | -0.041 | 0.000 | negativo |
| origem diferente por rótulo | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.180 | 0.169 | 0.192 | 0.000 | positivo |
| origem diferente por rótulo | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.066 | 0.062 | 0.070 | 0.000 | positivo |


## R4 — níveis por tipo de fonte

| grupo | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| mesma origem para os dois rótulos | 20 | só os rótulos | 0.635 | 0.600 | 0.665 | 0.000 |
| mesma origem para os dois rótulos | 20 | PoE, limiar ajustado | 0.603 | 0.577 | 0.628 | 0.000 |
| mesma origem para os dois rótulos | 20 | soma com PoE | 0.645 | 0.614 | 0.670 | 0.000 |
| mesma origem para os dois rótulos | 20 | ERM, limiar ajustado | 0.585 | 0.559 | 0.609 | 0.000 |
| mesma origem para os dois rótulos | 20 | soma com ERM | 0.634 | 0.605 | 0.661 | 0.000 |
| origem diferente por rótulo | 20 | só os rótulos | 0.878 | 0.856 | 0.901 | 0.000 |
| origem diferente por rótulo | 20 | PoE, limiar ajustado | 0.647 | 0.637 | 0.657 | 0.000 |
| origem diferente por rótulo | 20 | soma com PoE | 0.827 | 0.810 | 0.843 | 0.000 |
| origem diferente por rótulo | 20 | ERM, limiar ajustado | 0.598 | 0.589 | 0.608 | 0.000 |
| origem diferente por rótulo | 20 | soma com ERM | 0.810 | 0.794 | 0.825 | 0.000 |


## R5 — ranqueamento (AUROC) por fonte

| grupo | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| WhaVax | 20 | só os rótulos | 0.676 | 0.495 | 0.771 | 0.000 |
| WhaVax | 20 | PoE, limiar ajustado | 0.706 | 0.673 | 0.737 | 0.000 |
| WhaVax | 20 | soma com PoE | 0.731 | 0.638 | 0.790 | 0.000 |
| WhaVax | 20 | ERM, limiar ajustado | 0.678 | 0.645 | 0.711 | 0.000 |
| WhaVax | 20 | soma com ERM | 0.715 | 0.620 | 0.778 | 0.000 |
| FakeTweet.Br | 20 | só os rótulos | 0.747 | 0.552 | 0.851 | 0.000 |
| FakeTweet.Br | 20 | PoE, limiar ajustado | 0.604 | 0.536 | 0.673 | 0.000 |
| FakeTweet.Br | 20 | soma com PoE | 0.707 | 0.602 | 0.789 | 0.000 |
| FakeTweet.Br | 20 | ERM, limiar ajustado | 0.597 | 0.529 | 0.664 | 0.000 |
| FakeTweet.Br | 20 | soma com ERM | 0.705 | 0.600 | 0.788 | 0.000 |
| FakeTrue.Br | 20 | só os rótulos | 0.973 | 0.949 | 0.986 | 0.000 |
| FakeTrue.Br | 20 | PoE, limiar ajustado | 0.633 | 0.618 | 0.648 | 0.000 |
| FakeTrue.Br | 20 | soma com PoE | 0.901 | 0.870 | 0.921 | 0.000 |
| FakeTrue.Br | 20 | ERM, limiar ajustado | 0.641 | 0.627 | 0.656 | 0.000 |
| FakeTrue.Br | 20 | soma com ERM | 0.899 | 0.866 | 0.919 | 0.000 |
| BRACE.br | 20 | só os rótulos | 0.967 | 0.929 | 0.985 | 0.000 |
| BRACE.br | 20 | PoE, limiar ajustado | 0.794 | 0.785 | 0.804 | 0.000 |
| BRACE.br | 20 | soma com PoE | 0.950 | 0.929 | 0.963 | 0.000 |
| BRACE.br | 20 | ERM, limiar ajustado | 0.655 | 0.642 | 0.667 | 0.000 |
| BRACE.br | 20 | soma com ERM | 0.916 | 0.886 | 0.934 | 0.000 |


## R6 — risco de um único sorteio

| membro | fonte | k | frac_abaixo_so_rotulos | frac_abaixo_detector | frac_abaixo_dos_dois | p05_vs_melhor |
|---|---|---|---|---|---|---|
| TF-IDF | brace_br | 10 | 0.555 | 0.001 | 0.000 | -0.029 |
| TF-IDF | brace_br | 20 | 0.886 | 0.000 | 0.000 | -0.039 |
| TF-IDF | brace_br | 50 | 0.999 | 0.000 | 0.000 | -0.048 |
| TF-IDF | faketrue_br | 10 | 0.926 | 0.000 | 0.000 | -0.058 |
| TF-IDF | faketrue_br | 20 | 0.990 | 0.000 | 0.000 | -0.064 |
| TF-IDF | faketrue_br | 50 | 1.000 | 0.000 | 0.000 | -0.069 |
| TF-IDF | faketweet_br | 10 | 0.271 | 0.183 | 0.005 | -0.063 |
| TF-IDF | faketweet_br | 20 | 0.424 | 0.045 | 0.003 | -0.051 |
| TF-IDF | faketweet_br | 50 | 0.752 | 0.000 | 0.000 | -0.067 |
| TF-IDF | whavax | 10 | 0.017 | 0.380 | 0.001 | -0.067 |
| TF-IDF | whavax | 20 | 0.066 | 0.202 | 0.003 | -0.033 |
| TF-IDF | whavax | 50 | 0.199 | 0.024 | 0.000 | -0.017 |
| BERTimbau congelado | brace_br | 10 | 0.738 | 0.001 | 0.000 | -0.044 |
| BERTimbau congelado | brace_br | 20 | 0.961 | 0.000 | 0.000 | -0.055 |
| BERTimbau congelado | brace_br | 50 | 1.000 | 0.000 | 0.000 | -0.063 |
| BERTimbau congelado | faketrue_br | 10 | 0.999 | 0.000 | 0.000 | -0.159 |
| BERTimbau congelado | faketrue_br | 20 | 1.000 | 0.000 | 0.000 | -0.162 |
| BERTimbau congelado | faketrue_br | 50 | 1.000 | 0.000 | 0.000 | -0.166 |
| BERTimbau congelado | faketweet_br | 10 | 0.731 | 0.108 | 0.034 | -0.098 |
| BERTimbau congelado | faketweet_br | 20 | 0.863 | 0.016 | 0.008 | -0.107 |
| BERTimbau congelado | faketweet_br | 50 | 0.990 | 0.000 | 0.000 | -0.131 |
| BERTimbau congelado | whavax | 10 | 0.006 | 0.445 | 0.002 | -0.061 |
| BERTimbau congelado | whavax | 20 | 0.026 | 0.283 | 0.000 | -0.040 |
| BERTimbau congelado | whavax | 50 | 0.142 | 0.062 | 0.002 | -0.014 |


## R8 — contrastes de apoio

| grupo | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|
| média | soma(PoE) − soma(ERM) (macro-F1) | 0.014 | 0.010 | 0.018 | 0.000 | positivo |
| média | soma(PoE) − só os rótulos (AUROC) | -0.018 | -0.042 | 0.021 | 0.000 | compatível com igualdade |
| média | soma(PoE) − detector PoE (AUROC) | 0.138 | 0.106 | 0.162 | 0.000 | positivo |
| mesma origem para os dois rótulos | soma(PoE) − soma(ERM) (macro-F1) | 0.011 | 0.003 | 0.019 | 0.000 | positivo |
| mesma origem para os dois rótulos | soma(PoE) − só os rótulos (AUROC) | 0.008 | -0.037 | 0.087 | 0.000 | compatível com igualdade |
| mesma origem para os dois rótulos | soma(PoE) − detector PoE (AUROC) | 0.064 | -0.000 | 0.110 | 0.000 | compatível com igualdade |
| origem diferente por rótulo | soma(PoE) − soma(ERM) (macro-F1) | 0.017 | 0.014 | 0.021 | 0.000 | positivo |
| origem diferente por rótulo | soma(PoE) − só os rótulos (AUROC) | -0.045 | -0.056 | -0.031 | 0.000 | negativo |
| origem diferente por rótulo | soma(PoE) − detector PoE (AUROC) | 0.212 | 0.193 | 0.225 | 0.000 | positivo |


## R7 — detectores nas fontes novas, sem nenhum rótulo

| modelo | metodo | semente | fonte | auroc | macro_f1_limiar_05 |
|---|---|---|---|---|---|
| BERTimbau congelado | erm | 0 | média | 0.590 | 0.550 |
| BERTimbau congelado | poe | 0 | média | 0.641 | 0.588 |
| TF-IDF | erm | 0 | média | 0.695 | 0.607 |
| TF-IDF | poe | 0 | média | 0.727 | 0.637 |
| TF-IDF | poe | 0 | whavax | 0.691 | 0.535 |
| TF-IDF | erm | 0 | whavax | 0.662 | 0.501 |
| BERTimbau congelado | poe | 0 | whavax | 0.720 | 0.629 |
| BERTimbau congelado | erm | 0 | whavax | 0.694 | 0.606 |
| TF-IDF | poe | 0 | faketweet_br | 0.656 | 0.609 |
| TF-IDF | erm | 0 | faketweet_br | 0.641 | 0.592 |
| BERTimbau congelado | poe | 0 | faketweet_br | 0.552 | 0.540 |
| BERTimbau congelado | erm | 0 | faketweet_br | 0.552 | 0.524 |
| TF-IDF | poe | 0 | faketrue_br | 0.747 | 0.665 |
| TF-IDF | erm | 0 | faketrue_br | 0.797 | 0.727 |
| BERTimbau congelado | poe | 0 | faketrue_br | 0.519 | 0.482 |
| BERTimbau congelado | erm | 0 | faketrue_br | 0.485 | 0.488 |
| TF-IDF | poe | 0 | brace_br | 0.814 | 0.738 |
| TF-IDF | erm | 0 | brace_br | 0.681 | 0.609 |
| BERTimbau congelado | poe | 0 | brace_br | 0.775 | 0.700 |
| BERTimbau congelado | erm | 0 | brace_br | 0.628 | 0.580 |


## Ajustes lineares

| representacao | metodo | C | val_macro_f1 |
|---|---|---|---|
| tfidf | erm | 4.000 | 0.779 |
| tfidf | poe | 4.000 | 0.727 |
| bert | erm | 1.000 | 0.760 |
| bert | poe | 0.100 | 0.726 |


## Verificações

- V2_ajuste_linear: {'ok': True, 'max_abs_diff': 0.0, 'n': 294}
- N1_placebo_ok: True
