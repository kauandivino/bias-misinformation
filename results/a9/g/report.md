# A9, parte G — detectores ajustados (GPU)

Média de 4 fontes que nunca entraram no projeto antes e de 3 modelos. Decisões com IC de 98.75% em k = 20; leituras com IC de 95%.


## Conclusões

- soma: **refutada**
- mitigacao: **inconclusiva**
- depende: **{'H12a·G': ['S1: sem FakeTrue.Br'], 'H12c·G': ['S1: sem FakeTweet.Br', 'S2: sem RoBERTaCrawlPT']}**

## Decisões

| hipotese | estatistica | estimativa | ic_low | ic_high | dp_semente | nivel | sesoi | decisao | direcao |
|---|---|---|---|---|---|---|---|---|---|
| H12a·G | soma(PoE) − só os rótulos (macro-F1) | -0.021 | -0.038 | -0.004 | 0.003 | 0.988 | 0.020 | refutada | negativo |
| H12b·G | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.104 | 0.087 | 0.122 | 0.004 | 0.988 | 0.020 | suportada | positivo |
| H12c·G | detector PoE − detector ERM, sem rótulos (AUROC) | 0.019 | -0.002 | 0.039 | 0.007 | 0.988 | 0.020 | inconclusiva | compatível com igualdade |


## N1 — controle negativo: soma com o escore embaralhado − só os rótulos

| medida | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|
| macro-F1 | -0.098 | -0.111 | -0.086 | 0.002 | negativo |
| AUROC | -0.103 | -0.117 | -0.082 | 0.002 | negativo |


## Sensibilidades (S1–S6)

| sensibilidade | hipotese | estimativa | ic_low | ic_high | decisao | direcao |
|---|---|---|---|---|---|---|
| S1: sem WhaVax | H12a·G | -0.048 | -0.070 | -0.027 | refutada | negativo |
| S1: sem WhaVax | H12b·G | 0.138 | 0.118 | 0.159 | suportada | positivo |
| S1: sem WhaVax | H12c·G | 0.019 | -0.009 | 0.047 | inconclusiva | compatível com igualdade |
| S1: sem FakeTweet.Br | H12a·G | -0.027 | -0.045 | -0.009 | refutada | negativo |
| S1: sem FakeTweet.Br | H12b·G | 0.119 | 0.100 | 0.139 | suportada | positivo |
| S1: sem FakeTweet.Br | H12c·G | 0.025 | 0.004 | 0.046 | suportada | positivo |
| S1: sem FakeTrue.Br | H12a·G | 0.011 | -0.006 | 0.031 | inconclusiva | compatível com igualdade |
| S1: sem FakeTrue.Br | H12b·G | 0.059 | 0.044 | 0.076 | suportada | positivo |
| S1: sem FakeTrue.Br | H12c·G | 0.017 | 0.002 | 0.033 | inconclusiva | positivo |
| S1: sem BRACE.br | H12a·G | -0.021 | -0.044 | 0.001 | refutada | compatível com igualdade |
| S1: sem BRACE.br | H12b·G | 0.101 | 0.077 | 0.125 | suportada | positivo |
| S1: sem BRACE.br | H12c·G | 0.016 | -0.008 | 0.042 | inconclusiva | compatível com igualdade |
| S2: sem BERTimbau | H12a·G | -0.025 | -0.044 | -0.007 | refutada | negativo |
| S2: sem BERTimbau | H12b·G | 0.105 | 0.086 | 0.124 | suportada | positivo |
| S2: sem BERTimbau | H12c·G | 0.004 | -0.028 | 0.034 | inconclusiva | compatível com igualdade |
| S2: sem XLM-R | H12a·G | -0.029 | -0.049 | -0.008 | refutada | negativo |
| S2: sem XLM-R | H12b·G | 0.120 | 0.100 | 0.138 | suportada | positivo |
| S2: sem XLM-R | H12c·G | 0.013 | -0.005 | 0.032 | inconclusiva | compatível com igualdade |
| S2: sem RoBERTaCrawlPT | H12a·G | -0.009 | -0.027 | 0.008 | refutada | compatível com igualdade |
| S2: sem RoBERTaCrawlPT | H12b·G | 0.089 | 0.070 | 0.108 | suportada | positivo |
| S2: sem RoBERTaCrawlPT | H12c·G | 0.041 | 0.018 | 0.066 | suportada | positivo |
| S3: um sorteio por réplica | H12a·G | -0.021 | -0.055 | 0.026 | inconclusiva | compatível com igualdade |
| S3: um sorteio por réplica | H12b·G | 0.104 | 0.059 | 0.139 | suportada | positivo |
| S4: sem quase-duplicatas dos rotulados | H12a·G | -0.021 | -0.038 | -0.003 | refutada | negativo |
| S4: sem quase-duplicatas dos rotulados | H12b·G | 0.104 | 0.089 | 0.122 | suportada | positivo |
| S5: tamanho de interesse 0,03 | H12a·G | -0.021 | -0.038 | -0.004 | refutada | negativo |
| S5: tamanho de interesse 0,03 | H12b·G | 0.104 | 0.087 | 0.122 | suportada | positivo |
| S5: tamanho de interesse 0,03 | H12c·G | 0.019 | -0.002 | 0.039 | inconclusiva | compatível com igualdade |
| S6: WhaVax sem os empates dos anotadores | H12a·G | -0.020 | -0.037 | -0.002 | refutada | negativo |
| S6: WhaVax sem os empates dos anotadores | H12b·G | 0.105 | 0.088 | 0.121 | suportada | positivo |
| S6: WhaVax sem os empates dos anotadores | H12c·G | 0.020 | 0.001 | 0.039 | inconclusiva | positivo |


## R1 — níveis de macro-F1 por k

| grupo | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| média | 10 | só os rótulos | 0.711 | 0.689 | 0.735 | 0.000 |
| média | 10 | PoE, limiar ajustado | 0.622 | 0.603 | 0.641 | 0.005 |
| média | 10 | soma com PoE | 0.708 | 0.688 | 0.727 | 0.003 |
| média | 10 | ERM, limiar ajustado | 0.608 | 0.588 | 0.628 | 0.007 |
| média | 10 | soma com ERM | 0.704 | 0.685 | 0.722 | 0.002 |
| média | 20 | só os rótulos | 0.756 | 0.737 | 0.774 | 0.000 |
| média | 20 | PoE, limiar ajustado | 0.630 | 0.611 | 0.648 | 0.005 |
| média | 20 | soma com PoE | 0.735 | 0.718 | 0.751 | 0.003 |
| média | 20 | ERM, limiar ajustado | 0.616 | 0.596 | 0.636 | 0.007 |
| média | 20 | soma com ERM | 0.730 | 0.714 | 0.747 | 0.002 |
| média | 50 | só os rótulos | 0.806 | 0.790 | 0.820 | 0.000 |
| média | 50 | PoE, limiar ajustado | 0.636 | 0.617 | 0.654 | 0.006 |
| média | 50 | soma com PoE | 0.764 | 0.748 | 0.779 | 0.003 |
| média | 50 | ERM, limiar ajustado | 0.621 | 0.600 | 0.641 | 0.007 |
| média | 50 | soma com ERM | 0.759 | 0.743 | 0.774 | 0.002 |


## R1 — contrastes por k

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| média | 10 | soma(PoE) − só os rótulos (macro-F1) | -0.003 | -0.019 | 0.011 | 0.003 | compatível com igualdade |
| média | 10 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.086 | 0.072 | 0.101 | 0.003 | positivo |
| média | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.021 | -0.034 | -0.007 | 0.003 | negativo |
| média | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.104 | 0.092 | 0.119 | 0.004 | positivo |
| média | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.019 | 0.003 | 0.035 | 0.007 | positivo |
| média | 50 | soma(PoE) − só os rótulos (macro-F1) | -0.042 | -0.055 | -0.029 | 0.003 | negativo |
| média | 50 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.128 | 0.115 | 0.141 | 0.004 | positivo |


## R2 — por modelo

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


## R3 — por fonte

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| WhaVax | 20 | soma(PoE) − só os rótulos (macro-F1) | 0.059 | 0.038 | 0.084 | 0.002 | positivo |
| WhaVax | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.004 | -0.016 | 0.023 | 0.002 | compatível com igualdade |
| WhaVax | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.020 | 0.006 | 0.034 | 0.004 | positivo |
| FakeTweet.Br | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.005 | -0.039 | 0.033 | 0.003 | compatível com igualdade |
| FakeTweet.Br | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.060 | 0.033 | 0.089 | 0.004 | positivo |
| FakeTweet.Br | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.004 | -0.022 | 0.029 | 0.007 | compatível com igualdade |
| FakeTrue.Br | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.118 | -0.149 | -0.087 | 0.011 | negativo |
| FakeTrue.Br | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.239 | 0.200 | 0.276 | 0.012 | positivo |
| FakeTrue.Br | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.026 | -0.024 | 0.078 | 0.026 | compatível com igualdade |
| BRACE.br | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.021 | -0.033 | -0.009 | 0.003 | negativo |
| BRACE.br | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.115 | 0.101 | 0.129 | 0.003 | positivo |
| BRACE.br | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.028 | 0.009 | 0.046 | 0.009 | positivo |


## R3 — níveis por fonte e k

| grupo | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| WhaVax | 10 | só os rótulos | 0.559 | 0.518 | 0.602 | 0.000 |
| WhaVax | 10 | PoE, limiar ajustado | 0.646 | 0.620 | 0.674 | 0.002 |
| WhaVax | 10 | soma com PoE | 0.635 | 0.605 | 0.668 | 0.002 |
| WhaVax | 10 | ERM, limiar ajustado | 0.629 | 0.603 | 0.658 | 0.002 |
| WhaVax | 10 | soma com ERM | 0.624 | 0.594 | 0.658 | 0.001 |
| WhaVax | 20 | só os rótulos | 0.599 | 0.562 | 0.634 | 0.000 |
| WhaVax | 20 | PoE, limiar ajustado | 0.654 | 0.627 | 0.681 | 0.003 |
| WhaVax | 20 | soma com PoE | 0.658 | 0.627 | 0.686 | 0.002 |
| WhaVax | 20 | ERM, limiar ajustado | 0.636 | 0.610 | 0.663 | 0.002 |
| WhaVax | 20 | soma com ERM | 0.646 | 0.615 | 0.675 | 0.001 |
| WhaVax | 50 | só os rótulos | 0.648 | 0.617 | 0.678 | 0.000 |
| WhaVax | 50 | PoE, limiar ajustado | 0.659 | 0.632 | 0.685 | 0.003 |
| WhaVax | 50 | soma com PoE | 0.685 | 0.657 | 0.712 | 0.002 |
| WhaVax | 50 | ERM, limiar ajustado | 0.639 | 0.614 | 0.667 | 0.002 |
| WhaVax | 50 | soma com ERM | 0.673 | 0.644 | 0.703 | 0.001 |
| FakeTweet.Br | 10 | só os rótulos | 0.617 | 0.563 | 0.671 | 0.000 |
| FakeTweet.Br | 10 | PoE, limiar ajustado | 0.597 | 0.547 | 0.644 | 0.005 |
| FakeTweet.Br | 10 | soma com PoE | 0.635 | 0.589 | 0.679 | 0.004 |
| FakeTweet.Br | 10 | ERM, limiar ajustado | 0.598 | 0.546 | 0.647 | 0.003 |
| FakeTweet.Br | 10 | soma com ERM | 0.633 | 0.584 | 0.678 | 0.002 |
| FakeTweet.Br | 20 | só os rótulos | 0.670 | 0.618 | 0.715 | 0.000 |
| FakeTweet.Br | 20 | PoE, limiar ajustado | 0.605 | 0.556 | 0.654 | 0.006 |
| FakeTweet.Br | 20 | soma com PoE | 0.665 | 0.619 | 0.708 | 0.003 |
| FakeTweet.Br | 20 | ERM, limiar ajustado | 0.605 | 0.555 | 0.653 | 0.003 |
| FakeTweet.Br | 20 | soma com ERM | 0.663 | 0.615 | 0.707 | 0.001 |
| FakeTweet.Br | 50 | só os rótulos | 0.744 | 0.699 | 0.784 | 0.000 |
| FakeTweet.Br | 50 | PoE, limiar ajustado | 0.609 | 0.558 | 0.657 | 0.006 |
| FakeTweet.Br | 50 | soma com PoE | 0.707 | 0.662 | 0.750 | 0.003 |
| FakeTweet.Br | 50 | ERM, limiar ajustado | 0.611 | 0.556 | 0.660 | 0.004 |
| FakeTweet.Br | 50 | soma com ERM | 0.702 | 0.656 | 0.746 | 0.002 |
| FakeTrue.Br | 10 | só os rótulos | 0.849 | 0.798 | 0.891 | 0.000 |
| FakeTrue.Br | 10 | PoE, limiar ajustado | 0.522 | 0.485 | 0.561 | 0.016 |
| FakeTrue.Br | 10 | soma com PoE | 0.742 | 0.703 | 0.779 | 0.011 |
| FakeTrue.Br | 10 | ERM, limiar ajustado | 0.511 | 0.458 | 0.562 | 0.024 |
| FakeTrue.Br | 10 | soma com ERM | 0.755 | 0.715 | 0.792 | 0.009 |
| FakeTrue.Br | 20 | só os rótulos | 0.886 | 0.849 | 0.917 | 0.000 |
| FakeTrue.Br | 20 | PoE, limiar ajustado | 0.528 | 0.490 | 0.567 | 0.017 |
| FakeTrue.Br | 20 | soma com PoE | 0.768 | 0.737 | 0.796 | 0.011 |
| FakeTrue.Br | 20 | ERM, limiar ajustado | 0.518 | 0.466 | 0.569 | 0.025 |
| FakeTrue.Br | 20 | soma com ERM | 0.781 | 0.752 | 0.810 | 0.008 |
| FakeTrue.Br | 50 | só os rótulos | 0.922 | 0.899 | 0.940 | 0.000 |
| FakeTrue.Br | 50 | PoE, limiar ajustado | 0.535 | 0.496 | 0.573 | 0.017 |
| FakeTrue.Br | 50 | soma com PoE | 0.790 | 0.763 | 0.817 | 0.011 |
| FakeTrue.Br | 50 | ERM, limiar ajustado | 0.523 | 0.470 | 0.578 | 0.026 |
| FakeTrue.Br | 50 | soma com ERM | 0.804 | 0.781 | 0.827 | 0.009 |
| BRACE.br | 10 | só os rótulos | 0.820 | 0.773 | 0.859 | 0.000 |
| BRACE.br | 10 | PoE, limiar ajustado | 0.722 | 0.688 | 0.748 | 0.006 |
| BRACE.br | 10 | soma com PoE | 0.819 | 0.779 | 0.850 | 0.003 |
| BRACE.br | 10 | ERM, limiar ajustado | 0.696 | 0.665 | 0.719 | 0.005 |
| BRACE.br | 10 | soma com ERM | 0.803 | 0.765 | 0.834 | 0.003 |
| BRACE.br | 20 | só os rótulos | 0.868 | 0.838 | 0.896 | 0.000 |
| BRACE.br | 20 | PoE, limiar ajustado | 0.732 | 0.709 | 0.754 | 0.006 |
| BRACE.br | 20 | soma com PoE | 0.847 | 0.822 | 0.870 | 0.003 |
| BRACE.br | 20 | ERM, limiar ajustado | 0.705 | 0.683 | 0.723 | 0.005 |
| BRACE.br | 20 | soma com ERM | 0.832 | 0.807 | 0.854 | 0.003 |
| BRACE.br | 50 | só os rótulos | 0.911 | 0.889 | 0.927 | 0.000 |
| BRACE.br | 50 | PoE, limiar ajustado | 0.742 | 0.722 | 0.760 | 0.006 |
| BRACE.br | 50 | soma com PoE | 0.873 | 0.856 | 0.887 | 0.003 |
| BRACE.br | 50 | ERM, limiar ajustado | 0.713 | 0.695 | 0.728 | 0.005 |
| BRACE.br | 50 | soma com ERM | 0.857 | 0.839 | 0.873 | 0.003 |


## R4 — por tipo de fonte

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| mesma origem para os dois rótulos | 20 | soma(PoE) − só os rótulos (macro-F1) | 0.027 | 0.008 | 0.049 | 0.001 | positivo |
| mesma origem para os dois rótulos | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.032 | 0.015 | 0.049 | 0.003 | positivo |
| mesma origem para os dois rótulos | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.012 | -0.001 | 0.026 | 0.003 | compatível com igualdade |
| origem diferente por rótulo | 20 | soma(PoE) − só os rótulos (macro-F1) | -0.069 | -0.087 | -0.052 | 0.006 | negativo |
| origem diferente por rótulo | 20 | soma(PoE) − detector PoE com o limiar ajustado (macro-F1) | 0.177 | 0.157 | 0.198 | 0.007 | positivo |
| origem diferente por rótulo | 20 | detector PoE − detector ERM, sem rótulos (AUROC) | 0.027 | -0.002 | 0.055 | 0.014 | compatível com igualdade |


## R4 — níveis por tipo de fonte

| grupo | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| mesma origem para os dois rótulos | 20 | só os rótulos | 0.635 | 0.601 | 0.663 | 0.000 |
| mesma origem para os dois rótulos | 20 | PoE, limiar ajustado | 0.630 | 0.602 | 0.657 | 0.003 |
| mesma origem para os dois rótulos | 20 | soma com PoE | 0.662 | 0.634 | 0.687 | 0.001 |
| mesma origem para os dois rótulos | 20 | ERM, limiar ajustado | 0.621 | 0.592 | 0.647 | 0.001 |
| mesma origem para os dois rótulos | 20 | soma com ERM | 0.654 | 0.625 | 0.681 | 0.001 |
| origem diferente por rótulo | 20 | só os rótulos | 0.877 | 0.855 | 0.900 | 0.000 |
| origem diferente por rótulo | 20 | PoE, limiar ajustado | 0.630 | 0.606 | 0.655 | 0.010 |
| origem diferente por rótulo | 20 | soma com PoE | 0.807 | 0.788 | 0.827 | 0.006 |
| origem diferente por rótulo | 20 | ERM, limiar ajustado | 0.611 | 0.582 | 0.641 | 0.013 |
| origem diferente por rótulo | 20 | soma com ERM | 0.807 | 0.788 | 0.826 | 0.005 |


## R5 — ranqueamento (AUROC) por fonte

| grupo | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| WhaVax | 20 | só os rótulos | 0.672 | 0.487 | 0.759 | 0.000 |
| WhaVax | 20 | PoE, limiar ajustado | 0.749 | 0.718 | 0.781 | 0.002 |
| WhaVax | 20 | soma com PoE | 0.754 | 0.680 | 0.806 | 0.001 |
| WhaVax | 20 | ERM, limiar ajustado | 0.729 | 0.698 | 0.761 | 0.002 |
| WhaVax | 20 | soma com ERM | 0.742 | 0.667 | 0.796 | 0.001 |
| FakeTweet.Br | 20 | só os rótulos | 0.749 | 0.564 | 0.843 | 0.000 |
| FakeTweet.Br | 20 | PoE, limiar ajustado | 0.641 | 0.571 | 0.711 | 0.010 |
| FakeTweet.Br | 20 | soma com PoE | 0.742 | 0.645 | 0.822 | 0.005 |
| FakeTweet.Br | 20 | ERM, limiar ajustado | 0.637 | 0.568 | 0.707 | 0.006 |
| FakeTweet.Br | 20 | soma com ERM | 0.736 | 0.639 | 0.816 | 0.003 |
| FakeTrue.Br | 20 | só os rótulos | 0.977 | 0.958 | 0.988 | 0.000 |
| FakeTrue.Br | 20 | PoE, limiar ajustado | 0.540 | 0.494 | 0.584 | 0.022 |
| FakeTrue.Br | 20 | soma com PoE | 0.864 | 0.831 | 0.893 | 0.011 |
| FakeTrue.Br | 20 | ERM, limiar ajustado | 0.514 | 0.454 | 0.581 | 0.031 |
| FakeTrue.Br | 20 | soma com ERM | 0.880 | 0.847 | 0.907 | 0.009 |
| BRACE.br | 20 | só os rótulos | 0.962 | 0.928 | 0.981 | 0.000 |
| BRACE.br | 20 | PoE, limiar ajustado | 0.810 | 0.792 | 0.828 | 0.008 |
| BRACE.br | 20 | soma com PoE | 0.949 | 0.929 | 0.963 | 0.002 |
| BRACE.br | 20 | ERM, limiar ajustado | 0.782 | 0.764 | 0.798 | 0.007 |
| BRACE.br | 20 | soma com ERM | 0.934 | 0.913 | 0.949 | 0.003 |


## R6 — risco de um único sorteio

| membro | fonte | k | frac_abaixo_so_rotulos | frac_abaixo_detector | frac_abaixo_dos_dois | p05_vs_melhor |
|---|---|---|---|---|---|---|
| BERTimbau | brace_br | 10 | 0.662 | 0.003 | 0.000 | -0.052 |
| BERTimbau | brace_br | 20 | 0.916 | 0.000 | 0.000 | -0.066 |
| BERTimbau | brace_br | 50 | 0.997 | 0.000 | 0.000 | -0.075 |
| BERTimbau | faketrue_br | 10 | 0.964 | 0.000 | 0.000 | -0.139 |
| BERTimbau | faketrue_br | 20 | 0.998 | 0.000 | 0.000 | -0.146 |
| BERTimbau | faketrue_br | 50 | 1.000 | 0.000 | 0.000 | -0.151 |
| BERTimbau | faketweet_br | 10 | 0.357 | 0.123 | 0.005 | -0.055 |
| BERTimbau | faketweet_br | 20 | 0.533 | 0.021 | 0.001 | -0.062 |
| BERTimbau | faketweet_br | 50 | 0.836 | 0.000 | 0.000 | -0.087 |
| BERTimbau | whavax | 10 | 0.001 | 0.542 | 0.000 | -0.081 |
| BERTimbau | whavax | 20 | 0.010 | 0.388 | 0.002 | -0.062 |
| BERTimbau | whavax | 50 | 0.029 | 0.116 | 0.002 | -0.016 |
| XLM-R | brace_br | 10 | 0.587 | 0.005 | 0.000 | -0.035 |
| XLM-R | brace_br | 20 | 0.878 | 0.000 | 0.000 | -0.044 |
| XLM-R | brace_br | 50 | 0.998 | 0.000 | 0.000 | -0.056 |
| XLM-R | faketrue_br | 10 | 0.765 | 0.002 | 0.000 | -0.079 |
| XLM-R | faketrue_br | 20 | 0.939 | 0.000 | 0.000 | -0.089 |
| XLM-R | faketrue_br | 50 | 0.992 | 0.000 | 0.000 | -0.100 |
| XLM-R | faketweet_br | 10 | 0.509 | 0.114 | 0.009 | -0.060 |
| XLM-R | faketweet_br | 20 | 0.677 | 0.025 | 0.005 | -0.065 |
| XLM-R | faketweet_br | 50 | 0.907 | 0.000 | 0.000 | -0.084 |
| XLM-R | whavax | 10 | 0.006 | 0.444 | 0.000 | -0.067 |
| XLM-R | whavax | 20 | 0.013 | 0.279 | 0.000 | -0.040 |
| XLM-R | whavax | 50 | 0.085 | 0.067 | 0.002 | -0.012 |
| RoBERTaCrawlPT | brace_br | 10 | 0.428 | 0.004 | 0.000 | -0.029 |
| RoBERTaCrawlPT | brace_br | 20 | 0.828 | 0.000 | 0.000 | -0.041 |
| RoBERTaCrawlPT | brace_br | 50 | 0.995 | 0.000 | 0.000 | -0.055 |
| RoBERTaCrawlPT | faketrue_br | 10 | 0.998 | 0.000 | 0.000 | -0.343 |
| RoBERTaCrawlPT | faketrue_br | 20 | 1.000 | 0.000 | 0.000 | -0.338 |
| RoBERTaCrawlPT | faketrue_br | 50 | 1.000 | 0.000 | 0.000 | -0.337 |
| RoBERTaCrawlPT | faketweet_br | 10 | 0.359 | 0.163 | 0.007 | -0.064 |
| RoBERTaCrawlPT | faketweet_br | 20 | 0.533 | 0.055 | 0.008 | -0.067 |
| RoBERTaCrawlPT | faketweet_br | 50 | 0.831 | 0.002 | 0.001 | -0.094 |
| RoBERTaCrawlPT | whavax | 10 | 0.000 | 0.780 | 0.000 | -0.068 |
| RoBERTaCrawlPT | whavax | 20 | 0.000 | 0.581 | 0.000 | -0.045 |
| RoBERTaCrawlPT | whavax | 50 | 0.001 | 0.228 | 0.000 | -0.018 |


## R8 — contrastes de apoio

| grupo | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|
| média | soma(PoE) − soma(ERM) (macro-F1) | 0.004 | -0.004 | 0.013 | 0.004 | compatível com igualdade |
| média | soma(PoE) − só os rótulos (AUROC) | -0.013 | -0.037 | 0.028 | 0.004 | compatível com igualdade |
| média | soma(PoE) − detector PoE (AUROC) | 0.142 | 0.113 | 0.166 | 0.005 | positivo |
| mesma origem para os dois rótulos | soma(PoE) − soma(ERM) (macro-F1) | 0.007 | 0.001 | 0.014 | 0.001 | positivo |
| mesma origem para os dois rótulos | soma(PoE) − só os rótulos (AUROC) | 0.037 | -0.004 | 0.116 | 0.002 | compatível com igualdade |
| mesma origem para os dois rótulos | soma(PoE) − detector PoE (AUROC) | 0.053 | 0.000 | 0.095 | 0.003 | positivo |
| origem diferente por rótulo | soma(PoE) − soma(ERM) (macro-F1) | 0.001 | -0.014 | 0.016 | 0.007 | compatível com igualdade |
| origem diferente por rótulo | soma(PoE) − só os rótulos (AUROC) | -0.063 | -0.082 | -0.044 | 0.006 | negativo |
| origem diferente por rótulo | soma(PoE) − detector PoE (AUROC) | 0.232 | 0.208 | 0.254 | 0.009 | positivo |


## R7 — detectores nas fontes novas, sem nenhum rótulo

| modelo | metodo | semente | fonte | auroc | macro_f1_limiar_05 |
|---|---|---|---|---|---|
| BERTimbau | erm | 1 | média | 0.673 | 0.597 |
| BERTimbau | erm | 2 | média | 0.625 | 0.560 |
| BERTimbau | erm | 3 | média | 0.676 | 0.590 |
| BERTimbau | poe | 1 | média | 0.724 | 0.641 |
| BERTimbau | poe | 2 | média | 0.676 | 0.600 |
| BERTimbau | poe | 3 | média | 0.726 | 0.630 |
| RoBERTaCrawlPT | erm | 1 | média | 0.629 | 0.575 |
| RoBERTaCrawlPT | erm | 2 | média | 0.607 | 0.557 |
| RoBERTaCrawlPT | erm | 3 | média | 0.643 | 0.612 |
| RoBERTaCrawlPT | poe | 1 | média | 0.610 | 0.607 |
| RoBERTaCrawlPT | poe | 2 | média | 0.602 | 0.613 |
| RoBERTaCrawlPT | poe | 3 | média | 0.592 | 0.603 |
| XLM-R | erm | 1 | média | 0.708 | 0.657 |
| XLM-R | erm | 2 | média | 0.740 | 0.679 |
| XLM-R | erm | 3 | média | 0.689 | 0.630 |
| XLM-R | poe | 1 | média | 0.717 | 0.657 |
| XLM-R | poe | 2 | média | 0.760 | 0.696 |
| XLM-R | poe | 3 | média | 0.757 | 0.687 |
| BERTimbau | poe | 1 | whavax | 0.744 | 0.598 |
| XLM-R | poe | 1 | whavax | 0.732 | 0.586 |
| RoBERTaCrawlPT | poe | 1 | whavax | 0.772 | 0.618 |
| BERTimbau | erm | 1 | whavax | 0.724 | 0.600 |
| XLM-R | erm | 1 | whavax | 0.713 | 0.599 |
| RoBERTaCrawlPT | erm | 1 | whavax | 0.759 | 0.630 |
| BERTimbau | poe | 2 | whavax | 0.751 | 0.602 |
| XLM-R | poe | 2 | whavax | 0.739 | 0.602 |
| RoBERTaCrawlPT | poe | 2 | whavax | 0.772 | 0.647 |
| BERTimbau | erm | 2 | whavax | 0.722 | 0.610 |
| XLM-R | erm | 2 | whavax | 0.698 | 0.612 |
| RoBERTaCrawlPT | erm | 2 | whavax | 0.754 | 0.618 |
| BERTimbau | poe | 3 | whavax | 0.741 | 0.601 |
| XLM-R | poe | 3 | whavax | 0.717 | 0.590 |
| RoBERTaCrawlPT | poe | 3 | whavax | 0.777 | 0.639 |
| BERTimbau | erm | 3 | whavax | 0.722 | 0.591 |
| XLM-R | erm | 3 | whavax | 0.715 | 0.619 |
| RoBERTaCrawlPT | erm | 3 | whavax | 0.755 | 0.643 |
| BERTimbau | poe | 1 | faketweet_br | 0.612 | 0.590 |
| XLM-R | poe | 1 | faketweet_br | 0.601 | 0.591 |
| RoBERTaCrawlPT | poe | 1 | faketweet_br | 0.650 | 0.645 |
| BERTimbau | erm | 1 | faketweet_br | 0.604 | 0.579 |
| XLM-R | erm | 1 | faketweet_br | 0.605 | 0.629 |
| RoBERTaCrawlPT | erm | 1 | faketweet_br | 0.653 | 0.641 |
| BERTimbau | poe | 2 | faketweet_br | 0.629 | 0.637 |
| XLM-R | poe | 2 | faketweet_br | 0.642 | 0.629 |
| RoBERTaCrawlPT | poe | 2 | faketweet_br | 0.672 | 0.657 |
| BERTimbau | erm | 2 | faketweet_br | 0.624 | 0.582 |
| XLM-R | erm | 2 | faketweet_br | 0.648 | 0.632 |
| RoBERTaCrawlPT | erm | 2 | faketweet_br | 0.655 | 0.648 |
| BERTimbau | poe | 3 | faketweet_br | 0.676 | 0.604 |
| XLM-R | poe | 3 | faketweet_br | 0.661 | 0.629 |
| RoBERTaCrawlPT | poe | 3 | faketweet_br | 0.623 | 0.612 |
| BERTimbau | erm | 3 | faketweet_br | 0.640 | 0.609 |
| XLM-R | erm | 3 | faketweet_br | 0.644 | 0.632 |
| RoBERTaCrawlPT | erm | 3 | faketweet_br | 0.661 | 0.647 |
| BERTimbau | poe | 1 | faketrue_br | 0.699 | 0.633 |
| XLM-R | poe | 1 | faketrue_br | 0.730 | 0.707 |
| RoBERTaCrawlPT | poe | 1 | faketrue_br | 0.166 | 0.403 |
| BERTimbau | erm | 1 | faketrue_br | 0.567 | 0.530 |
| XLM-R | erm | 1 | faketrue_br | 0.749 | 0.717 |
| RoBERTaCrawlPT | erm | 1 | faketrue_br | 0.292 | 0.423 |
| BERTimbau | poe | 2 | faketrue_br | 0.550 | 0.503 |
| XLM-R | poe | 2 | faketrue_br | 0.856 | 0.800 |
| RoBERTaCrawlPT | poe | 2 | faketrue_br | 0.143 | 0.386 |
| BERTimbau | erm | 2 | faketrue_br | 0.362 | 0.414 |
| XLM-R | erm | 2 | faketrue_br | 0.879 | 0.822 |
| RoBERTaCrawlPT | erm | 2 | faketrue_br | 0.244 | 0.420 |
| BERTimbau | poe | 3 | faketrue_br | 0.704 | 0.632 |
| XLM-R | poe | 3 | faketrue_br | 0.858 | 0.773 |
| RoBERTaCrawlPT | poe | 3 | faketrue_br | 0.151 | 0.409 |
| BERTimbau | erm | 3 | faketrue_br | 0.555 | 0.514 |
| XLM-R | erm | 3 | faketrue_br | 0.661 | 0.620 |
| RoBERTaCrawlPT | erm | 3 | faketrue_br | 0.318 | 0.449 |
| BERTimbau | poe | 1 | brace_br | 0.842 | 0.744 |
| XLM-R | poe | 1 | brace_br | 0.807 | 0.744 |
| RoBERTaCrawlPT | poe | 1 | brace_br | 0.849 | 0.761 |
| BERTimbau | erm | 1 | brace_br | 0.798 | 0.680 |
| XLM-R | erm | 1 | brace_br | 0.765 | 0.681 |
| RoBERTaCrawlPT | erm | 1 | brace_br | 0.812 | 0.605 |
| BERTimbau | poe | 2 | brace_br | 0.774 | 0.658 |
| XLM-R | poe | 2 | brace_br | 0.803 | 0.755 |
| RoBERTaCrawlPT | poe | 2 | brace_br | 0.820 | 0.763 |
| BERTimbau | erm | 2 | brace_br | 0.790 | 0.636 |
| XLM-R | erm | 2 | brace_br | 0.737 | 0.652 |
| RoBERTaCrawlPT | erm | 2 | brace_br | 0.774 | 0.541 |
| BERTimbau | poe | 3 | brace_br | 0.782 | 0.684 |
| XLM-R | poe | 3 | brace_br | 0.791 | 0.754 |
| RoBERTaCrawlPT | poe | 3 | brace_br | 0.819 | 0.752 |
| BERTimbau | erm | 3 | brace_br | 0.786 | 0.648 |
| XLM-R | erm | 3 | brace_br | 0.737 | 0.649 |
| RoBERTaCrawlPT | erm | 3 | brace_br | 0.837 | 0.708 |


## Verificações

- V3_embedding_max_abs_diff: 2.682209014892578e-06
- V4_degenerados: []
- horas_gpu: 4.98
- N1_placebo_ok: True
