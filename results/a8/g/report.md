# A8, parte G — sementes novas e outros modelos pré-treinados (GPU)

Média de 5 fontes nunca vistas no treino do detector e de 3 modelos. Decisões com IC de 99% em k = 20; leituras com IC de 95%.


## Conclusões

- soma: **confirmada**
- mitigacao: **refutada**
- representacao: **refutada**

## Decisões

| hipotese | estatistica | estimativa | ic_low | ic_high | dp_semente | nivel | sesoi | decisao | direcao |
|---|---|---|---|---|---|---|---|---|---|
| H10a·G | soma(PoE) − só os rótulos | 0.025 | 0.019 | 0.032 | 0.000 | 0.990 | 0.020 | suportada | positivo |
| H10b·G | soma(PoE) − detector PoE com o limiar ajustado | 0.032 | 0.023 | 0.040 | 0.001 | 0.990 | 0.020 | suportada | positivo |
| H10c·G | soma(PoE) − soma(ERM) | 0.011 | 0.007 | 0.014 | 0.001 | 0.990 | 0.020 | refutada | positivo |
| H11·G | treino sobre a representação do PoE − sobre o encoder congelado | 0.007 | -0.003 | 0.018 | 0.001 | 0.990 | 0.020 | refutada | compatível com igualdade |


## N1 — controle negativo: soma com o escore embaralhado − só os rótulos

| medida | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|
| macro-F1 | -0.071 | -0.080 | -0.059 | 0.001 | negativo |
| AUROC | -0.074 | -0.087 | -0.060 | 0.001 | negativo |


## Sensibilidades (S1–S5)

| sensibilidade | hipotese | estimativa | ic_low | ic_high | decisao | direcao |
|---|---|---|---|---|---|---|
| S1: sem a fonte covid19br | H10a·G | 0.018 | 0.012 | 0.025 | inconclusiva | positivo |
| S1: sem a fonte covid19br | H10b·G | 0.032 | 0.023 | 0.040 | suportada | positivo |
| S1: sem a fonte covid19br | H10c·G | 0.011 | 0.007 | 0.015 | refutada | positivo |
| S1: sem a fonte covid19br | H11·G | -0.001 | -0.010 | 0.011 | refutada | compatível com igualdade |
| S1: sem a fonte fakebr | H10a·G | 0.028 | 0.022 | 0.036 | suportada | positivo |
| S1: sem a fonte fakebr | H10b·G | 0.022 | 0.011 | 0.031 | suportada | positivo |
| S1: sem a fonte fakebr | H10c·G | 0.008 | 0.005 | 0.010 | refutada | positivo |
| S1: sem a fonte fakebr | H11·G | 0.017 | 0.005 | 0.028 | inconclusiva | positivo |
| S1: sem a fonte fakewhatsapp_br | H10a·G | 0.018 | 0.011 | 0.026 | inconclusiva | positivo |
| S1: sem a fonte fakewhatsapp_br | H10b·G | 0.039 | 0.029 | 0.048 | suportada | positivo |
| S1: sem a fonte fakewhatsapp_br | H10c·G | 0.010 | 0.006 | 0.014 | refutada | positivo |
| S1: sem a fonte fakewhatsapp_br | H11·G | -0.001 | -0.013 | 0.010 | refutada | compatível com igualdade |
| S1: sem a fonte llm4br300 | H10a·G | 0.032 | 0.023 | 0.040 | suportada | positivo |
| S1: sem a fonte llm4br300 | H10b·G | 0.035 | 0.026 | 0.045 | suportada | positivo |
| S1: sem a fonte llm4br300 | H10c·G | 0.014 | 0.010 | 0.018 | refutada | positivo |
| S1: sem a fonte llm4br300 | H11·G | 0.010 | -0.003 | 0.023 | inconclusiva | compatível com igualdade |
| S1: sem a fonte selau_pfn | H10a·G | 0.031 | 0.023 | 0.040 | suportada | positivo |
| S1: sem a fonte selau_pfn | H10b·G | 0.030 | 0.019 | 0.039 | suportada | positivo |
| S1: sem a fonte selau_pfn | H10c·G | 0.012 | 0.007 | 0.016 | refutada | positivo |
| S1: sem a fonte selau_pfn | H11·G | 0.011 | -0.002 | 0.024 | inconclusiva | compatível com igualdade |
| S2: sem BERTimbau | H10a·G | 0.026 | 0.019 | 0.033 | suportada | positivo |
| S2: sem BERTimbau | H10b·G | 0.031 | 0.022 | 0.039 | suportada | positivo |
| S2: sem BERTimbau | H10c·G | 0.010 | 0.007 | 0.013 | refutada | positivo |
| S2: sem BERTimbau | H11·G | 0.006 | -0.006 | 0.017 | refutada | compatível com igualdade |
| S2: sem XLM-R | H10a·G | 0.024 | 0.018 | 0.031 | suportada | positivo |
| S2: sem XLM-R | H10b·G | 0.034 | 0.025 | 0.043 | suportada | positivo |
| S2: sem XLM-R | H10c·G | 0.011 | 0.007 | 0.016 | refutada | positivo |
| S2: sem XLM-R | H11·G | 0.008 | -0.003 | 0.020 | refutada | compatível com igualdade |
| S2: sem RoBERTaCrawlPT | H10a·G | 0.026 | 0.019 | 0.034 | suportada | positivo |
| S2: sem RoBERTaCrawlPT | H10b·G | 0.030 | 0.020 | 0.039 | suportada | positivo |
| S2: sem RoBERTaCrawlPT | H10c·G | 0.011 | 0.007 | 0.015 | refutada | positivo |
| S2: sem RoBERTaCrawlPT | H11·G | 0.008 | -0.004 | 0.020 | inconclusiva | compatível com igualdade |
| S3: um sorteio por réplica | H10a·G | 0.025 | 0.008 | 0.048 | suportada | positivo |
| S3: um sorteio por réplica | H10b·G | 0.032 | 0.002 | 0.054 | suportada | positivo |
| S3: um sorteio por réplica | H10c·G | 0.011 | 0.005 | 0.018 | refutada | positivo |
| S3: um sorteio por réplica | H11·G | 0.007 | -0.035 | 0.043 | inconclusiva | compatível com igualdade |
| S4: sem quase-duplicatas dos rotulados | H10a·G | 0.026 | 0.019 | 0.032 | suportada | positivo |
| S4: sem quase-duplicatas dos rotulados | H10b·G | 0.031 | 0.022 | 0.039 | suportada | positivo |
| S4: sem quase-duplicatas dos rotulados | H10c·G | 0.011 | 0.007 | 0.014 | refutada | positivo |
| S4: sem quase-duplicatas dos rotulados | H11·G | 0.007 | -0.003 | 0.018 | refutada | compatível com igualdade |
| S5: tamanho de interesse 0,03 (= A6, A7) | H10a·G | 0.025 | 0.019 | 0.032 | inconclusiva | positivo |
| S5: tamanho de interesse 0,03 (= A6, A7) | H10b·G | 0.032 | 0.023 | 0.040 | suportada | positivo |
| S5: tamanho de interesse 0,03 (= A6, A7) | H10c·G | 0.011 | 0.007 | 0.014 | refutada | positivo |
| S5: tamanho de interesse 0,03 (= A6, A7) | H11·G | 0.007 | -0.003 | 0.018 | refutada | compatível com igualdade |


## R1 — níveis de macro-F1 por k

| membro | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| média | 10 | só os rótulos | 0.657 | 0.638 | 0.674 | 0.000 |
| média | 10 | PoE, limiar ajustado | 0.681 | 0.668 | 0.693 | 0.001 |
| média | 10 | soma com PoE | 0.696 | 0.680 | 0.711 | 0.001 |
| média | 10 | ERM, limiar ajustado | 0.661 | 0.648 | 0.673 | 0.002 |
| média | 10 | soma com ERM | 0.685 | 0.668 | 0.699 | 0.001 |
| média | 10 | treino sobre a representação do PoE | 0.673 | 0.653 | 0.690 | 0.001 |
| média | 20 | só os rótulos | 0.697 | 0.683 | 0.709 | 0.000 |
| média | 20 | PoE, limiar ajustado | 0.691 | 0.681 | 0.700 | 0.001 |
| média | 20 | soma com PoE | 0.723 | 0.711 | 0.733 | 0.000 |
| média | 20 | ERM, limiar ajustado | 0.670 | 0.661 | 0.679 | 0.002 |
| média | 20 | soma com ERM | 0.712 | 0.699 | 0.722 | 0.001 |
| média | 20 | treino sobre a representação do PoE | 0.704 | 0.691 | 0.716 | 0.001 |
| média | 50 | só os rótulos | 0.742 | 0.731 | 0.750 | 0.000 |
| média | 50 | PoE, limiar ajustado | 0.700 | 0.693 | 0.707 | 0.001 |
| média | 50 | soma com PoE | 0.751 | 0.743 | 0.758 | 0.000 |
| média | 50 | ERM, limiar ajustado | 0.678 | 0.671 | 0.686 | 0.002 |
| média | 50 | soma com ERM | 0.741 | 0.733 | 0.749 | 0.001 |
| média | 50 | treino sobre a representação do PoE | 0.738 | 0.728 | 0.745 | 0.001 |
| BERTimbau | 10 | só os rótulos | 0.658 | 0.638 | 0.676 | 0.000 |
| BERTimbau | 10 | PoE, limiar ajustado | 0.683 | 0.669 | 0.696 | 0.002 |
| BERTimbau | 10 | soma com PoE | 0.697 | 0.680 | 0.713 | 0.001 |
| BERTimbau | 10 | ERM, limiar ajustado | 0.662 | 0.646 | 0.677 | 0.005 |
| BERTimbau | 10 | soma com ERM | 0.685 | 0.667 | 0.700 | 0.002 |
| BERTimbau | 10 | treino sobre a representação do PoE | 0.678 | 0.657 | 0.698 | 0.002 |
| BERTimbau | 20 | só os rótulos | 0.701 | 0.686 | 0.715 | 0.000 |
| BERTimbau | 20 | PoE, limiar ajustado | 0.693 | 0.683 | 0.703 | 0.002 |
| BERTimbau | 20 | soma com PoE | 0.726 | 0.713 | 0.737 | 0.001 |
| BERTimbau | 20 | ERM, limiar ajustado | 0.672 | 0.659 | 0.685 | 0.005 |
| BERTimbau | 20 | soma com ERM | 0.714 | 0.701 | 0.727 | 0.002 |
| BERTimbau | 20 | treino sobre a representação do PoE | 0.712 | 0.697 | 0.725 | 0.002 |
| BERTimbau | 50 | só os rótulos | 0.749 | 0.738 | 0.758 | 0.000 |
| BERTimbau | 50 | PoE, limiar ajustado | 0.703 | 0.694 | 0.711 | 0.002 |
| BERTimbau | 50 | soma com PoE | 0.758 | 0.749 | 0.766 | 0.001 |
| BERTimbau | 50 | ERM, limiar ajustado | 0.681 | 0.668 | 0.693 | 0.005 |
| BERTimbau | 50 | soma com ERM | 0.747 | 0.736 | 0.756 | 0.002 |
| BERTimbau | 50 | treino sobre a representação do PoE | 0.747 | 0.736 | 0.756 | 0.002 |
| XLM-R | 10 | só os rótulos | 0.645 | 0.626 | 0.662 | 0.000 |
| XLM-R | 10 | PoE, limiar ajustado | 0.674 | 0.661 | 0.687 | 0.002 |
| XLM-R | 10 | soma com PoE | 0.686 | 0.670 | 0.700 | 0.001 |
| XLM-R | 10 | ERM, limiar ajustado | 0.655 | 0.642 | 0.666 | 0.002 |
| XLM-R | 10 | soma com ERM | 0.676 | 0.660 | 0.690 | 0.001 |
| XLM-R | 10 | treino sobre a representação do PoE | 0.661 | 0.639 | 0.679 | 0.002 |
| XLM-R | 20 | só os rótulos | 0.684 | 0.668 | 0.696 | 0.000 |
| XLM-R | 20 | PoE, limiar ajustado | 0.684 | 0.673 | 0.694 | 0.002 |
| XLM-R | 20 | soma com PoE | 0.711 | 0.699 | 0.721 | 0.001 |
| XLM-R | 20 | ERM, limiar ajustado | 0.663 | 0.653 | 0.672 | 0.002 |
| XLM-R | 20 | soma com ERM | 0.701 | 0.689 | 0.711 | 0.001 |
| XLM-R | 20 | treino sobre a representação do PoE | 0.688 | 0.673 | 0.701 | 0.001 |
| XLM-R | 50 | só os rótulos | 0.728 | 0.716 | 0.736 | 0.000 |
| XLM-R | 50 | PoE, limiar ajustado | 0.692 | 0.683 | 0.701 | 0.002 |
| XLM-R | 50 | soma com PoE | 0.738 | 0.730 | 0.746 | 0.001 |
| XLM-R | 50 | ERM, limiar ajustado | 0.670 | 0.662 | 0.678 | 0.002 |
| XLM-R | 50 | soma com ERM | 0.730 | 0.721 | 0.737 | 0.001 |
| XLM-R | 50 | treino sobre a representação do PoE | 0.718 | 0.708 | 0.726 | 0.001 |
| RoBERTaCrawlPT | 10 | só os rótulos | 0.669 | 0.650 | 0.686 | 0.000 |
| RoBERTaCrawlPT | 10 | PoE, limiar ajustado | 0.685 | 0.671 | 0.699 | 0.002 |
| RoBERTaCrawlPT | 10 | soma com PoE | 0.705 | 0.687 | 0.720 | 0.001 |
| RoBERTaCrawlPT | 10 | ERM, limiar ajustado | 0.665 | 0.650 | 0.677 | 0.003 |
| RoBERTaCrawlPT | 10 | soma com ERM | 0.693 | 0.676 | 0.709 | 0.002 |
| RoBERTaCrawlPT | 10 | treino sobre a representação do PoE | 0.681 | 0.659 | 0.701 | 0.002 |
| RoBERTaCrawlPT | 20 | só os rótulos | 0.707 | 0.692 | 0.719 | 0.000 |
| RoBERTaCrawlPT | 20 | PoE, limiar ajustado | 0.696 | 0.684 | 0.706 | 0.003 |
| RoBERTaCrawlPT | 20 | soma com PoE | 0.730 | 0.718 | 0.741 | 0.001 |
| RoBERTaCrawlPT | 20 | ERM, limiar ajustado | 0.675 | 0.663 | 0.685 | 0.003 |
| RoBERTaCrawlPT | 20 | soma com ERM | 0.720 | 0.707 | 0.730 | 0.002 |
| RoBERTaCrawlPT | 20 | treino sobre a representação do PoE | 0.713 | 0.698 | 0.725 | 0.002 |
| RoBERTaCrawlPT | 50 | só os rótulos | 0.748 | 0.737 | 0.756 | 0.000 |
| RoBERTaCrawlPT | 50 | PoE, limiar ajustado | 0.705 | 0.696 | 0.714 | 0.003 |
| RoBERTaCrawlPT | 50 | soma com PoE | 0.758 | 0.749 | 0.765 | 0.001 |
| RoBERTaCrawlPT | 50 | ERM, limiar ajustado | 0.683 | 0.673 | 0.692 | 0.003 |
| RoBERTaCrawlPT | 50 | soma com ERM | 0.748 | 0.738 | 0.757 | 0.002 |
| RoBERTaCrawlPT | 50 | treino sobre a representação do PoE | 0.749 | 0.736 | 0.758 | 0.003 |


## R1 — contrastes por k

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| média | 10 | soma(PoE) − só os rótulos | 0.039 | 0.033 | 0.046 | 0.001 | positivo |
| média | 10 | soma(PoE) − detector PoE com o limiar ajustado | 0.015 | 0.007 | 0.022 | 0.001 | positivo |
| média | 10 | soma(PoE) − soma(ERM) | 0.012 | 0.009 | 0.014 | 0.001 | positivo |
| média | 10 | treino sobre a representação do PoE − sobre o encoder congelado | 0.016 | 0.004 | 0.026 | 0.001 | positivo |
| média | 20 | soma(PoE) − só os rótulos | 0.025 | 0.020 | 0.031 | 0.000 | positivo |
| média | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.032 | 0.025 | 0.038 | 0.001 | positivo |
| média | 20 | soma(PoE) − soma(ERM) | 0.011 | 0.008 | 0.013 | 0.001 | positivo |
| média | 20 | treino sobre a representação do PoE − sobre o encoder congelado | 0.007 | -0.000 | 0.015 | 0.001 | compatível com igualdade |
| média | 50 | soma(PoE) − só os rótulos | 0.010 | 0.006 | 0.014 | 0.000 | positivo |
| média | 50 | soma(PoE) − detector PoE com o limiar ajustado | 0.051 | 0.045 | 0.057 | 0.001 | positivo |
| média | 50 | soma(PoE) − soma(ERM) | 0.010 | 0.007 | 0.012 | 0.001 | positivo |
| média | 50 | treino sobre a representação do PoE − sobre o encoder congelado | -0.004 | -0.009 | 0.002 | 0.001 | compatível com igualdade |


## R2 — por modelo

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| BERTimbau | 10 | soma(PoE) − só os rótulos | 0.039 | 0.033 | 0.046 | 0.001 | positivo |
| BERTimbau | 10 | soma(PoE) − detector PoE com o limiar ajustado | 0.014 | 0.004 | 0.023 | 0.001 | positivo |
| BERTimbau | 10 | soma(PoE) − soma(ERM) | 0.013 | 0.007 | 0.019 | 0.003 | positivo |
| BERTimbau | 10 | treino sobre a representação do PoE − sobre o encoder congelado | 0.020 | 0.006 | 0.034 | 0.002 | positivo |
| BERTimbau | 20 | soma(PoE) − só os rótulos | 0.025 | 0.019 | 0.031 | 0.001 | positivo |
| BERTimbau | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.033 | 0.024 | 0.041 | 0.001 | positivo |
| BERTimbau | 20 | soma(PoE) − soma(ERM) | 0.012 | 0.006 | 0.018 | 0.003 | positivo |
| BERTimbau | 20 | treino sobre a representação do PoE − sobre o encoder congelado | 0.010 | 0.000 | 0.021 | 0.002 | positivo |
| BERTimbau | 50 | soma(PoE) − só os rótulos | 0.009 | 0.005 | 0.014 | 0.001 | positivo |
| BERTimbau | 50 | soma(PoE) − detector PoE com o limiar ajustado | 0.055 | 0.048 | 0.063 | 0.001 | positivo |
| BERTimbau | 50 | soma(PoE) − soma(ERM) | 0.011 | 0.005 | 0.017 | 0.003 | positivo |
| BERTimbau | 50 | treino sobre a representação do PoE − sobre o encoder congelado | -0.002 | -0.010 | 0.006 | 0.002 | compatível com igualdade |
| XLM-R | 10 | soma(PoE) − só os rótulos | 0.041 | 0.033 | 0.050 | 0.001 | positivo |
| XLM-R | 10 | soma(PoE) − detector PoE com o limiar ajustado | 0.012 | 0.004 | 0.020 | 0.001 | positivo |
| XLM-R | 10 | soma(PoE) − soma(ERM) | 0.011 | 0.008 | 0.013 | 0.001 | positivo |
| XLM-R | 10 | treino sobre a representação do PoE − sobre o encoder congelado | 0.015 | -0.001 | 0.029 | 0.002 | compatível com igualdade |
| XLM-R | 20 | soma(PoE) − só os rótulos | 0.028 | 0.021 | 0.035 | 0.001 | positivo |
| XLM-R | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.027 | 0.019 | 0.035 | 0.001 | positivo |
| XLM-R | 20 | soma(PoE) − soma(ERM) | 0.010 | 0.007 | 0.012 | 0.001 | positivo |
| XLM-R | 20 | treino sobre a representação do PoE − sobre o encoder congelado | 0.005 | -0.005 | 0.016 | 0.001 | compatível com igualdade |
| XLM-R | 50 | soma(PoE) − só os rótulos | 0.011 | 0.006 | 0.017 | 0.001 | positivo |
| XLM-R | 50 | soma(PoE) − detector PoE com o limiar ajustado | 0.046 | 0.038 | 0.054 | 0.002 | positivo |
| XLM-R | 50 | soma(PoE) − soma(ERM) | 0.009 | 0.006 | 0.011 | 0.001 | positivo |
| XLM-R | 50 | treino sobre a representação do PoE − sobre o encoder congelado | -0.010 | -0.017 | -0.002 | 0.001 | negativo |
| RoBERTaCrawlPT | 10 | soma(PoE) − só os rótulos | 0.036 | 0.029 | 0.043 | 0.001 | positivo |
| RoBERTaCrawlPT | 10 | soma(PoE) − detector PoE com o limiar ajustado | 0.019 | 0.010 | 0.027 | 0.001 | positivo |
| RoBERTaCrawlPT | 10 | soma(PoE) − soma(ERM) | 0.011 | 0.008 | 0.015 | 0.001 | positivo |
| RoBERTaCrawlPT | 10 | treino sobre a representação do PoE − sobre o encoder congelado | 0.012 | -0.003 | 0.026 | 0.002 | compatível com igualdade |
| RoBERTaCrawlPT | 20 | soma(PoE) − só os rótulos | 0.024 | 0.018 | 0.030 | 0.001 | positivo |
| RoBERTaCrawlPT | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.034 | 0.027 | 0.042 | 0.002 | positivo |
| RoBERTaCrawlPT | 20 | soma(PoE) − soma(ERM) | 0.011 | 0.007 | 0.014 | 0.002 | positivo |
| RoBERTaCrawlPT | 20 | treino sobre a representação do PoE − sobre o encoder congelado | 0.007 | -0.004 | 0.017 | 0.002 | compatível com igualdade |
| RoBERTaCrawlPT | 50 | soma(PoE) − só os rótulos | 0.010 | 0.006 | 0.015 | 0.001 | positivo |
| RoBERTaCrawlPT | 50 | soma(PoE) − detector PoE com o limiar ajustado | 0.052 | 0.045 | 0.058 | 0.002 | positivo |
| RoBERTaCrawlPT | 50 | soma(PoE) − soma(ERM) | 0.010 | 0.005 | 0.014 | 0.002 | positivo |
| RoBERTaCrawlPT | 50 | treino sobre a representação do PoE − sobre o encoder congelado | 0.001 | -0.008 | 0.010 | 0.003 | compatível com igualdade |


## R3 — por fonte

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| covid19br | 20 | soma(PoE) − só os rótulos | 0.054 | 0.039 | 0.070 | 0.002 | positivo |
| covid19br | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.031 | 0.011 | 0.050 | 0.003 | positivo |
| covid19br | 20 | soma(PoE) − soma(ERM) | 0.009 | 0.004 | 0.015 | 0.001 | positivo |
| covid19br | 20 | treino sobre a representação do PoE − sobre o encoder congelado | 0.039 | 0.014 | 0.064 | 0.003 | positivo |
| fakebr | 20 | soma(PoE) − só os rótulos | 0.014 | 0.001 | 0.028 | 0.001 | positivo |
| fakebr | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.070 | 0.058 | 0.081 | 0.001 | positivo |
| fakebr | 20 | soma(PoE) − soma(ERM) | 0.023 | 0.013 | 0.034 | 0.005 | positivo |
| fakebr | 20 | treino sobre a representação do PoE − sobre o encoder congelado | -0.031 | -0.047 | -0.015 | 0.003 | negativo |
| fakewhatsapp_br | 20 | soma(PoE) − só os rótulos | 0.057 | 0.043 | 0.071 | 0.001 | positivo |
| fakewhatsapp_br | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.001 | -0.014 | 0.015 | 0.002 | compatível com igualdade |
| fakewhatsapp_br | 20 | soma(PoE) − soma(ERM) | 0.015 | 0.011 | 0.019 | 0.001 | positivo |
| fakewhatsapp_br | 20 | treino sobre a representação do PoE − sobre o encoder congelado | 0.041 | 0.017 | 0.067 | 0.003 | positivo |
| llm4br300 | 20 | soma(PoE) − só os rótulos | -0.001 | -0.004 | 0.005 | 0.000 | compatível com igualdade |
| llm4br300 | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.017 | 0.003 | 0.029 | 0.002 | positivo |
| llm4br300 | 20 | soma(PoE) − soma(ERM) | -0.001 | -0.003 | 0.001 | 0.000 | compatível com igualdade |
| llm4br300 | 20 | treino sobre a representação do PoE − sobre o encoder congelado | -0.004 | -0.010 | 0.000 | 0.000 | compatível com igualdade |
| selau_pfn | 20 | soma(PoE) − só os rótulos | 0.003 | -0.004 | 0.010 | 0.001 | compatível com igualdade |
| selau_pfn | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.038 | 0.022 | 0.055 | 0.001 | positivo |
| selau_pfn | 20 | soma(PoE) − soma(ERM) | 0.007 | 0.005 | 0.009 | 0.000 | positivo |
| selau_pfn | 20 | treino sobre a representação do PoE − sobre o encoder congelado | -0.009 | -0.022 | 0.003 | 0.003 | compatível com igualdade |


## R4 — ranqueamento (AUROC): contrastes

| grupo | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| média | 20 | soma(PoE) − só os rótulos | 0.043 | 0.024 | 0.065 | 0.001 | positivo |
| média | 20 | soma(PoE) − detector PoE com o limiar ajustado | 0.036 | 0.010 | 0.058 | 0.001 | positivo |
| média | 20 | soma(PoE) − soma(ERM) | 0.014 | 0.010 | 0.019 | 0.001 | positivo |
| média | 20 | treino sobre a representação do PoE − sobre o encoder congelado | 0.014 | -0.021 | 0.047 | 0.001 | compatível com igualdade |


## R4 — ranqueamento (AUROC): níveis

| membro | k | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| média | 20 | só os rótulos | 0.769 | 0.723 | 0.807 | 0.000 |
| média | 20 | PoE, limiar ajustado | 0.775 | 0.769 | 0.782 | 0.002 |
| média | 20 | soma com PoE | 0.812 | 0.785 | 0.833 | 0.001 |
| média | 20 | ERM, limiar ajustado | 0.749 | 0.741 | 0.757 | 0.003 |
| média | 20 | soma com ERM | 0.798 | 0.768 | 0.821 | 0.001 |
| média | 20 | treino sobre a representação do PoE | 0.783 | 0.736 | 0.814 | 0.001 |
| BERTimbau | 20 | só os rótulos | 0.775 | 0.722 | 0.819 | 0.000 |
| BERTimbau | 20 | PoE, limiar ajustado | 0.781 | 0.773 | 0.789 | 0.002 |
| BERTimbau | 20 | soma com PoE | 0.818 | 0.787 | 0.844 | 0.001 |
| BERTimbau | 20 | ERM, limiar ajustado | 0.752 | 0.739 | 0.764 | 0.006 |
| BERTimbau | 20 | soma com ERM | 0.803 | 0.767 | 0.830 | 0.002 |
| BERTimbau | 20 | treino sobre a representação do PoE | 0.793 | 0.739 | 0.830 | 0.002 |
| XLM-R | 20 | só os rótulos | 0.753 | 0.704 | 0.793 | 0.000 |
| XLM-R | 20 | PoE, limiar ajustado | 0.763 | 0.755 | 0.772 | 0.003 |
| XLM-R | 20 | soma com PoE | 0.797 | 0.770 | 0.819 | 0.002 |
| XLM-R | 20 | ERM, limiar ajustado | 0.740 | 0.731 | 0.748 | 0.003 |
| XLM-R | 20 | soma com ERM | 0.784 | 0.755 | 0.808 | 0.002 |
| XLM-R | 20 | treino sobre a representação do PoE | 0.761 | 0.702 | 0.794 | 0.001 |
| RoBERTaCrawlPT | 20 | só os rótulos | 0.778 | 0.732 | 0.816 | 0.000 |
| RoBERTaCrawlPT | 20 | PoE, limiar ajustado | 0.781 | 0.774 | 0.790 | 0.003 |
| RoBERTaCrawlPT | 20 | soma com PoE | 0.820 | 0.793 | 0.843 | 0.001 |
| RoBERTaCrawlPT | 20 | ERM, limiar ajustado | 0.756 | 0.745 | 0.767 | 0.005 |
| RoBERTaCrawlPT | 20 | soma com ERM | 0.806 | 0.777 | 0.831 | 0.002 |
| RoBERTaCrawlPT | 20 | treino sobre a representação do PoE | 0.795 | 0.736 | 0.830 | 0.003 |


## R5 — risco de um único sorteio

| membro | fonte | k | frac_abaixo_so_rotulos | frac_abaixo_detector | frac_abaixo_dos_dois | p05_vs_melhor |
|---|---|---|---|---|---|---|
| BERTimbau | covid19br | 10 | 0.002 | 0.336 | 0.000 | -0.067 |
| BERTimbau | covid19br | 20 | 0.002 | 0.121 | 0.000 | -0.020 |
| BERTimbau | covid19br | 50 | 0.023 | 0.003 | 0.000 | 0.002 |
| BERTimbau | fakebr | 10 | 0.034 | 0.065 | 0.000 | -0.007 |
| BERTimbau | fakebr | 20 | 0.290 | 0.001 | 0.000 | -0.019 |
| BERTimbau | fakebr | 50 | 0.938 | 0.000 | 0.000 | -0.046 |
| BERTimbau | fakewhatsapp_br | 10 | 0.000 | 0.689 | 0.000 | -0.088 |
| BERTimbau | fakewhatsapp_br | 20 | 0.000 | 0.503 | 0.000 | -0.057 |
| BERTimbau | fakewhatsapp_br | 50 | 0.001 | 0.100 | 0.000 | -0.008 |
| BERTimbau | llm4br300 | 10 | 0.239 | 0.123 | 0.001 | -0.007 |
| BERTimbau | llm4br300 | 20 | 0.335 | 0.140 | 0.009 | -0.007 |
| BERTimbau | llm4br300 | 50 | 0.366 | 0.100 | 0.004 | -0.008 |
| BERTimbau | selau_pfn | 10 | 0.122 | 0.114 | 0.000 | -0.018 |
| BERTimbau | selau_pfn | 20 | 0.342 | 0.059 | 0.000 | -0.011 |
| BERTimbau | selau_pfn | 50 | 0.624 | 0.007 | 0.000 | -0.013 |
| XLM-R | covid19br | 10 | 0.000 | 0.294 | 0.000 | -0.059 |
| XLM-R | covid19br | 20 | 0.004 | 0.106 | 0.000 | -0.013 |
| XLM-R | covid19br | 50 | 0.034 | 0.003 | 0.000 | 0.002 |
| XLM-R | fakebr | 10 | 0.011 | 0.279 | 0.000 | -0.030 |
| XLM-R | fakebr | 20 | 0.035 | 0.037 | 0.000 | -0.003 |
| XLM-R | fakebr | 50 | 0.323 | 0.000 | 0.000 | -0.019 |
| XLM-R | fakewhatsapp_br | 10 | 0.001 | 0.501 | 0.000 | -0.055 |
| XLM-R | fakewhatsapp_br | 20 | 0.003 | 0.312 | 0.000 | -0.030 |
| XLM-R | fakewhatsapp_br | 50 | 0.051 | 0.036 | 0.000 | -0.003 |
| XLM-R | llm4br300 | 10 | 0.365 | 0.068 | 0.003 | -0.014 |
| XLM-R | llm4br300 | 20 | 0.462 | 0.045 | 0.004 | -0.011 |
| XLM-R | llm4br300 | 50 | 0.449 | 0.018 | 0.001 | -0.016 |
| XLM-R | selau_pfn | 10 | 0.171 | 0.156 | 0.001 | -0.019 |
| XLM-R | selau_pfn | 20 | 0.421 | 0.096 | 0.003 | -0.017 |
| XLM-R | selau_pfn | 50 | 0.732 | 0.032 | 0.004 | -0.022 |
| RoBERTaCrawlPT | covid19br | 10 | 0.000 | 0.353 | 0.000 | -0.067 |
| RoBERTaCrawlPT | covid19br | 20 | 0.001 | 0.149 | 0.000 | -0.030 |
| RoBERTaCrawlPT | covid19br | 50 | 0.001 | 0.007 | 0.000 | 0.013 |
| RoBERTaCrawlPT | fakebr | 10 | 0.381 | 0.006 | 0.000 | -0.029 |
| RoBERTaCrawlPT | fakebr | 20 | 0.766 | 0.000 | 0.000 | -0.043 |
| RoBERTaCrawlPT | fakebr | 50 | 0.989 | 0.000 | 0.000 | -0.058 |
| RoBERTaCrawlPT | fakewhatsapp_br | 10 | 0.000 | 0.661 | 0.000 | -0.063 |
| RoBERTaCrawlPT | fakewhatsapp_br | 20 | 0.000 | 0.439 | 0.000 | -0.039 |
| RoBERTaCrawlPT | fakewhatsapp_br | 50 | 0.000 | 0.091 | 0.000 | -0.007 |
| RoBERTaCrawlPT | llm4br300 | 10 | 0.000 | 0.402 | 0.000 | -0.008 |
| RoBERTaCrawlPT | llm4br300 | 20 | 0.000 | 0.450 | 0.000 | -0.011 |
| RoBERTaCrawlPT | llm4br300 | 50 | 0.005 | 0.469 | 0.003 | -0.012 |
| RoBERTaCrawlPT | selau_pfn | 10 | 0.188 | 0.081 | 0.000 | -0.013 |
| RoBERTaCrawlPT | selau_pfn | 20 | 0.485 | 0.034 | 0.001 | -0.017 |
| RoBERTaCrawlPT | selau_pfn | 50 | 0.883 | 0.004 | 0.000 | -0.024 |


## Detectores fora da fonte

| modelo | metodo | semente | fonte | auroc | macro_f1_limiar_05 |
|---|---|---|---|---|---|
| BERTimbau | erm | 1 | média | 0.748 | 0.596 |
| BERTimbau | erm | 2 | média | 0.756 | 0.588 |
| BERTimbau | poe | 1 | média | 0.783 | 0.605 |
| BERTimbau | poe | 2 | média | 0.779 | 0.602 |
| RoBERTaCrawlPT | erm | 1 | média | 0.764 | 0.613 |
| RoBERTaCrawlPT | erm | 2 | média | 0.748 | 0.607 |
| RoBERTaCrawlPT | poe | 1 | média | 0.785 | 0.626 |
| RoBERTaCrawlPT | poe | 2 | média | 0.777 | 0.631 |
| XLM-R | erm | 1 | média | 0.737 | 0.587 |
| XLM-R | erm | 2 | média | 0.742 | 0.592 |
| XLM-R | poe | 1 | média | 0.761 | 0.612 |
| XLM-R | poe | 2 | média | 0.766 | 0.597 |
| BERTimbau | poe | 1 | covid19br | 0.761 | 0.493 |
| BERTimbau | poe | 2 | covid19br | 0.763 | 0.489 |
| BERTimbau | erm | 1 | covid19br | 0.748 | 0.446 |
| BERTimbau | erm | 2 | covid19br | 0.751 | 0.420 |
| XLM-R | poe | 1 | covid19br | 0.762 | 0.488 |
| XLM-R | poe | 2 | covid19br | 0.778 | 0.500 |
| XLM-R | erm | 1 | covid19br | 0.742 | 0.486 |
| XLM-R | erm | 2 | covid19br | 0.748 | 0.443 |
| RoBERTaCrawlPT | poe | 1 | covid19br | 0.790 | 0.572 |
| RoBERTaCrawlPT | poe | 2 | covid19br | 0.764 | 0.565 |
| RoBERTaCrawlPT | erm | 1 | covid19br | 0.729 | 0.535 |
| RoBERTaCrawlPT | erm | 2 | covid19br | 0.722 | 0.512 |
| BERTimbau | poe | 1 | fakebr | 0.822 | 0.693 |
| BERTimbau | poe | 2 | fakebr | 0.809 | 0.669 |
| BERTimbau | erm | 1 | fakebr | 0.717 | 0.627 |
| BERTimbau | erm | 2 | fakebr | 0.761 | 0.659 |
| XLM-R | poe | 1 | fakebr | 0.804 | 0.693 |
| XLM-R | poe | 2 | fakebr | 0.793 | 0.622 |
| XLM-R | erm | 1 | fakebr | 0.757 | 0.570 |
| XLM-R | erm | 2 | fakebr | 0.737 | 0.594 |
| RoBERTaCrawlPT | poe | 1 | fakebr | 0.811 | 0.686 |
| RoBERTaCrawlPT | poe | 2 | fakebr | 0.800 | 0.649 |
| RoBERTaCrawlPT | erm | 1 | fakebr | 0.805 | 0.569 |
| RoBERTaCrawlPT | erm | 2 | fakebr | 0.765 | 0.593 |
| BERTimbau | poe | 1 | fakewhatsapp_br | 0.722 | 0.474 |
| BERTimbau | poe | 2 | fakewhatsapp_br | 0.707 | 0.485 |
| BERTimbau | erm | 1 | fakewhatsapp_br | 0.674 | 0.469 |
| BERTimbau | erm | 2 | fakewhatsapp_br | 0.690 | 0.463 |
| XLM-R | poe | 1 | fakewhatsapp_br | 0.687 | 0.525 |
| XLM-R | poe | 2 | fakewhatsapp_br | 0.689 | 0.556 |
| XLM-R | erm | 1 | fakewhatsapp_br | 0.638 | 0.500 |
| XLM-R | erm | 2 | fakewhatsapp_br | 0.647 | 0.552 |
| RoBERTaCrawlPT | poe | 1 | fakewhatsapp_br | 0.711 | 0.548 |
| RoBERTaCrawlPT | poe | 2 | fakewhatsapp_br | 0.704 | 0.588 |
| RoBERTaCrawlPT | erm | 1 | fakewhatsapp_br | 0.683 | 0.520 |
| RoBERTaCrawlPT | erm | 2 | fakewhatsapp_br | 0.667 | 0.516 |
| BERTimbau | poe | 1 | llm4br300 | 0.980 | 0.932 |
| BERTimbau | poe | 2 | llm4br300 | 0.974 | 0.932 |
| BERTimbau | erm | 1 | llm4br300 | 0.991 | 0.963 |
| BERTimbau | erm | 2 | llm4br300 | 0.961 | 0.922 |
| XLM-R | poe | 1 | llm4br300 | 0.967 | 0.921 |
| XLM-R | poe | 2 | llm4br300 | 0.962 | 0.884 |
| XLM-R | erm | 1 | llm4br300 | 0.972 | 0.911 |
| XLM-R | erm | 2 | llm4br300 | 0.977 | 0.904 |
| RoBERTaCrawlPT | poe | 1 | llm4br300 | 0.997 | 0.945 |
| RoBERTaCrawlPT | poe | 2 | llm4br300 | 1.000 | 0.945 |
| RoBERTaCrawlPT | erm | 1 | llm4br300 | 0.994 | 0.956 |
| RoBERTaCrawlPT | erm | 2 | llm4br300 | 0.998 | 0.949 |
| BERTimbau | poe | 1 | selau_pfn | 0.630 | 0.433 |
| BERTimbau | poe | 2 | selau_pfn | 0.642 | 0.434 |
| BERTimbau | erm | 1 | selau_pfn | 0.608 | 0.473 |
| BERTimbau | erm | 2 | selau_pfn | 0.617 | 0.476 |
| XLM-R | poe | 1 | selau_pfn | 0.583 | 0.431 |
| XLM-R | poe | 2 | selau_pfn | 0.609 | 0.425 |
| XLM-R | erm | 1 | selau_pfn | 0.578 | 0.470 |
| XLM-R | erm | 2 | selau_pfn | 0.601 | 0.466 |
| RoBERTaCrawlPT | poe | 1 | selau_pfn | 0.617 | 0.377 |
| RoBERTaCrawlPT | poe | 2 | selau_pfn | 0.619 | 0.407 |
| RoBERTaCrawlPT | erm | 1 | selau_pfn | 0.607 | 0.487 |
| RoBERTaCrawlPT | erm | 2 | selau_pfn | 0.586 | 0.464 |


## R7 — ajuste fino continuado nos k rótulos (10 sorteios, até 3.000 itens por fonte)

| k | receita | macro_f1 | ajuste_continuado_menos_receita | ic_low | ic_high | sorteios |
|---|---|---|---|---|---|---|
| 20 | PoE, limiar ajustado | 0.692 | 0.033 | 0.027 | 0.039 | 10 |
| 20 | ajuste fino continuado | 0.725 | 0.000 | 0.000 | 0.000 | 10 |
| 20 | soma com PoE | 0.724 | 0.001 | -0.003 | 0.005 | 10 |
| 20 | só os rótulos | 0.700 | 0.025 | 0.018 | 0.033 | 10 |
| 20 | treino sobre a representação do PoE | 0.707 | 0.019 | 0.008 | 0.029 | 10 |
| 50 | PoE, limiar ajustado | 0.704 | 0.061 | 0.057 | 0.065 | 10 |
| 50 | ajuste fino continuado | 0.765 | 0.000 | 0.000 | 0.000 | 10 |
| 50 | soma com PoE | 0.762 | 0.004 | 0.002 | 0.006 | 10 |
| 50 | só os rótulos | 0.754 | 0.011 | 0.006 | 0.016 | 10 |
| 50 | treino sobre a representação do PoE | 0.750 | 0.016 | 0.013 | 0.018 | 10 |


## R6 — representação interna

| k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|
| 10 | representação do PoE − soma com PoE | -0.023 | -0.035 | -0.013 | 0.001 | negativo |
| 10 | representação do PoE − representação do ERM | 0.011 | 0.000 | 0.021 | 0.004 | positivo |
| 20 | representação do PoE − soma com PoE | -0.018 | -0.026 | -0.012 | 0.001 | negativo |
| 20 | representação do PoE − representação do ERM | 0.006 | -0.005 | 0.017 | 0.005 | compatível com igualdade |
| 50 | representação do PoE − soma com PoE | -0.013 | -0.019 | -0.009 | 0.001 | negativo |
| 50 | representação do PoE − representação do ERM | 0.001 | -0.010 | 0.010 | 0.005 | compatível com igualdade |


## Verificações

- V3_embedding_max_abs_diff: 4.857778549194336e-06
- V4_degenerados: []
- opcionais: []
- horas_gpu: 12.6
- V2_a7: {'ok': True, 'max_abs_diff': 0.0, 'n': 75000}
- N1_placebo_ok: True
