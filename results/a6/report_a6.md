# A6 — mitigação no treino + poucos rótulos no limiar

Média de 5 fontes nunca vistas no treino. ERM = média de 3 sementes. Decisões com IC de 98.75%; leituras com IC de 95%. Os IC somam a amostragem dos itens, o sorteio dos rótulos e a variabilidade entre sementes de treino.


## Decisões

| hipotese | metodo | estatistica | estimativa | ic_low | ic_high | ic_low_so_itens | ic_high_so_itens | dp_semente | nivel | criterio | decisao | direcao |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H8a·rw | rw | Δ macro-F1 fora da fonte, sem a mitigação: método + 50 rótulos − ERM + 50 rótulos | 0.018 | 0.001 | 0.037 | 0.007 | 0.027 | 0.006 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | inconclusiva | positivo |
| H8a·poe | poe | Δ macro-F1 fora da fonte, sem a mitigação: método + 50 rótulos − ERM + 50 rótulos | 0.027 | 0.009 | 0.047 | 0.018 | 0.037 | 0.006 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | inconclusiva | positivo |
| H8b·rw | rw | Δ macro-F1 fora da fonte, sem o detector: método + 50 rótulos − treinado só nos 50 rótulos | -0.049 | -0.080 | -0.011 | -0.078 | -0.013 | 0.005 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | refutada | negativo |
| H8b·poe | poe | Δ macro-F1 fora da fonte, sem o detector: método + 50 rótulos − treinado só nos 50 rótulos | -0.040 | -0.070 | -0.001 | -0.067 | -0.004 | 0.005 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | refutada | negativo |


## Receita completa (H8a e H8b)

| metodo | H8a | H8a_direcao | H8b | H8b_direcao | receita_completa |
|---|---|---|---|---|---|
| rw | inconclusiva | positivo | refutada | negativo | refutada |
| poe | inconclusiva | positivo | refutada | negativo | refutada |


## Sensibilidades (S1–S5)

| sensibilidade | hipotese | estimativa | ic_low | ic_high | decisao | direcao |
|---|---|---|---|---|---|---|
| S1: referência só com as sementes r1 e r2 | H8a·rw | 0.019 | -0.001 | 0.041 | inconclusiva | compatível com igualdade |
| S1: referência só com as sementes r1 e r2 | H8a·poe | 0.028 | 0.009 | 0.048 | inconclusiva | positivo |
| S2: regra K1 no lugar de K2 | H8a·rw | 0.020 | -0.015 | 0.049 | inconclusiva | compatível com igualdade |
| S2: regra K1 no lugar de K2 | H8a·poe | 0.028 | -0.008 | 0.060 | inconclusiva | compatível com igualdade |
| S2: regra K1 no lugar de K2 | H8b·rw | -0.055 | -0.097 | -0.005 | refutada | negativo |
| S2: regra K1 no lugar de K2 | H8b·poe | -0.046 | -0.091 | 0.007 | refutada | compatível com igualdade |
| S3: sem a fonte covid19br | H8a·rw | 0.024 | 0.002 | 0.047 | inconclusiva | positivo |
| S3: sem a fonte covid19br | H8a·poe | 0.027 | 0.005 | 0.049 | inconclusiva | positivo |
| S3: sem a fonte covid19br | H8b·rw | -0.049 | -0.082 | -0.002 | refutada | negativo |
| S3: sem a fonte covid19br | H8b·poe | -0.046 | -0.080 | -0.001 | refutada | negativo |
| S3: sem a fonte fakebr | H8a·rw | 0.006 | -0.013 | 0.024 | refutada | compatível com igualdade |
| S3: sem a fonte fakebr | H8a·poe | 0.019 | 0.001 | 0.037 | inconclusiva | positivo |
| S3: sem a fonte fakebr | H8b·rw | -0.033 | -0.066 | 0.010 | refutada | compatível com igualdade |
| S3: sem a fonte fakebr | H8b·poe | -0.020 | -0.052 | 0.022 | refutada | compatível com igualdade |
| S3: sem a fonte fakewhatsapp_br | H8a·rw | 0.021 | 0.000 | 0.042 | inconclusiva | positivo |
| S3: sem a fonte fakewhatsapp_br | H8a·poe | 0.027 | 0.006 | 0.048 | inconclusiva | positivo |
| S3: sem a fonte fakewhatsapp_br | H8b·rw | -0.064 | -0.100 | -0.023 | refutada | negativo |
| S3: sem a fonte fakewhatsapp_br | H8b·poe | -0.058 | -0.091 | -0.017 | refutada | negativo |
| S3: sem a fonte llm4br300 | H8a·rw | 0.022 | 0.005 | 0.039 | inconclusiva | positivo |
| S3: sem a fonte llm4br300 | H8a·poe | 0.033 | 0.016 | 0.050 | suportada | positivo |
| S3: sem a fonte llm4br300 | H8b·rw | -0.057 | -0.090 | -0.014 | refutada | negativo |
| S3: sem a fonte llm4br300 | H8b·poe | -0.046 | -0.078 | -0.005 | refutada | negativo |
| S3: sem a fonte selau_pfn | H8a·rw | 0.018 | -0.006 | 0.039 | inconclusiva | compatível com igualdade |
| S3: sem a fonte selau_pfn | H8a·poe | 0.031 | 0.008 | 0.053 | suportada | positivo |
| S3: sem a fonte selau_pfn | H8b·rw | -0.044 | -0.080 | -0.001 | refutada | negativo |
| S3: sem a fonte selau_pfn | H8b·poe | -0.031 | -0.065 | 0.010 | refutada | compatível com igualdade |
| S4: controle tfidf | H8b·rw | -0.002 | -0.031 | 0.029 | refutada | compatível com igualdade |
| S4: controle tfidf | H8b·poe | 0.007 | -0.020 | 0.039 | inconclusiva | compatível com igualdade |
| S5: avaliação sem quase-duplicatas dos rotulados | H8a·rw | 0.018 | -0.001 | 0.036 | inconclusiva | compatível com igualdade |
| S5: avaliação sem quase-duplicatas dos rotulados | H8a·poe | 0.027 | 0.009 | 0.046 | inconclusiva | positivo |
| S5: avaliação sem quase-duplicatas dos rotulados | H8b·rw | -0.048 | -0.079 | -0.009 | refutada | negativo |
| S5: avaliação sem quase-duplicatas dos rotulados | H8b·poe | -0.039 | -0.070 | -0.004 | refutada | negativo |


## R1 — nível de cada receita

| modelo | receita | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|
| erm | limiar 0,5 | 0.586 | 0.575 | 0.598 | 0.005 |
| erm | 50 rótulos no limiar | 0.682 | 0.661 | 0.695 | 0.003 |
| erm | limiar ótimo (oráculo) | 0.689 | 0.677 | 0.699 | 0.004 |
| rw | limiar 0,5 | 0.596 | 0.578 | 0.612 | 0.008 |
| rw | 50 rótulos no limiar | 0.700 | 0.675 | 0.717 | 0.005 |
| rw | limiar ótimo (oráculo) | 0.708 | 0.691 | 0.723 | 0.007 |
| poe | limiar 0,5 | 0.597 | 0.579 | 0.613 | 0.008 |
| poe | 50 rótulos no limiar | 0.709 | 0.687 | 0.726 | 0.005 |
| poe | limiar ótimo (oráculo) | 0.720 | 0.701 | 0.734 | 0.007 |
| adv | limiar 0,5 | 0.545 | 0.527 | 0.563 | 0.008 |
| adv | 50 rótulos no limiar | 0.675 | 0.650 | 0.693 | 0.005 |
| adv | limiar ótimo (oráculo) | 0.685 | 0.664 | 0.701 | 0.007 |
| dro | limiar 0,5 | 0.588 | 0.571 | 0.606 | 0.008 |
| dro | 50 rótulos no limiar | 0.683 | 0.661 | 0.700 | 0.005 |
| dro | limiar ótimo (oráculo) | 0.692 | 0.674 | 0.706 | 0.007 |
| only_bert | treinado só nos 50 rótulos | 0.749 | 0.715 | 0.774 | 0.000 |


## R1/R2 — efeito de cada ingrediente e interação

| metodo | efeito | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|
| rw | mitigação, com limiar 0,5 | 0.010 | -0.009 | 0.029 | 0.009 | compatível com igualdade |
| rw | mitigação, com 50 rótulos (H8a) | 0.018 | 0.004 | 0.033 | 0.006 | positivo |
| rw | 50 rótulos no limiar, no modelo mitigado | 0.104 | 0.077 | 0.126 | 0.008 | positivo |
| rw | receita completa − ERM com limiar 0,5 | 0.114 | 0.087 | 0.135 | 0.007 | positivo |
| rw | interação mitigação × rótulos (R2) | 0.009 | -0.012 | 0.028 | 0.009 | compatível com igualdade |
| poe | mitigação, com limiar 0,5 | 0.011 | -0.009 | 0.030 | 0.009 | compatível com igualdade |
| poe | mitigação, com 50 rótulos (H8a) | 0.027 | 0.013 | 0.043 | 0.006 | positivo |
| poe | 50 rótulos no limiar, no modelo mitigado | 0.112 | 0.087 | 0.134 | 0.008 | positivo |
| poe | receita completa − ERM com limiar 0,5 | 0.123 | 0.098 | 0.142 | 0.007 | positivo |
| poe | interação mitigação × rótulos (R2) | 0.017 | -0.003 | 0.037 | 0.009 | compatível com igualdade |
| adv | mitigação, com limiar 0,5 | -0.041 | -0.062 | -0.022 | 0.009 | negativo |
| adv | mitigação, com 50 rótulos (H8a) | -0.007 | -0.027 | 0.014 | 0.006 | compatível com igualdade |
| adv | 50 rótulos no limiar, no modelo mitigado | 0.130 | 0.103 | 0.152 | 0.008 | positivo |
| adv | receita completa − ERM com limiar 0,5 | 0.088 | 0.063 | 0.108 | 0.007 | positivo |
| adv | interação mitigação × rótulos (R2) | 0.034 | 0.009 | 0.060 | 0.009 | positivo |
| dro | mitigação, com limiar 0,5 | 0.002 | -0.016 | 0.021 | 0.009 | compatível com igualdade |
| dro | mitigação, com 50 rótulos (H8a) | 0.001 | -0.014 | 0.016 | 0.006 | compatível com igualdade |
| dro | 50 rótulos no limiar, no modelo mitigado | 0.094 | 0.070 | 0.115 | 0.008 | positivo |
| dro | receita completa − ERM com limiar 0,5 | 0.097 | 0.073 | 0.116 | 0.007 | positivo |
| dro | interação mitigação × rótulos (R2) | -0.001 | -0.021 | 0.020 | 0.009 | compatível com igualdade |
| erm | 50 rótulos no limiar, no ERM | 0.095 | 0.075 | 0.110 | 0.005 | positivo |


## R3 — orçamento de rótulos: níveis

| modelo | regra | k | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| erm | K1 | 10 | 0.652 | 0.607 | 0.680 | 0.004 |
| rw | K1 | 10 | 0.670 | 0.609 | 0.708 | 0.007 |
| poe | K1 | 10 | 0.676 | 0.619 | 0.714 | 0.007 |
| erm | K2 | 10 | 0.664 | 0.619 | 0.691 | 0.003 |
| rw | K2 | 10 | 0.680 | 0.636 | 0.711 | 0.005 |
| poe | K2 | 10 | 0.689 | 0.640 | 0.720 | 0.005 |
| erm | K3 | 10 | 0.630 | 0.605 | 0.652 | 0.004 |
| rw | K3 | 10 | 0.646 | 0.614 | 0.674 | 0.008 |
| poe | K3 | 10 | 0.654 | 0.620 | 0.683 | 0.008 |
| only_bert | K2 | 10 | 0.658 | 0.598 | 0.711 | 0.000 |
| erm | K1 | 20 | 0.665 | 0.634 | 0.685 | 0.004 |
| rw | K1 | 20 | 0.685 | 0.642 | 0.712 | 0.007 |
| poe | K1 | 20 | 0.692 | 0.650 | 0.721 | 0.007 |
| erm | K2 | 20 | 0.673 | 0.641 | 0.692 | 0.003 |
| rw | K2 | 20 | 0.691 | 0.656 | 0.714 | 0.005 |
| poe | K2 | 20 | 0.700 | 0.665 | 0.723 | 0.005 |
| erm | K3 | 20 | 0.643 | 0.621 | 0.664 | 0.004 |
| rw | K3 | 20 | 0.661 | 0.633 | 0.688 | 0.008 |
| poe | K3 | 20 | 0.671 | 0.642 | 0.698 | 0.008 |
| only_bert | K2 | 20 | 0.701 | 0.649 | 0.740 | 0.000 |
| erm | K1 | 50 | 0.675 | 0.657 | 0.690 | 0.004 |
| rw | K1 | 50 | 0.695 | 0.668 | 0.716 | 0.007 |
| poe | K1 | 50 | 0.703 | 0.676 | 0.726 | 0.007 |
| erm | K2 | 50 | 0.682 | 0.662 | 0.695 | 0.003 |
| rw | K2 | 50 | 0.700 | 0.676 | 0.718 | 0.005 |
| poe | K2 | 50 | 0.709 | 0.686 | 0.727 | 0.005 |
| erm | K3 | 50 | 0.656 | 0.639 | 0.671 | 0.004 |
| rw | K3 | 50 | 0.676 | 0.653 | 0.697 | 0.007 |
| poe | K3 | 50 | 0.686 | 0.664 | 0.707 | 0.007 |
| only_bert | K2 | 50 | 0.749 | 0.715 | 0.774 | 0.000 |
| erm | K1 | 100 | 0.680 | 0.665 | 0.695 | 0.004 |
| rw | K1 | 100 | 0.700 | 0.675 | 0.720 | 0.007 |
| poe | K1 | 100 | 0.709 | 0.687 | 0.730 | 0.007 |
| erm | K2 | 100 | 0.686 | 0.671 | 0.699 | 0.003 |
| rw | K2 | 100 | 0.704 | 0.684 | 0.720 | 0.006 |
| poe | K2 | 100 | 0.713 | 0.694 | 0.731 | 0.006 |
| erm | K3 | 100 | 0.661 | 0.646 | 0.675 | 0.004 |
| rw | K3 | 100 | 0.682 | 0.661 | 0.701 | 0.007 |
| poe | K3 | 100 | 0.691 | 0.670 | 0.711 | 0.007 |
| only_bert | K2 | 100 | 0.777 | 0.750 | 0.795 | 0.000 |


## R3 — orçamento de rótulos: contrastes

| metodo | regra | k | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|---|
| rw | K1 | 10 | método − ERM | 0.018 | -0.031 | 0.059 | 0.008 | compatível com igualdade |
| poe | K1 | 10 | método − ERM | 0.024 | -0.021 | 0.068 | 0.008 | compatível com igualdade |
| rw | K2 | 10 | método − ERM | 0.017 | 0.003 | 0.030 | 0.006 | positivo |
| poe | K2 | 10 | método − ERM | 0.026 | 0.012 | 0.038 | 0.006 | positivo |
| rw | K3 | 10 | método − ERM | 0.016 | -0.008 | 0.042 | 0.009 | compatível com igualdade |
| poe | K3 | 10 | método − ERM | 0.025 | -0.001 | 0.053 | 0.009 | compatível com igualdade |
| rw | K2 | 10 | método − só os rótulos | 0.022 | -0.017 | 0.068 | 0.005 | compatível com igualdade |
| poe | K2 | 10 | método − só os rótulos | 0.031 | -0.009 | 0.073 | 0.005 | compatível com igualdade |
| rw | K1 | 20 | método − ERM | 0.020 | -0.018 | 0.051 | 0.008 | compatível com igualdade |
| poe | K1 | 20 | método − ERM | 0.027 | -0.011 | 0.061 | 0.008 | compatível com igualdade |
| rw | K2 | 20 | método − ERM | 0.018 | 0.003 | 0.032 | 0.006 | positivo |
| poe | K2 | 20 | método − ERM | 0.027 | 0.013 | 0.040 | 0.006 | positivo |
| rw | K3 | 20 | método − ERM | 0.018 | -0.005 | 0.041 | 0.009 | compatível com igualdade |
| poe | K3 | 20 | método − ERM | 0.028 | 0.005 | 0.051 | 0.009 | positivo |
| rw | K2 | 20 | método − só os rótulos | -0.010 | -0.043 | 0.027 | 0.005 | compatível com igualdade |
| poe | K2 | 20 | método − só os rótulos | -0.001 | -0.033 | 0.036 | 0.005 | compatível com igualdade |
| rw | K1 | 50 | método − ERM | 0.020 | -0.006 | 0.043 | 0.008 | compatível com igualdade |
| poe | K1 | 50 | método − ERM | 0.028 | 0.001 | 0.053 | 0.008 | positivo |
| rw | K2 | 50 | método − ERM | 0.018 | 0.004 | 0.032 | 0.006 | positivo |
| poe | K2 | 50 | método − ERM | 0.027 | 0.012 | 0.042 | 0.006 | positivo |
| rw | K3 | 50 | método − ERM | 0.020 | -0.001 | 0.038 | 0.008 | compatível com igualdade |
| poe | K3 | 50 | método − ERM | 0.030 | 0.010 | 0.049 | 0.008 | positivo |
| rw | K2 | 50 | método − só os rótulos | -0.049 | -0.073 | -0.020 | 0.005 | negativo |
| poe | K2 | 50 | método − só os rótulos | -0.040 | -0.064 | -0.010 | 0.005 | negativo |
| rw | K1 | 100 | método − ERM | 0.019 | -0.004 | 0.041 | 0.008 | compatível com igualdade |
| poe | K1 | 100 | método − ERM | 0.029 | 0.006 | 0.050 | 0.008 | positivo |
| rw | K2 | 100 | método − ERM | 0.018 | 0.003 | 0.034 | 0.007 | positivo |
| poe | K2 | 100 | método − ERM | 0.028 | 0.013 | 0.043 | 0.007 | positivo |
| rw | K3 | 100 | método − ERM | 0.021 | 0.003 | 0.038 | 0.008 | positivo |
| poe | K3 | 100 | método − ERM | 0.031 | 0.012 | 0.050 | 0.008 | positivo |
| rw | K2 | 100 | método − só os rótulos | -0.074 | -0.094 | -0.047 | 0.006 | negativo |
| poe | K2 | 100 | método − só os rótulos | -0.064 | -0.084 | -0.038 | 0.006 | negativo |


## R3 — k rótulos com mitigação − 50 rótulos sem mitigação

| metodo | k_com_mitigacao | k_sem_mitigacao | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| rw | 10 | 50 | -0.001 | -0.047 | 0.035 | 0.006 | compatível com igualdade |
| poe | 10 | 50 | 0.008 | -0.040 | 0.044 | 0.006 | compatível com igualdade |
| rw | 20 | 50 | 0.009 | -0.026 | 0.038 | 0.006 | compatível com igualdade |
| poe | 20 | 50 | 0.018 | -0.020 | 0.049 | 0.006 | compatível com igualdade |
| rw | 50 | 50 | 0.018 | 0.004 | 0.033 | 0.006 | positivo |
| poe | 50 | 50 | 0.027 | 0.013 | 0.042 | 0.006 | positivo |
| rw | 100 | 50 | 0.022 | -0.000 | 0.046 | 0.007 | compatível com igualdade |
| poe | 100 | 50 | 0.031 | 0.008 | 0.056 | 0.007 | positivo |


## R4 — por fonte

| fonte | metodo | contraste | metodo_valor | erm_k | erm_fix | so_rotulos | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|---|---|---|---|
| covid19br | rw | método − ERM (k rótulos) | 0.674 | 0.679 | 0.428 | 0.725 | -0.005 | -0.021 | 0.011 | 0.002 | compatível com igualdade |
| covid19br | rw | método − só os rótulos | 0.674 | 0.679 | 0.428 | 0.725 | -0.051 | -0.101 | 0.018 | 0.001 | compatível com igualdade |
| covid19br | rw | receita completa − ERM com 0,5 | 0.674 | 0.679 | 0.428 | 0.725 | 0.246 | 0.213 | 0.275 | 0.009 | positivo |
| covid19br | poe | método − ERM (k rótulos) | 0.707 | 0.679 | 0.428 | 0.725 | 0.028 | 0.011 | 0.044 | 0.002 | positivo |
| covid19br | poe | método − só os rótulos | 0.707 | 0.679 | 0.428 | 0.725 | -0.018 | -0.064 | 0.049 | 0.001 | compatível com igualdade |
| covid19br | poe | receita completa − ERM com 0,5 | 0.707 | 0.679 | 0.428 | 0.725 | 0.279 | 0.241 | 0.310 | 0.009 | positivo |
| covid19br | adv | método − ERM (k rótulos) | 0.701 | 0.679 | 0.428 | 0.725 | 0.022 | -0.004 | 0.049 | 0.002 | compatível com igualdade |
| covid19br | adv | método − só os rótulos | 0.701 | 0.679 | 0.428 | 0.725 | -0.024 | -0.076 | 0.044 | 0.001 | compatível com igualdade |
| covid19br | adv | receita completa − ERM com 0,5 | 0.701 | 0.679 | 0.428 | 0.725 | 0.272 | 0.233 | 0.306 | 0.009 | positivo |
| covid19br | dro | método − ERM (k rótulos) | 0.689 | 0.679 | 0.428 | 0.725 | 0.010 | -0.011 | 0.030 | 0.002 | compatível com igualdade |
| covid19br | dro | método − só os rótulos | 0.689 | 0.679 | 0.428 | 0.725 | -0.036 | -0.086 | 0.030 | 0.001 | compatível com igualdade |
| covid19br | dro | receita completa − ERM com 0,5 | 0.689 | 0.679 | 0.428 | 0.725 | 0.260 | 0.220 | 0.295 | 0.009 | positivo |
| fakebr | rw | método − ERM (k rótulos) | 0.745 | 0.677 | 0.637 | 0.859 | 0.068 | 0.023 | 0.111 | 0.021 | positivo |
| fakebr | rw | método − só os rótulos | 0.745 | 0.677 | 0.637 | 0.859 | -0.114 | -0.166 | -0.058 | 0.019 | negativo |
| fakebr | rw | receita completa − ERM com 0,5 | 0.745 | 0.677 | 0.637 | 0.859 | 0.108 | 0.058 | 0.155 | 0.022 | positivo |
| fakebr | poe | método − ERM (k rótulos) | 0.739 | 0.677 | 0.637 | 0.859 | 0.062 | 0.019 | 0.107 | 0.021 | positivo |
| fakebr | poe | método − só os rótulos | 0.739 | 0.677 | 0.637 | 0.859 | -0.120 | -0.175 | -0.062 | 0.019 | negativo |
| fakebr | poe | receita completa − ERM com 0,5 | 0.739 | 0.677 | 0.637 | 0.859 | 0.102 | 0.054 | 0.148 | 0.022 | positivo |
| fakebr | adv | método − ERM (k rótulos) | 0.678 | 0.677 | 0.637 | 0.859 | 0.001 | -0.043 | 0.044 | 0.021 | compatível com igualdade |
| fakebr | adv | método − só os rótulos | 0.678 | 0.677 | 0.637 | 0.859 | -0.181 | -0.235 | -0.123 | 0.019 | negativo |
| fakebr | adv | receita completa − ERM com 0,5 | 0.678 | 0.677 | 0.637 | 0.859 | 0.041 | -0.004 | 0.087 | 0.022 | compatível com igualdade |
| fakebr | dro | método − ERM (k rótulos) | 0.698 | 0.677 | 0.637 | 0.859 | 0.021 | -0.022 | 0.064 | 0.021 | compatível com igualdade |
| fakebr | dro | método − só os rótulos | 0.698 | 0.677 | 0.637 | 0.859 | -0.161 | -0.216 | -0.103 | 0.019 | negativo |
| fakebr | dro | receita completa − ERM com 0,5 | 0.698 | 0.677 | 0.637 | 0.859 | 0.062 | 0.013 | 0.107 | 0.022 | positivo |
| fakewhatsapp_br | rw | método − ERM (k rótulos) | 0.639 | 0.631 | 0.452 | 0.630 | 0.008 | -0.017 | 0.032 | 0.012 | compatível com igualdade |
| fakewhatsapp_br | rw | método − só os rótulos | 0.639 | 0.631 | 0.452 | 0.630 | 0.010 | -0.041 | 0.074 | 0.010 | compatível com igualdade |
| fakewhatsapp_br | rw | receita completa − ERM com 0,5 | 0.639 | 0.631 | 0.452 | 0.630 | 0.187 | 0.148 | 0.226 | 0.017 | positivo |
| fakewhatsapp_br | poe | método − ERM (k rótulos) | 0.662 | 0.631 | 0.452 | 0.630 | 0.030 | 0.005 | 0.054 | 0.012 | positivo |
| fakewhatsapp_br | poe | método − só os rótulos | 0.662 | 0.631 | 0.452 | 0.630 | 0.032 | -0.017 | 0.098 | 0.010 | compatível com igualdade |
| fakewhatsapp_br | poe | receita completa − ERM com 0,5 | 0.662 | 0.631 | 0.452 | 0.630 | 0.209 | 0.170 | 0.247 | 0.017 | positivo |
| fakewhatsapp_br | adv | método − ERM (k rótulos) | 0.609 | 0.631 | 0.452 | 0.630 | -0.022 | -0.064 | 0.014 | 0.012 | compatível com igualdade |
| fakewhatsapp_br | adv | método − só os rótulos | 0.609 | 0.631 | 0.452 | 0.630 | -0.021 | -0.083 | 0.047 | 0.010 | compatível com igualdade |
| fakewhatsapp_br | adv | receita completa − ERM com 0,5 | 0.609 | 0.631 | 0.452 | 0.630 | 0.157 | 0.103 | 0.200 | 0.017 | positivo |
| fakewhatsapp_br | dro | método − ERM (k rótulos) | 0.617 | 0.631 | 0.452 | 0.630 | -0.015 | -0.040 | 0.010 | 0.012 | compatível com igualdade |
| fakewhatsapp_br | dro | método − só os rótulos | 0.617 | 0.631 | 0.452 | 0.630 | -0.013 | -0.063 | 0.056 | 0.010 | compatível com igualdade |
| fakewhatsapp_br | dro | receita completa − ERM com 0,5 | 0.617 | 0.631 | 0.452 | 0.630 | 0.165 | 0.125 | 0.202 | 0.017 | positivo |
| llm4br300 | rw | método − ERM (k rótulos) | 0.922 | 0.919 | 0.941 | 0.941 | 0.003 | -0.047 | 0.050 | 0.019 | compatível com igualdade |
| llm4br300 | rw | método − só os rótulos | 0.922 | 0.919 | 0.941 | 0.941 | -0.019 | -0.079 | 0.054 | 0.017 | compatível com igualdade |
| llm4br300 | rw | receita completa − ERM com 0,5 | 0.922 | 0.919 | 0.941 | 0.941 | -0.019 | -0.128 | 0.048 | 0.021 | compatível com igualdade |
| llm4br300 | poe | método − ERM (k rótulos) | 0.924 | 0.919 | 0.941 | 0.941 | 0.005 | -0.041 | 0.051 | 0.019 | compatível com igualdade |
| llm4br300 | poe | método − só os rótulos | 0.924 | 0.919 | 0.941 | 0.941 | -0.017 | -0.082 | 0.051 | 0.017 | compatível com igualdade |
| llm4br300 | poe | receita completa − ERM com 0,5 | 0.924 | 0.919 | 0.941 | 0.941 | -0.017 | -0.119 | 0.050 | 0.021 | compatível com igualdade |
| llm4br300 | adv | método − ERM (k rótulos) | 0.861 | 0.919 | 0.941 | 0.941 | -0.058 | -0.135 | 0.022 | 0.019 | compatível com igualdade |
| llm4br300 | adv | método − só os rótulos | 0.861 | 0.919 | 0.941 | 0.941 | -0.080 | -0.160 | 0.017 | 0.017 | compatível com igualdade |
| llm4br300 | adv | receita completa − ERM com 0,5 | 0.861 | 0.919 | 0.941 | 0.941 | -0.080 | -0.177 | -0.008 | 0.021 | negativo |
| llm4br300 | dro | método − ERM (k rótulos) | 0.917 | 0.919 | 0.941 | 0.941 | -0.002 | -0.054 | 0.048 | 0.019 | compatível com igualdade |
| llm4br300 | dro | método − só os rótulos | 0.917 | 0.919 | 0.941 | 0.941 | -0.024 | -0.082 | 0.046 | 0.017 | compatível com igualdade |
| llm4br300 | dro | receita completa − ERM com 0,5 | 0.917 | 0.919 | 0.941 | 0.941 | -0.024 | -0.119 | 0.041 | 0.021 | compatível com igualdade |
| selau_pfn | rw | método − ERM (k rótulos) | 0.519 | 0.502 | 0.474 | 0.592 | 0.017 | 0.006 | 0.029 | 0.005 | positivo |
| selau_pfn | rw | método − só os rótulos | 0.519 | 0.502 | 0.474 | 0.592 | -0.073 | -0.112 | -0.002 | 0.004 | negativo |
| selau_pfn | rw | receita completa − ERM com 0,5 | 0.519 | 0.502 | 0.474 | 0.592 | 0.045 | 0.021 | 0.062 | 0.004 | positivo |
| selau_pfn | poe | método − ERM (k rótulos) | 0.515 | 0.502 | 0.474 | 0.592 | 0.013 | 0.003 | 0.024 | 0.005 | positivo |
| selau_pfn | poe | método − só os rótulos | 0.515 | 0.502 | 0.474 | 0.592 | -0.077 | -0.117 | -0.005 | 0.004 | negativo |
| selau_pfn | poe | receita completa − ERM com 0,5 | 0.515 | 0.502 | 0.474 | 0.592 | 0.041 | 0.021 | 0.056 | 0.004 | positivo |
| selau_pfn | adv | método − ERM (k rótulos) | 0.525 | 0.502 | 0.474 | 0.592 | 0.022 | 0.010 | 0.034 | 0.005 | positivo |
| selau_pfn | adv | método − só os rótulos | 0.525 | 0.502 | 0.474 | 0.592 | -0.067 | -0.106 | 0.005 | 0.004 | compatível com igualdade |
| selau_pfn | adv | receita completa − ERM com 0,5 | 0.525 | 0.502 | 0.474 | 0.592 | 0.051 | 0.026 | 0.066 | 0.004 | positivo |
| selau_pfn | dro | método − ERM (k rótulos) | 0.493 | 0.502 | 0.474 | 0.592 | -0.009 | -0.021 | 0.007 | 0.005 | compatível com igualdade |
| selau_pfn | dro | método − só os rótulos | 0.493 | 0.502 | 0.474 | 0.592 | -0.099 | -0.140 | -0.020 | 0.004 | negativo |
| selau_pfn | dro | receita completa − ERM com 0,5 | 0.493 | 0.502 | 0.474 | 0.592 | 0.019 | 0.008 | 0.030 | 0.004 | positivo |


## R5 — risco de um único sorteio

| fonte | k | modelo | media | p05 | p95 | frac_abaixo_erm_fixo | frac_abaixo_proprio_fixo |
|---|---|---|---|---|---|---|---|
| covid19br | 10 | erm | 0.662 | 0.599 | 0.686 | 0.000 | 0.000 |
| covid19br | 10 | poe | 0.688 | 0.619 | 0.718 | 0.000 | 0.005 |
| covid19br | 10 | rw | 0.660 | 0.610 | 0.676 | 0.000 | 0.000 |
| covid19br | 20 | erm | 0.670 | 0.628 | 0.685 | 0.000 | 0.000 |
| covid19br | 20 | poe | 0.698 | 0.657 | 0.716 | 0.000 | 0.000 |
| covid19br | 20 | rw | 0.669 | 0.640 | 0.679 | 0.000 | 0.000 |
| covid19br | 50 | erm | 0.677 | 0.661 | 0.686 | 0.000 | 0.000 |
| covid19br | 50 | poe | 0.707 | 0.688 | 0.718 | 0.000 | 0.000 |
| covid19br | 50 | rw | 0.674 | 0.661 | 0.679 | 0.000 | 0.000 |
| covid19br | 100 | erm | 0.680 | 0.669 | 0.687 | 0.000 | 0.000 |
| covid19br | 100 | poe | 0.711 | 0.698 | 0.720 | 0.000 | 0.000 |
| covid19br | 100 | rw | 0.675 | 0.671 | 0.680 | 0.000 | 0.000 |
| fakebr | 10 | erm | 0.670 | 0.610 | 0.688 | 0.107 | 0.107 |
| fakebr | 10 | poe | 0.722 | 0.654 | 0.746 | 0.016 | 0.064 |
| fakebr | 10 | rw | 0.726 | 0.655 | 0.753 | 0.016 | 0.064 |
| fakebr | 20 | erm | 0.678 | 0.646 | 0.688 | 0.046 | 0.030 |
| fakebr | 20 | poe | 0.731 | 0.695 | 0.746 | 0.004 | 0.009 |
| fakebr | 20 | rw | 0.736 | 0.695 | 0.753 | 0.004 | 0.009 |
| fakebr | 50 | erm | 0.684 | 0.667 | 0.689 | 0.002 | 0.000 |
| fakebr | 50 | poe | 0.739 | 0.722 | 0.747 | 0.000 | 0.000 |
| fakebr | 50 | rw | 0.745 | 0.719 | 0.753 | 0.000 | 0.000 |
| fakebr | 100 | erm | 0.687 | 0.682 | 0.689 | 0.000 | 0.000 |
| fakebr | 100 | poe | 0.742 | 0.734 | 0.747 | 0.000 | 0.000 |
| fakebr | 100 | rw | 0.749 | 0.738 | 0.754 | 0.000 | 0.000 |
| fakewhatsapp_br | 10 | erm | 0.628 | 0.579 | 0.642 | 0.002 | 0.000 |
| fakewhatsapp_br | 10 | poe | 0.648 | 0.589 | 0.666 | 0.002 | 0.002 |
| fakewhatsapp_br | 10 | rw | 0.627 | 0.581 | 0.642 | 0.002 | 0.000 |
| fakewhatsapp_br | 20 | erm | 0.635 | 0.606 | 0.645 | 0.000 | 0.000 |
| fakewhatsapp_br | 20 | poe | 0.655 | 0.626 | 0.666 | 0.000 | 0.000 |
| fakewhatsapp_br | 20 | rw | 0.634 | 0.606 | 0.644 | 0.000 | 0.000 |
| fakewhatsapp_br | 50 | erm | 0.640 | 0.628 | 0.645 | 0.000 | 0.000 |
| fakewhatsapp_br | 50 | poe | 0.662 | 0.649 | 0.668 | 0.000 | 0.000 |
| fakewhatsapp_br | 50 | rw | 0.639 | 0.626 | 0.645 | 0.000 | 0.000 |
| fakewhatsapp_br | 100 | erm | 0.642 | 0.636 | 0.645 | 0.000 | 0.000 |
| fakewhatsapp_br | 100 | poe | 0.664 | 0.654 | 0.669 | 0.000 | 0.000 |
| fakewhatsapp_br | 100 | rw | 0.641 | 0.634 | 0.645 | 0.000 | 0.000 |
| llm4br300 | 10 | erm | 0.869 | 0.719 | 0.940 | 0.959 | 0.779 |
| llm4br300 | 10 | poe | 0.874 | 0.715 | 0.961 | 0.748 | 0.748 |
| llm4br300 | 10 | rw | 0.869 | 0.715 | 0.954 | 0.748 | 0.748 |
| llm4br300 | 20 | erm | 0.892 | 0.795 | 0.942 | 0.960 | 0.836 |
| llm4br300 | 20 | poe | 0.900 | 0.791 | 0.960 | 0.693 | 0.468 |
| llm4br300 | 20 | rw | 0.896 | 0.791 | 0.953 | 0.692 | 0.661 |
| llm4br300 | 50 | erm | 0.917 | 0.864 | 0.947 | 0.848 | 0.766 |
| llm4br300 | 50 | poe | 0.924 | 0.860 | 0.959 | 0.628 | 0.383 |
| llm4br300 | 50 | rw | 0.922 | 0.859 | 0.955 | 0.564 | 0.542 |
| llm4br300 | 100 | erm | 0.928 | 0.892 | 0.959 | 0.719 | 0.619 |
| llm4br300 | 100 | poe | 0.935 | 0.892 | 0.964 | 0.522 | 0.248 |
| llm4br300 | 100 | rw | 0.934 | 0.881 | 0.964 | 0.490 | 0.463 |
| selau_pfn | 10 | erm | 0.500 | 0.494 | 0.505 | 0.004 | 0.004 |
| selau_pfn | 10 | poe | 0.515 | 0.505 | 0.522 | 0.004 | 0.001 |
| selau_pfn | 10 | rw | 0.520 | 0.509 | 0.528 | 0.001 | 0.001 |
| selau_pfn | 20 | erm | 0.500 | 0.479 | 0.505 | 0.000 | 0.000 |
| selau_pfn | 20 | poe | 0.516 | 0.493 | 0.524 | 0.000 | 0.000 |
| selau_pfn | 20 | rw | 0.519 | 0.493 | 0.530 | 0.000 | 0.000 |
| selau_pfn | 50 | erm | 0.501 | 0.484 | 0.506 | 0.000 | 0.000 |
| selau_pfn | 50 | poe | 0.515 | 0.500 | 0.523 | 0.000 | 0.000 |
| selau_pfn | 50 | rw | 0.519 | 0.500 | 0.530 | 0.000 | 0.000 |
| selau_pfn | 100 | erm | 0.502 | 0.493 | 0.505 | 0.000 | 0.000 |
| selau_pfn | 100 | poe | 0.515 | 0.504 | 0.524 | 0.000 | 0.000 |
| selau_pfn | 100 | rw | 0.519 | 0.507 | 0.530 | 0.000 | 0.000 |


## R6 — fração da queda recuperada

| receita | macro_f1 | ic_low | ic_high | fracao_recuperada |
|---|---|---|---|---|
| queda total (ERM, 0,5) | 0.230 | 0.223 | 0.236 |  |
| ERM + 50 rótulos | 0.682 | 0.336 | 0.464 | 0.416 |
| reponderação, limiar 0,5 | 0.596 | 0.021 | 0.062 | 0.042 |
| reponderação + 50 rótulos | 0.700 | 0.401 | 0.552 | 0.495 |
| PoE, limiar 0,5 | 0.597 | 0.022 | 0.069 | 0.046 |
| PoE + 50 rótulos | 0.709 | 0.444 | 0.596 | 0.535 |
| só os rótulos (BERTimbau congelado) | 0.749 | 0.563 | 0.816 | 0.710 |


## R7 — adversário e Group DRO

| metodo | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|
| adv | sem a mitigação: método + 50 rótulos − ERM + 50 rótulos | -0.007 | -0.028 | 0.012 | 0.006 | compatível com igualdade |
| dro | sem a mitigação: método + 50 rótulos − ERM + 50 rótulos | 0.001 | -0.015 | 0.016 | 0.006 | compatível com igualdade |
| adv | sem o detector: método + 50 rótulos − treinado só nos 50 rótulos | -0.075 | -0.104 | -0.044 | 0.005 | negativo |
| dro | sem o detector: método + 50 rótulos − treinado só nos 50 rótulos | -0.066 | -0.091 | -0.038 | 0.005 | negativo |


## Controle treinado só nos rótulos

| fonte | controle | k | macro_f1 | frac_uma_classe | penalidade_mediana | auroc |
|---|---|---|---|---|---|---|
| covid19br | only_bert | 10 | 0.618 | 0.009 | 0.316 |  |
| covid19br | only_bert | 20 | 0.668 | 0.000 | 0.316 |  |
| covid19br | only_bert | 50 | 0.725 | 0.000 | 0.316 | 0.811 |
| covid19br | only_bert | 100 | 0.755 | 0.000 | 1.000 |  |
| covid19br | only_tfidf | 50 | 0.696 | 0.000 | 0.100 | 0.777 |
| fakebr | only_bert | 10 | 0.707 | 0.000 | 0.001 |  |
| fakebr | only_bert | 20 | 0.780 | 0.000 | 0.001 |  |
| fakebr | only_bert | 50 | 0.859 | 0.000 | 0.100 | 0.944 |
| fakebr | only_bert | 100 | 0.901 | 0.000 | 0.316 |  |
| fakebr | only_tfidf | 50 | 0.715 | 0.000 | 0.001 | 0.795 |
| fakewhatsapp_br | only_bert | 10 | 0.556 | 0.002 | 1.000 |  |
| fakewhatsapp_br | only_bert | 20 | 0.584 | 0.000 | 1.000 |  |
| fakewhatsapp_br | only_bert | 50 | 0.630 | 0.000 | 1.000 | 0.682 |
| fakewhatsapp_br | only_bert | 100 | 0.664 | 0.000 | 1.000 |  |
| fakewhatsapp_br | only_tfidf | 50 | 0.627 | 0.000 | 0.001 | 0.683 |
| llm4br300 | only_bert | 10 | 0.888 | 0.000 | 0.001 |  |
| llm4br300 | only_bert | 20 | 0.916 | 0.000 | 0.001 |  |
| llm4br300 | only_bert | 50 | 0.941 | 0.000 | 0.100 | 1.000 |
| llm4br300 | only_bert | 100 | 0.955 | 0.000 | 0.316 |  |
| llm4br300 | only_tfidf | 50 | 0.940 | 0.000 | 0.001 | 0.999 |
| selau_pfn | only_bert | 10 | 0.522 | 0.283 | 0.001 |  |
| selau_pfn | only_bert | 20 | 0.558 | 0.085 | 3.162 |  |
| selau_pfn | only_bert | 50 | 0.592 | 0.003 | 10.000 | 0.693 |
| selau_pfn | only_bert | 100 | 0.612 | 0.000 | 10.000 |  |
| selau_pfn | only_tfidf | 50 | 0.531 | 0.003 | 1000.000 | 0.566 |


## V4 — sorteios com uma classe só

| source | k | frac_uma_classe | sinalizado |
|---|---|---|---|
| covid19br | 10 | 0.009 | False |
| covid19br | 20 | 0.000 | False |
| covid19br | 50 | 0.000 | False |
| covid19br | 100 | 0.000 | False |
| fakebr | 10 | 0.000 | False |
| fakebr | 20 | 0.000 | False |
| fakebr | 50 | 0.000 | False |
| fakebr | 100 | 0.000 | False |
| fakewhatsapp_br | 10 | 0.002 | False |
| fakewhatsapp_br | 20 | 0.000 | False |
| fakewhatsapp_br | 50 | 0.000 | False |
| fakewhatsapp_br | 100 | 0.000 | False |
| llm4br300 | 10 | 0.000 | False |
| llm4br300 | 20 | 0.000 | False |
| llm4br300 | 50 | 0.000 | False |
| llm4br300 | 100 | 0.000 | False |
| selau_pfn | 10 | 0.283 | False |
| selau_pfn | 20 | 0.085 | True |
| selau_pfn | 50 | 0.003 | False |
| selau_pfn | 100 | 0.000 | False |


## Verificações

- V2 (reproduz as réplicas do A5): {'ok': True, 'max_abs_diff': 0.0, 'n': 455455}
- V3 (reproduz a tabela de sementes do A5): {'ok': True, 'max_abs_diff': 0.0, 'n': 35}
- V4 (combinações com > 5% de sorteios de uma classe, k ≥ 20): 1
