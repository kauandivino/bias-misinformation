# A7 — detector mitigado e rótulos locais juntos

Média de 5 fontes nunca vistas no treino do detector. ERM = média de 3 sementes. Decisões com IC de 98.75%; leituras com IC de 95%. Os IC somam a amostragem dos itens, o sorteio dos rótulos e a variabilidade entre sementes de treino.


## Decisões

| hipotese | metodo | estatistica | estimativa | ic_low | ic_high | ic_low_so_itens | ic_high_so_itens | dp_semente | nivel | criterio | decisao | direcao |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H9a·rw | rw | Δ macro-F1 fora da fonte: conjunto − só os rótulos | -0.002 | -0.024 | 0.020 | -0.024 | 0.020 | 0.001 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | refutada | compatível com igualdade |
| H9a·poe | poe | Δ macro-F1 fora da fonte: conjunto − só os rótulos | 0.001 | -0.026 | 0.024 | -0.026 | 0.024 | 0.001 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | refutada | compatível com igualdade |
| H9b·rw | rw | Δ macro-F1 fora da fonte: conjunto − detector com o limiar ajustado | 0.048 | 0.012 | 0.081 | 0.014 | 0.076 | 0.005 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | suportada | positivo |
| H9b·poe | poe | Δ macro-F1 fora da fonte: conjunto − detector com o limiar ajustado | 0.041 | 0.003 | 0.072 | 0.005 | 0.068 | 0.005 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | suportada | positivo |
| H9c·rw | rw | Δ macro-F1 fora da fonte: conjunto com o detector mitigado − conjunto com o ERM | 0.000 | -0.019 | 0.018 | -0.019 | 0.018 | 0.001 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | refutada | compatível com igualdade |
| H9c·poe | poe | Δ macro-F1 fora da fonte: conjunto com o detector mitigado − conjunto com o ERM | 0.003 | -0.018 | 0.021 | -0.018 | 0.021 | 0.001 | 0.988 | >= 0.03 e IC inf > 0; refutação se IC sup < 0.03 | refutada | compatível com igualdade |


## Uso conjunto (H9a e H9b)

| metodo | H9a | H9b | H9c | uso_conjunto |
|---|---|---|---|---|
| rw | refutada (compatível com igualdade) | suportada (positivo) | refutada (compatível com igualdade) | refutada |
| poe | refutada (compatível com igualdade) | suportada (positivo) | refutada (compatível com igualdade) | refutada |


## N1 — controle negativo: escore do detector embaralhado − só os rótulos

| medida | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|
| macro-F1 | -0.007 | -0.027 | 0.001 | 0.000 | compatível com igualdade |
| AUROC | -0.012 | -0.049 | 0.000 | 0.000 | compatível com igualdade |


## Sensibilidades (S1–S5)

| sensibilidade | hipotese | estimativa | ic_low | ic_high | decisao | direcao |
|---|---|---|---|---|---|---|
| S1: ERM só com as sementes r1 e r2 | H9c·rw | 0.001 | -0.020 | 0.020 | refutada | compatível com igualdade |
| S1: ERM só com as sementes r1 e r2 | H9c·poe | 0.003 | -0.020 | 0.023 | refutada | compatível com igualdade |
| S2: soma simples dos dois escores (nada aprendido) | H9a·rw | 0.008 | -0.009 | 0.027 | refutada | compatível com igualdade |
| S2: soma simples dos dois escores (nada aprendido) | H9a·poe | 0.010 | -0.004 | 0.031 | inconclusiva | compatível com igualdade |
| S2: soma simples dos dois escores (nada aprendido) | H9b·rw | 0.057 | 0.031 | 0.081 | suportada | positivo |
| S2: soma simples dos dois escores (nada aprendido) | H9b·poe | 0.051 | 0.025 | 0.073 | suportada | positivo |
| S2: soma simples dos dois escores (nada aprendido) | H9c·rw | 0.010 | 0.001 | 0.020 | refutada | positivo |
| S2: soma simples dos dois escores (nada aprendido) | H9c·poe | 0.013 | 0.002 | 0.024 | refutada | positivo |
| S3: sem a fonte covid19br | H9a·rw | -0.004 | -0.031 | 0.018 | refutada | compatível com igualdade |
| S3: sem a fonte covid19br | H9a·poe | -0.002 | -0.032 | 0.024 | refutada | compatível com igualdade |
| S3: sem a fonte covid19br | H9b·rw | 0.045 | 0.004 | 0.083 | suportada | positivo |
| S3: sem a fonte covid19br | H9b·poe | 0.044 | -0.000 | 0.081 | inconclusiva | compatível com igualdade |
| S3: sem a fonte covid19br | H9c·rw | 0.000 | -0.022 | 0.021 | refutada | compatível com igualdade |
| S3: sem a fonte covid19br | H9c·poe | 0.003 | -0.022 | 0.025 | refutada | compatível com igualdade |
| S3: sem a fonte fakebr | H9a·rw | -0.001 | -0.029 | 0.025 | refutada | compatível com igualdade |
| S3: sem a fonte fakebr | H9a·poe | 0.002 | -0.030 | 0.030 | refutada | compatível com igualdade |
| S3: sem a fonte fakebr | H9b·rw | 0.032 | -0.010 | 0.068 | inconclusiva | compatível com igualdade |
| S3: sem a fonte fakebr | H9b·poe | 0.022 | -0.022 | 0.057 | inconclusiva | compatível com igualdade |
| S3: sem a fonte fakebr | H9c·rw | 0.000 | -0.023 | 0.021 | refutada | compatível com igualdade |
| S3: sem a fonte fakebr | H9c·poe | 0.004 | -0.021 | 0.026 | refutada | compatível com igualdade |
| S3: sem a fonte fakewhatsapp_br | H9a·rw | -0.005 | -0.033 | 0.015 | refutada | compatível com igualdade |
| S3: sem a fonte fakewhatsapp_br | H9a·poe | -0.004 | -0.035 | 0.018 | refutada | compatível com igualdade |
| S3: sem a fonte fakewhatsapp_br | H9b·rw | 0.059 | 0.015 | 0.097 | suportada | positivo |
| S3: sem a fonte fakewhatsapp_br | H9b·poe | 0.054 | 0.010 | 0.090 | suportada | positivo |
| S3: sem a fonte fakewhatsapp_br | H9c·rw | -0.000 | -0.024 | 0.020 | refutada | compatível com igualdade |
| S3: sem a fonte fakewhatsapp_br | H9c·poe | 0.001 | -0.023 | 0.023 | refutada | compatível com igualdade |
| S3: sem a fonte llm4br300 | H9a·rw | -0.002 | -0.030 | 0.023 | refutada | compatível com igualdade |
| S3: sem a fonte llm4br300 | H9a·poe | 0.002 | -0.031 | 0.029 | refutada | compatível com igualdade |
| S3: sem a fonte llm4br300 | H9b·rw | 0.055 | 0.015 | 0.090 | suportada | positivo |
| S3: sem a fonte llm4br300 | H9b·poe | 0.047 | 0.005 | 0.081 | suportada | positivo |
| S3: sem a fonte llm4br300 | H9c·rw | 0.000 | -0.022 | 0.021 | refutada | compatível com igualdade |
| S3: sem a fonte llm4br300 | H9c·poe | 0.004 | -0.022 | 0.025 | refutada | compatível com igualdade |
| S3: sem a fonte selau_pfn | H9a·rw | 0.004 | -0.016 | 0.026 | refutada | compatível com igualdade |
| S3: sem a fonte selau_pfn | H9a·poe | 0.008 | -0.013 | 0.034 | inconclusiva | compatível com igualdade |
| S3: sem a fonte selau_pfn | H9b·rw | 0.048 | 0.008 | 0.083 | suportada | positivo |
| S3: sem a fonte selau_pfn | H9b·poe | 0.039 | -0.001 | 0.071 | inconclusiva | compatível com igualdade |
| S3: sem a fonte selau_pfn | H9c·rw | 0.000 | -0.015 | 0.013 | refutada | compatível com igualdade |
| S3: sem a fonte selau_pfn | H9c·poe | 0.004 | -0.012 | 0.020 | refutada | compatível com igualdade |
| S4: TF-IDF no lugar do embedding | H9a·rw | 0.011 | -0.017 | 0.035 | inconclusiva | compatível com igualdade |
| S4: TF-IDF no lugar do embedding | H9a·poe | 0.016 | -0.011 | 0.041 | inconclusiva | compatível com igualdade |
| S4: TF-IDF no lugar do embedding | H9b·rw | 0.013 | -0.010 | 0.033 | inconclusiva | compatível com igualdade |
| S4: TF-IDF no lugar do embedding | H9b·poe | 0.009 | -0.017 | 0.025 | refutada | compatível com igualdade |
| S4: TF-IDF no lugar do embedding | H9c·rw | 0.013 | -0.005 | 0.032 | inconclusiva | compatível com igualdade |
| S4: TF-IDF no lugar do embedding | H9c·poe | 0.018 | -0.000 | 0.037 | inconclusiva | compatível com igualdade |
| S5: avaliação sem quase-duplicatas dos rotulados | H9a·rw | -0.001 | -0.024 | 0.021 | refutada | compatível com igualdade |
| S5: avaliação sem quase-duplicatas dos rotulados | H9a·poe | 0.001 | -0.025 | 0.024 | refutada | compatível com igualdade |
| S5: avaliação sem quase-duplicatas dos rotulados | H9b·rw | 0.047 | 0.013 | 0.079 | suportada | positivo |
| S5: avaliação sem quase-duplicatas dos rotulados | H9b·poe | 0.040 | 0.003 | 0.072 | suportada | positivo |
| S5: avaliação sem quase-duplicatas dos rotulados | H9c·rw | 0.000 | -0.019 | 0.018 | refutada | compatível com igualdade |
| S5: avaliação sem quase-duplicatas dos rotulados | H9c·poe | 0.003 | -0.018 | 0.022 | refutada | compatível com igualdade |


## R1 — orçamento de rótulos: níveis

| k | receita | detector | estimativa | ic_low | ic_high | dp_semente |
|---|---|---|---|---|---|---|
| 10 | só os rótulos | — | 0.658 | 0.598 | 0.711 | 0.000 |
| 10 | detector, limiar ajustado | erm | 0.664 | 0.619 | 0.690 | 0.003 |
| 10 | conjunto | erm | 0.664 | 0.601 | 0.715 | 0.001 |
| 10 | detector, limiar ajustado | rw | 0.680 | 0.635 | 0.712 | 0.005 |
| 10 | conjunto | rw | 0.671 | 0.604 | 0.720 | 0.002 |
| 10 | detector, limiar ajustado | poe | 0.689 | 0.641 | 0.720 | 0.005 |
| 10 | conjunto | poe | 0.676 | 0.610 | 0.728 | 0.002 |
| 20 | só os rótulos | — | 0.701 | 0.649 | 0.740 | 0.000 |
| 20 | detector, limiar ajustado | erm | 0.673 | 0.641 | 0.693 | 0.003 |
| 20 | conjunto | erm | 0.702 | 0.653 | 0.740 | 0.000 |
| 20 | detector, limiar ajustado | rw | 0.691 | 0.657 | 0.715 | 0.005 |
| 20 | conjunto | rw | 0.704 | 0.656 | 0.741 | 0.001 |
| 20 | detector, limiar ajustado | poe | 0.700 | 0.664 | 0.722 | 0.005 |
| 20 | conjunto | poe | 0.709 | 0.659 | 0.747 | 0.001 |
| 50 | só os rótulos | — | 0.749 | 0.715 | 0.774 | 0.000 |
| 50 | detector, limiar ajustado | erm | 0.682 | 0.662 | 0.695 | 0.003 |
| 50 | conjunto | erm | 0.748 | 0.712 | 0.773 | 0.000 |
| 50 | detector, limiar ajustado | rw | 0.700 | 0.676 | 0.718 | 0.005 |
| 50 | conjunto | rw | 0.748 | 0.713 | 0.774 | 0.001 |
| 50 | detector, limiar ajustado | poe | 0.709 | 0.685 | 0.728 | 0.005 |
| 50 | conjunto | poe | 0.751 | 0.715 | 0.777 | 0.001 |
| 100 | só os rótulos | — | 0.777 | 0.750 | 0.795 | 0.000 |
| 100 | detector, limiar ajustado | erm | 0.686 | 0.671 | 0.698 | 0.003 |
| 100 | conjunto | erm | 0.776 | 0.746 | 0.795 | 0.000 |
| 100 | detector, limiar ajustado | rw | 0.704 | 0.684 | 0.720 | 0.006 |
| 100 | conjunto | rw | 0.776 | 0.746 | 0.796 | 0.001 |
| 100 | detector, limiar ajustado | poe | 0.713 | 0.694 | 0.730 | 0.006 |
| 100 | conjunto | poe | 0.777 | 0.747 | 0.797 | 0.001 |


## R1 — orçamento de rótulos: contrastes

| k | contraste | detector | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|
| 10 | conjunto − só os rótulos | rw | 0.012 | -0.025 | 0.050 | 0.002 | compatível com igualdade |
| 10 | conjunto − só os rótulos | poe | 0.018 | -0.020 | 0.057 | 0.002 | compatível com igualdade |
| 10 | conjunto − só os rótulos | erm | 0.006 | -0.027 | 0.037 | 0.001 | compatível com igualdade |
| 10 | conjunto − detector com o limiar ajustado | rw | -0.010 | -0.060 | 0.024 | 0.003 | compatível com igualdade |
| 10 | conjunto − detector com o limiar ajustado | poe | -0.013 | -0.061 | 0.023 | 0.003 | compatível com igualdade |
| 10 | conjunto − detector com o limiar ajustado | erm | 0.000 | -0.046 | 0.035 | 0.002 | compatível com igualdade |
| 10 | conjunto com o detector mitigado − conjunto com o ERM | rw | 0.007 | -0.015 | 0.033 | 0.002 | compatível com igualdade |
| 10 | conjunto com o detector mitigado − conjunto com o ERM | poe | 0.012 | -0.010 | 0.041 | 0.002 | compatível com igualdade |
| 20 | conjunto − só os rótulos | rw | 0.003 | -0.024 | 0.030 | 0.001 | compatível com igualdade |
| 20 | conjunto − só os rótulos | poe | 0.008 | -0.021 | 0.038 | 0.001 | compatível com igualdade |
| 20 | conjunto − só os rótulos | erm | 0.001 | -0.025 | 0.025 | 0.000 | compatível com igualdade |
| 20 | conjunto − detector com o limiar ajustado | rw | 0.013 | -0.019 | 0.044 | 0.005 | compatível com igualdade |
| 20 | conjunto − detector com o limiar ajustado | poe | 0.009 | -0.027 | 0.039 | 0.005 | compatível com igualdade |
| 20 | conjunto − detector com o limiar ajustado | erm | 0.029 | -0.006 | 0.058 | 0.003 | compatível com igualdade |
| 20 | conjunto com o detector mitigado − conjunto com o ERM | rw | 0.002 | -0.015 | 0.021 | 0.001 | compatível com igualdade |
| 20 | conjunto com o detector mitigado − conjunto com o ERM | poe | 0.007 | -0.012 | 0.026 | 0.001 | compatível com igualdade |
| 50 | conjunto − só os rótulos | rw | -0.002 | -0.021 | 0.014 | 0.001 | compatível com igualdade |
| 50 | conjunto − só os rótulos | poe | 0.001 | -0.020 | 0.018 | 0.001 | compatível com igualdade |
| 50 | conjunto − só os rótulos | erm | -0.002 | -0.021 | 0.011 | 0.000 | compatível com igualdade |
| 50 | conjunto − detector com o limiar ajustado | rw | 0.048 | 0.018 | 0.074 | 0.005 | positivo |
| 50 | conjunto − detector com o limiar ajustado | poe | 0.041 | 0.012 | 0.066 | 0.005 | positivo |
| 50 | conjunto − detector com o limiar ajustado | erm | 0.066 | 0.037 | 0.088 | 0.003 | positivo |
| 50 | conjunto com o detector mitigado − conjunto com o ERM | rw | 0.000 | -0.013 | 0.012 | 0.001 | compatível com igualdade |
| 50 | conjunto com o detector mitigado − conjunto com o ERM | poe | 0.003 | -0.011 | 0.015 | 0.001 | compatível com igualdade |
| 100 | conjunto − só os rótulos | rw | -0.002 | -0.018 | 0.012 | 0.001 | compatível com igualdade |
| 100 | conjunto − só os rótulos | poe | 0.000 | -0.017 | 0.013 | 0.001 | compatível com igualdade |
| 100 | conjunto − só os rótulos | erm | -0.001 | -0.018 | 0.009 | 0.000 | compatível com igualdade |
| 100 | conjunto − detector com o limiar ajustado | rw | 0.072 | 0.044 | 0.093 | 0.006 | positivo |
| 100 | conjunto − detector com o limiar ajustado | poe | 0.064 | 0.035 | 0.085 | 0.006 | positivo |
| 100 | conjunto − detector com o limiar ajustado | erm | 0.090 | 0.064 | 0.108 | 0.003 | positivo |
| 100 | conjunto com o detector mitigado − conjunto com o ERM | rw | -0.000 | -0.011 | 0.008 | 0.001 | compatível com igualdade |
| 100 | conjunto com o detector mitigado − conjunto com o ERM | poe | 0.001 | -0.009 | 0.010 | 0.001 | compatível com igualdade |


## R2 — quanto o conjunto usa o detector

| fonte | k | detector | frac_ignora_detector | fracao_variancia_do_detector | rho_mediano | alpha_mediano | frac_uma_classe |
|---|---|---|---|---|---|---|---|
| covid19br | 10 | erm | 0.364 | 0.467 | 0.100 | 0.316 | 0.009 |
| covid19br | 10 | poe | 0.308 | 0.526 | 1.000 | 1.000 | 0.009 |
| covid19br | 10 | rw | 0.352 | 0.482 | 1.000 | 0.316 | 0.009 |
| covid19br | 20 | erm | 0.286 | 0.416 | 0.100 | 0.316 | 0.000 |
| covid19br | 20 | poe | 0.219 | 0.514 | 1.000 | 1.000 | 0.000 |
| covid19br | 20 | rw | 0.280 | 0.440 | 1.000 | 0.316 | 0.000 |
| covid19br | 50 | erm | 0.248 | 0.237 | 0.100 | 1.000 | 0.000 |
| covid19br | 50 | placebo | 0.733 | 0.025 | 0.000 | 0.316 | 0.000 |
| covid19br | 50 | poe | 0.176 | 0.345 | 0.100 | 1.000 | 0.000 |
| covid19br | 50 | rw | 0.238 | 0.262 | 0.100 | 1.000 | 0.000 |
| covid19br | 100 | erm | 0.160 | 0.161 | 0.100 | 1.000 | 0.000 |
| covid19br | 100 | poe | 0.082 | 0.258 | 0.100 | 1.000 | 0.000 |
| covid19br | 100 | rw | 0.138 | 0.190 | 0.100 | 1.000 | 0.000 |
| fakebr | 10 | erm | 0.431 | 0.405 | 0.100 | 0.003 | 0.000 |
| fakebr | 10 | poe | 0.266 | 0.580 | 1.000 | 0.316 | 0.000 |
| fakebr | 10 | rw | 0.269 | 0.581 | 1.000 | 0.316 | 0.000 |
| fakebr | 20 | erm | 0.490 | 0.201 | 0.010 | 0.001 | 0.000 |
| fakebr | 20 | poe | 0.246 | 0.389 | 0.100 | 0.001 | 0.000 |
| fakebr | 20 | rw | 0.272 | 0.377 | 0.100 | 0.001 | 0.000 |
| fakebr | 50 | erm | 0.630 | 0.034 | 0.000 | 0.100 | 0.000 |
| fakebr | 50 | placebo | 0.711 | 0.009 | 0.000 | 0.100 | 0.000 |
| fakebr | 50 | poe | 0.414 | 0.096 | 0.010 | 0.100 | 0.000 |
| fakebr | 50 | rw | 0.456 | 0.087 | 0.010 | 0.100 | 0.000 |
| fakebr | 100 | erm | 0.671 | 0.010 | 0.000 | 0.316 | 0.000 |
| fakebr | 100 | poe | 0.438 | 0.030 | 0.010 | 0.316 | 0.000 |
| fakebr | 100 | rw | 0.499 | 0.027 | 0.010 | 0.316 | 0.000 |
| fakewhatsapp_br | 10 | erm | 0.444 | 0.441 | 0.100 | 2.081 | 0.002 |
| fakewhatsapp_br | 10 | poe | 0.409 | 0.474 | 0.550 | 3.162 | 0.002 |
| fakewhatsapp_br | 10 | rw | 0.434 | 0.451 | 0.100 | 3.162 | 0.002 |
| fakewhatsapp_br | 20 | erm | 0.420 | 0.406 | 0.100 | 3.162 | 0.000 |
| fakewhatsapp_br | 20 | poe | 0.345 | 0.479 | 1.000 | 3.162 | 0.000 |
| fakewhatsapp_br | 20 | rw | 0.394 | 0.431 | 0.100 | 3.162 | 0.000 |
| fakewhatsapp_br | 50 | erm | 0.305 | 0.358 | 0.100 | 1.000 | 0.000 |
| fakewhatsapp_br | 50 | placebo | 0.642 | 0.104 | 0.000 | 1.000 | 0.000 |
| fakewhatsapp_br | 50 | poe | 0.223 | 0.449 | 0.100 | 2.081 | 0.000 |
| fakewhatsapp_br | 50 | rw | 0.301 | 0.378 | 0.100 | 1.000 | 0.000 |
| fakewhatsapp_br | 100 | erm | 0.220 | 0.239 | 0.100 | 1.000 | 0.000 |
| fakewhatsapp_br | 100 | poe | 0.162 | 0.324 | 0.100 | 1.000 | 0.000 |
| fakewhatsapp_br | 100 | rw | 0.220 | 0.244 | 0.100 | 1.000 | 0.000 |
| llm4br300 | 10 | erm | 0.061 | 0.697 | 1.000 | 0.001 | 0.000 |
| llm4br300 | 10 | poe | 0.055 | 0.715 | 1.000 | 0.001 | 0.000 |
| llm4br300 | 10 | rw | 0.059 | 0.737 | 1.000 | 0.001 | 0.000 |
| llm4br300 | 20 | erm | 0.060 | 0.465 | 1.000 | 0.010 | 0.000 |
| llm4br300 | 20 | poe | 0.060 | 0.479 | 0.100 | 0.010 | 0.000 |
| llm4br300 | 20 | rw | 0.054 | 0.501 | 0.100 | 0.010 | 0.000 |
| llm4br300 | 50 | erm | 0.070 | 0.245 | 0.100 | 0.316 | 0.000 |
| llm4br300 | 50 | placebo | 0.725 | 0.001 | 0.000 | 0.100 | 0.000 |
| llm4br300 | 50 | poe | 0.042 | 0.216 | 0.100 | 0.316 | 0.000 |
| llm4br300 | 50 | rw | 0.040 | 0.243 | 0.100 | 0.316 | 0.000 |
| llm4br300 | 100 | erm | 0.029 | 0.184 | 0.100 | 1.000 | 0.000 |
| llm4br300 | 100 | poe | 0.011 | 0.158 | 0.100 | 1.000 | 0.000 |
| llm4br300 | 100 | rw | 0.007 | 0.174 | 0.100 | 1.000 | 0.000 |
| selau_pfn | 10 | erm | 0.636 | 0.194 | 0.000 | 0.001 | 0.283 |
| selau_pfn | 10 | poe | 0.637 | 0.196 | 0.000 | 0.001 | 0.283 |
| selau_pfn | 10 | rw | 0.633 | 0.204 | 0.000 | 0.001 | 0.283 |
| selau_pfn | 20 | erm | 0.576 | 0.291 | 0.000 | 10.000 | 0.085 |
| selau_pfn | 20 | poe | 0.534 | 0.347 | 0.000 | 10.000 | 0.085 |
| selau_pfn | 20 | rw | 0.528 | 0.360 | 0.000 | 10.000 | 0.085 |
| selau_pfn | 50 | erm | 0.472 | 0.384 | 0.100 | 10.000 | 0.003 |
| selau_pfn | 50 | placebo | 0.633 | 0.250 | 0.000 | 10.000 | 0.003 |
| selau_pfn | 50 | poe | 0.373 | 0.473 | 1.000 | 10.000 | 0.003 |
| selau_pfn | 50 | rw | 0.363 | 0.491 | 1.000 | 10.000 | 0.003 |
| selau_pfn | 100 | erm | 0.422 | 0.311 | 0.100 | 10.000 | 0.000 |
| selau_pfn | 100 | poe | 0.310 | 0.417 | 1.000 | 10.000 | 0.000 |
| selau_pfn | 100 | rw | 0.289 | 0.442 | 1.000 | 10.000 | 0.000 |


## R3 — por fonte

| fonte | metodo | contraste | conjunto | so_rotulos | detector_limiar | conjunto_erm | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|---|---|---|---|---|
| covid19br | rw | conjunto − só os rótulos | 0.734 | 0.725 | 0.674 | 0.734 | 0.009 | -0.024 | 0.049 | 0.001 | compatível com igualdade |
| covid19br | rw | conjunto − detector com o limiar ajustado | 0.734 | 0.725 | 0.674 | 0.734 | 0.059 | -0.001 | 0.107 | 0.002 | compatível com igualdade |
| covid19br | rw | conjunto com o detector mitigado − conjunto com o ERM | 0.734 | 0.725 | 0.674 | 0.734 | -0.000 | -0.022 | 0.022 | 0.001 | compatível com igualdade |
| covid19br | poe | conjunto − só os rótulos | 0.738 | 0.725 | 0.707 | 0.734 | 0.013 | -0.024 | 0.057 | 0.001 | compatível com igualdade |
| covid19br | poe | conjunto − detector com o limiar ajustado | 0.738 | 0.725 | 0.707 | 0.734 | 0.031 | -0.027 | 0.072 | 0.002 | compatível com igualdade |
| covid19br | poe | conjunto com o detector mitigado − conjunto com o ERM | 0.738 | 0.725 | 0.707 | 0.734 | 0.004 | -0.018 | 0.032 | 0.001 | compatível com igualdade |
| fakebr | rw | conjunto − só os rótulos | 0.856 | 0.859 | 0.745 | 0.856 | -0.003 | -0.034 | 0.007 | 0.000 | compatível com igualdade |
| fakebr | rw | conjunto − detector com o limiar ajustado | 0.856 | 0.859 | 0.745 | 0.856 | 0.111 | 0.050 | 0.167 | 0.019 | positivo |
| fakebr | rw | conjunto com o detector mitigado − conjunto com o ERM | 0.856 | 0.859 | 0.745 | 0.856 | 0.000 | -0.020 | 0.014 | 0.000 | compatível com igualdade |
| fakebr | poe | conjunto − só os rótulos | 0.856 | 0.859 | 0.739 | 0.856 | -0.003 | -0.033 | 0.008 | 0.000 | compatível com igualdade |
| fakebr | poe | conjunto − detector com o limiar ajustado | 0.856 | 0.859 | 0.739 | 0.856 | 0.117 | 0.055 | 0.173 | 0.019 | positivo |
| fakebr | poe | conjunto com o detector mitigado − conjunto com o ERM | 0.856 | 0.859 | 0.739 | 0.856 | 0.000 | -0.021 | 0.015 | 0.000 | compatível com igualdade |
| fakewhatsapp_br | rw | conjunto − só os rótulos | 0.643 | 0.630 | 0.639 | 0.641 | 0.014 | -0.013 | 0.058 | 0.002 | compatível com igualdade |
| fakewhatsapp_br | rw | conjunto − detector com o limiar ajustado | 0.643 | 0.630 | 0.639 | 0.641 | 0.004 | -0.059 | 0.047 | 0.008 | compatível com igualdade |
| fakewhatsapp_br | rw | conjunto com o detector mitigado − conjunto com o ERM | 0.643 | 0.630 | 0.639 | 0.641 | 0.002 | -0.020 | 0.024 | 0.002 | compatível com igualdade |
| fakewhatsapp_br | poe | conjunto − só os rótulos | 0.652 | 0.630 | 0.662 | 0.641 | 0.023 | -0.004 | 0.078 | 0.002 | compatível com igualdade |
| fakewhatsapp_br | poe | conjunto − detector com o limiar ajustado | 0.652 | 0.630 | 0.662 | 0.641 | -0.009 | -0.077 | 0.028 | 0.008 | compatível com igualdade |
| fakewhatsapp_br | poe | conjunto com o detector mitigado − conjunto com o ERM | 0.652 | 0.630 | 0.662 | 0.641 | 0.011 | -0.014 | 0.041 | 0.002 | compatível com igualdade |
| llm4br300 | rw | conjunto − só os rótulos | 0.940 | 0.941 | 0.922 | 0.941 | -0.001 | -0.033 | 0.020 | 0.000 | compatível com igualdade |
| llm4br300 | rw | conjunto − detector com o limiar ajustado | 0.940 | 0.941 | 0.922 | 0.941 | 0.018 | -0.050 | 0.077 | 0.016 | compatível com igualdade |
| llm4br300 | rw | conjunto com o detector mitigado − conjunto com o ERM | 0.940 | 0.941 | 0.922 | 0.941 | -0.000 | -0.024 | 0.016 | 0.000 | compatível com igualdade |
| llm4br300 | poe | conjunto − só os rótulos | 0.940 | 0.941 | 0.924 | 0.941 | -0.001 | -0.028 | 0.019 | 0.000 | compatível com igualdade |
| llm4br300 | poe | conjunto − detector com o limiar ajustado | 0.940 | 0.941 | 0.924 | 0.941 | 0.016 | -0.050 | 0.074 | 0.016 | compatível com igualdade |
| llm4br300 | poe | conjunto com o detector mitigado − conjunto com o ERM | 0.940 | 0.941 | 0.924 | 0.941 | -0.000 | -0.022 | 0.017 | 0.000 | compatível com igualdade |
| selau_pfn | rw | conjunto − só os rótulos | 0.566 | 0.592 | 0.519 | 0.566 | -0.026 | -0.102 | 0.008 | 0.001 | compatível com igualdade |
| selau_pfn | rw | conjunto − detector com o limiar ajustado | 0.566 | 0.592 | 0.519 | 0.566 | 0.047 | -0.004 | 0.108 | 0.003 | compatível com igualdade |
| selau_pfn | rw | conjunto com o detector mitigado − conjunto com o ERM | 0.566 | 0.592 | 0.519 | 0.566 | 0.000 | -0.060 | 0.047 | 0.002 | compatível com igualdade |
| selau_pfn | poe | conjunto − só os rótulos | 0.566 | 0.592 | 0.515 | 0.566 | -0.026 | -0.104 | 0.007 | 0.001 | compatível com igualdade |
| selau_pfn | poe | conjunto − detector com o limiar ajustado | 0.566 | 0.592 | 0.515 | 0.566 | 0.051 | -0.004 | 0.112 | 0.003 | compatível com igualdade |
| selau_pfn | poe | conjunto com o detector mitigado − conjunto com o ERM | 0.566 | 0.592 | 0.515 | 0.566 | 0.000 | -0.059 | 0.048 | 0.002 | compatível com igualdade |


## R4 — ranqueamento (AUROC)

| medida | detector | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|
| nível: só os rótulos | — | 0.826 | 0.790 | 0.850 | 0.000 |  |
| nível: detector | erm | 0.753 | 0.743 | 0.763 | 0.004 |  |
| nível: conjunto | erm | 0.826 | 0.792 | 0.852 | 0.000 |  |
| nível: detector | rw | 0.779 | 0.765 | 0.793 | 0.006 |  |
| nível: conjunto | rw | 0.829 | 0.796 | 0.853 | 0.001 |  |
| nível: detector | poe | 0.788 | 0.773 | 0.801 | 0.006 |  |
| nível: conjunto | poe | 0.832 | 0.798 | 0.856 | 0.001 |  |
| Δ conjunto − só os rótulos | rw | 0.003 | -0.019 | 0.024 | 0.001 | compatível com igualdade |
| Δ conjunto − só os rótulos | poe | 0.006 | -0.020 | 0.027 | 0.001 | compatível com igualdade |
| Δ conjunto − detector com o limiar ajustado | rw | 0.050 | 0.015 | 0.080 | 0.006 | positivo |
| Δ conjunto − detector com o limiar ajustado | poe | 0.044 | 0.008 | 0.072 | 0.006 | positivo |
| Δ conjunto com o detector mitigado − conjunto com o ERM | rw | 0.003 | -0.012 | 0.017 | 0.001 | compatível com igualdade |
| Δ conjunto com o detector mitigado − conjunto com o ERM | poe | 0.005 | -0.010 | 0.020 | 0.001 | compatível com igualdade |


## R5 — fração da queda recuperada

| receita | macro_f1 | fracao_recuperada | ic_low | ic_high |
|---|---|---|---|---|
| só os rótulos | 0.749 | 0.710 | 0.563 | 0.816 |
| ERM, limiar ajustado | 0.682 | 0.416 | 0.336 | 0.464 |
| conjunto com o ERM | 0.748 | 0.702 | 0.548 | 0.817 |
| reponderação, limiar ajustado | 0.700 | 0.495 | 0.401 | 0.552 |
| conjunto com reponderação | 0.748 | 0.703 | 0.550 | 0.821 |
| PoE, limiar ajustado | 0.709 | 0.535 | 0.444 | 0.596 |
| conjunto com PoE | 0.751 | 0.715 | 0.556 | 0.835 |


## R6 — risco de um único sorteio

| fonte | k | metodo | media | p05 | p95 | frac_abaixo_so_rotulos | frac_abaixo_detector | p05_vs_melhor_dos_dois |
|---|---|---|---|---|---|---|---|---|
| covid19br | 10 | rw | 0.646 | 0.518 | 0.729 | 0.082 | 0.428 | -0.129 |
| covid19br | 10 | poe | 0.660 | 0.532 | 0.737 | 0.042 | 0.463 | -0.152 |
| covid19br | 20 | rw | 0.685 | 0.608 | 0.746 | 0.138 | 0.240 | -0.055 |
| covid19br | 20 | poe | 0.696 | 0.616 | 0.751 | 0.076 | 0.344 | -0.073 |
| covid19br | 50 | rw | 0.734 | 0.682 | 0.771 | 0.129 | 0.027 | -0.013 |
| covid19br | 50 | poe | 0.738 | 0.691 | 0.774 | 0.100 | 0.082 | -0.020 |
| covid19br | 100 | rw | 0.761 | 0.734 | 0.783 | 0.141 | 0.001 | -0.006 |
| covid19br | 100 | poe | 0.764 | 0.736 | 0.786 | 0.122 | 0.006 | -0.007 |
| fakebr | 10 | rw | 0.720 | 0.608 | 0.786 | 0.218 | 0.328 | -0.088 |
| fakebr | 10 | poe | 0.719 | 0.610 | 0.788 | 0.220 | 0.277 | -0.085 |
| fakebr | 20 | rw | 0.775 | 0.697 | 0.838 | 0.351 | 0.073 | -0.062 |
| fakebr | 20 | poe | 0.775 | 0.703 | 0.838 | 0.345 | 0.052 | -0.063 |
| fakebr | 50 | rw | 0.856 | 0.807 | 0.895 | 0.311 | 0.001 | -0.022 |
| fakebr | 50 | poe | 0.856 | 0.806 | 0.896 | 0.312 | 0.000 | -0.024 |
| fakebr | 100 | rw | 0.899 | 0.869 | 0.923 | 0.312 | 0.000 | -0.010 |
| fakebr | 100 | poe | 0.899 | 0.869 | 0.923 | 0.313 | 0.000 | -0.009 |
| fakewhatsapp_br | 10 | rw | 0.581 | 0.450 | 0.647 | 0.042 | 0.716 | -0.166 |
| fakewhatsapp_br | 10 | poe | 0.594 | 0.457 | 0.666 | 0.021 | 0.811 | -0.175 |
| fakewhatsapp_br | 20 | rw | 0.604 | 0.512 | 0.653 | 0.052 | 0.614 | -0.121 |
| fakewhatsapp_br | 20 | poe | 0.617 | 0.519 | 0.667 | 0.021 | 0.735 | -0.134 |
| fakewhatsapp_br | 50 | rw | 0.643 | 0.600 | 0.673 | 0.075 | 0.308 | -0.039 |
| fakewhatsapp_br | 50 | poe | 0.652 | 0.609 | 0.679 | 0.025 | 0.539 | -0.053 |
| fakewhatsapp_br | 100 | rw | 0.671 | 0.642 | 0.696 | 0.084 | 0.043 | -0.007 |
| fakewhatsapp_br | 100 | poe | 0.675 | 0.647 | 0.699 | 0.042 | 0.200 | -0.017 |
| llm4br300 | 10 | rw | 0.876 | 0.715 | 0.979 | 0.495 | 0.221 | -0.043 |
| llm4br300 | 10 | poe | 0.878 | 0.715 | 0.986 | 0.475 | 0.248 | -0.029 |
| llm4br300 | 20 | rw | 0.909 | 0.787 | 0.985 | 0.351 | 0.250 | -0.037 |
| llm4br300 | 20 | poe | 0.910 | 0.787 | 0.985 | 0.340 | 0.277 | -0.029 |
| llm4br300 | 50 | rw | 0.940 | 0.863 | 0.992 | 0.171 | 0.239 | -0.021 |
| llm4br300 | 50 | poe | 0.940 | 0.863 | 0.992 | 0.154 | 0.226 | -0.021 |
| llm4br300 | 100 | rw | 0.957 | 0.891 | 0.995 | 0.160 | 0.123 | -0.015 |
| llm4br300 | 100 | poe | 0.957 | 0.892 | 0.995 | 0.114 | 0.165 | -0.015 |
| selau_pfn | 10 | rw | 0.530 | 0.471 | 0.606 | 0.134 | 0.217 | -0.062 |
| selau_pfn | 10 | poe | 0.529 | 0.470 | 0.606 | 0.142 | 0.224 | -0.060 |
| selau_pfn | 20 | rw | 0.546 | 0.490 | 0.613 | 0.328 | 0.154 | -0.084 |
| selau_pfn | 20 | poe | 0.545 | 0.491 | 0.613 | 0.328 | 0.192 | -0.087 |
| selau_pfn | 50 | rw | 0.566 | 0.506 | 0.625 | 0.510 | 0.071 | -0.093 |
| selau_pfn | 50 | poe | 0.566 | 0.504 | 0.626 | 0.500 | 0.066 | -0.095 |
| selau_pfn | 100 | rw | 0.591 | 0.516 | 0.633 | 0.527 | 0.012 | -0.092 |
| selau_pfn | 100 | poe | 0.591 | 0.514 | 0.633 | 0.503 | 0.004 | -0.093 |


## R7 — adversário e Group DRO

| metodo | contraste | estimativa | ic_low | ic_high | dp_semente | leitura |
|---|---|---|---|---|---|---|
| adv | conjunto − só os rótulos | -0.003 | -0.021 | 0.011 | 0.001 | compatível com igualdade |
| dro | conjunto − só os rótulos | -0.002 | -0.024 | 0.013 | 0.001 | compatível com igualdade |
| adv | conjunto − detector com o limiar ajustado | 0.071 | 0.039 | 0.102 | 0.005 | positivo |
| dro | conjunto − detector com o limiar ajustado | 0.064 | 0.031 | 0.091 | 0.005 | positivo |
| adv | conjunto com o detector mitigado − conjunto com o ERM | -0.002 | -0.018 | 0.014 | 0.001 | compatível com igualdade |
| dro | conjunto com o detector mitigado − conjunto com o ERM | -0.000 | -0.015 | 0.015 | 0.001 | compatível com igualdade |


## Verificações

- V2 (reproduz o A6 sorteio a sorteio): {'ok': True, 'max_abs_diff': 0.0, 'n': 405000}
- N1 (controle negativo não positivo): True
