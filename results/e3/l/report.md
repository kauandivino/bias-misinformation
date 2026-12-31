# E3, parte L — efeito de cada artefato nos detectores lineares

Decisões e sensibilidades com IC de 99.375%; leituras com IC de 95%. macro-F1 por fonte, média das 5 fontes.


## Decisões (H4a–H4d)

| hipotese | artefato | queda_id | queda_id_ic | reducao_distancia | reducao_distancia_ic | trocas | trocas_ic | queda_especifica | queda_especifica_ic | reducao_especifica | reducao_especifica_ic | decisao | falta | p_queda | p_queda_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H4a·L | comprimento | 0.088 | [+0.075; +0.101] | 0.039 | [+0.028; +0.050] | 0.327 | [+0.315; +0.338] | -0.038 | [-0.049; -0.026] | -0.011 | [-0.022; -0.000] | refutada | specific: excluído; specific_gap: excluído | 0.001 | 0.002 |
| H4b·L | metatexto de checagem | -0.002 | [-0.006; +0.002] | -0.004 | [-0.008; +0.001] | 0.059 | [+0.050; +0.070] |  | não calculado |  | não calculado | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não calculado; specific_gap: não calculado | 0.130 | 0.260 |
| H4c·L | marcas de plataforma e veículo | 0.002 | [-0.003; +0.006] | -0.010 | [-0.016; -0.005] | 0.078 | [+0.071; +0.085] |  | não calculado |  | não calculado | refutada | delta_id: excluído; gap_reduction: excluído; flip: excluído; specific: não calculado; specific_gap: não calculado | 0.342 | 0.342 |
| H4d·L | entidades e datas | 0.013 | [+0.006; +0.020] | 0.004 | [-0.003; +0.012] | 0.115 | [+0.108; +0.123] |  | não calculado |  | não calculado | refutada | delta_id: excluído; gap_reduction: não demonstrado; specific: não calculado; specific_gap: não calculado | 0.001 | 0.002 |


## R2 — efeitos por artefato, média dos detectores

| detector | artefato | queda_id | queda_id_ic | queda_id_placebo | queda_id_placebo_ic | queda_especifica | queda_especifica_ic | queda_ood | queda_ood_ic | reducao_distancia | reducao_distancia_ic | reducao_distancia_placebo | reducao_distancia_placebo_ic | reducao_especifica | reducao_especifica_ic | trocas | trocas_ic | parte_da_distancia |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| média | comprimento | 0.088 | [+0.079; +0.097] | 0.126 | [+0.116; +0.136] | -0.038 | [-0.047; -0.030] | 0.049 | [+0.039; +0.059] | 0.039 | [+0.031; +0.047] | 0.050 | [+0.042; +0.058] | -0.011 | [-0.019; -0.003] | 0.327 | [+0.318; +0.335] | 0.263 |
| média | metatexto de checagem | -0.002 | [-0.005; +0.001] |  | não calculado |  | não calculado | 0.002 | [-0.001; +0.004] | -0.004 | [-0.007; -0.000] |  | não calculado |  | não calculado | 0.059 | [+0.052; +0.067] | -0.023 |
| média | marcas de plataforma e veículo | 0.002 | [-0.002; +0.005] |  | não calculado |  | não calculado | 0.012 | [+0.008; +0.016] | -0.010 | [-0.015; -0.006] |  | não calculado |  | não calculado | 0.078 | [+0.073; +0.083] | -0.079 |
| média | entidades e datas | 0.013 | [+0.008; +0.019] |  | não calculado |  | não calculado | 0.009 | [+0.004; +0.015] | 0.004 | [-0.001; +0.010] |  | não calculado |  | não calculado | 0.115 | [+0.110; +0.120] | 0.029 |
| média | os quatro juntos | 0.092 | [+0.083; +0.101] |  | não calculado |  | não calculado | 0.050 | [+0.041; +0.059] | 0.042 | [+0.034; +0.050] |  | não calculado |  | não calculado | 0.322 | [+0.313; +0.331] | 0.269 |


## R2 — as quatro células treino × teste

| detector | artefato | avaliacao | original>original | original>neutralizado | neutralizado>original | neutralizado>neutralizado |
|---|---|---|---|---|---|---|
| TF-IDF | comprimento | dentro da fonte | 0.765 | 0.578 | 0.669 | 0.674 |
| TF-IDF | comprimento | fora da fonte | 0.587 | 0.435 | 0.596 | 0.524 |
| TF-IDF | metatexto de checagem | dentro da fonte | 0.765 | 0.765 | 0.766 | 0.766 |
| TF-IDF | metatexto de checagem | fora da fonte | 0.587 | 0.586 | 0.583 | 0.583 |
| TF-IDF | marcas de plataforma e veículo | dentro da fonte | 0.765 | 0.760 | 0.763 | 0.763 |
| TF-IDF | marcas de plataforma e veículo | fora da fonte | 0.587 | 0.583 | 0.585 | 0.586 |
| TF-IDF | entidades e datas | dentro da fonte | 0.765 | 0.747 | 0.749 | 0.753 |
| TF-IDF | entidades e datas | fora da fonte | 0.587 | 0.577 | 0.583 | 0.578 |
| TF-IDF | os quatro juntos | dentro da fonte | 0.765 | 0.583 | 0.645 | 0.668 |
| TF-IDF | os quatro juntos | fora da fonte | 0.587 | 0.447 | 0.580 | 0.533 |
| BERTimbau congelado | comprimento | dentro da fonte | 0.741 | 0.568 | 0.559 | 0.656 |
| BERTimbau congelado | comprimento | fora da fonte | 0.606 | 0.498 | 0.578 | 0.571 |
| BERTimbau congelado | metatexto de checagem | dentro da fonte | 0.741 | 0.736 | 0.744 | 0.745 |
| BERTimbau congelado | metatexto de checagem | fora da fonte | 0.606 | 0.605 | 0.613 | 0.607 |
| BERTimbau congelado | marcas de plataforma e veículo | dentro da fonte | 0.741 | 0.743 | 0.741 | 0.740 |
| BERTimbau congelado | marcas de plataforma e veículo | fora da fonte | 0.606 | 0.591 | 0.592 | 0.583 |
| BERTimbau congelado | entidades e datas | dentro da fonte | 0.741 | 0.669 | 0.746 | 0.727 |
| BERTimbau congelado | entidades e datas | fora da fonte | 0.606 | 0.572 | 0.590 | 0.597 |
| BERTimbau congelado | os quatro juntos | dentro da fonte | 0.741 | 0.549 | 0.593 | 0.655 |
| BERTimbau congelado | os quatro juntos | fora da fonte | 0.606 | 0.489 | 0.570 | 0.559 |


## R2 — trocas de predição

| artefato | itens | trocas | trocas_ic | trocas_placebo | trocas_placebo_ic |
|---|---|---|---|---|---|
| comprimento | tocados | 0.327 | [+0.318; +0.335] | 0.317 | [+0.309; +0.326] |
| comprimento | todos | 0.287 | [+0.280; +0.295] | 0.314 | [+0.305; +0.323] |
| metatexto de checagem | tocados | 0.059 | [+0.052; +0.067] |  | não calculado |
| metatexto de checagem | todos | 0.010 | [+0.009; +0.011] |  | não calculado |
| marcas de plataforma e veículo | tocados | 0.078 | [+0.073; +0.083] |  | não calculado |
| marcas de plataforma e veículo | todos | 0.037 | [+0.035; +0.040] |  | não calculado |
| entidades e datas | tocados | 0.115 | [+0.110; +0.120] |  | não calculado |
| entidades e datas | todos | 0.103 | [+0.098; +0.108] |  | não calculado |
| os quatro juntos | tocados | 0.322 | [+0.313; +0.331] |  | não calculado |
| os quatro juntos | todos | 0.313 | [+0.304; +0.321] |  | não calculado |


## R3 — por detector

| detector | artefato | queda_id | queda_id_ic | queda_id_placebo | queda_id_placebo_ic | queda_especifica | queda_especifica_ic | queda_ood | queda_ood_ic | reducao_distancia | reducao_distancia_ic | reducao_distancia_placebo | reducao_distancia_placebo_ic | reducao_especifica | reducao_especifica_ic | trocas | trocas_ic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF | comprimento | 0.091 | [+0.079; +0.102] | 0.119 | [+0.106; +0.132] | -0.028 | [-0.039; -0.017] | 0.063 | [+0.050; +0.075] | 0.028 | [+0.016; +0.040] | 0.054 | [+0.042; +0.066] | -0.026 | [-0.039; -0.014] | 0.311 | [+0.300; +0.321] |
| TF-IDF | metatexto de checagem | -0.001 | [-0.003; +0.002] | 0.001 | [-0.001; +0.004] | -0.002 | [-0.005; +0.001] | 0.003 | [+0.000; +0.007] | -0.004 | [-0.008; -0.001] | 0.000 | [-0.003; +0.003] | -0.004 | [-0.008; -0.001] | 0.036 | [+0.027; +0.047] |
| TF-IDF | marcas de plataforma e veículo | 0.002 | [-0.001; +0.005] | -0.000 | [-0.002; +0.002] | 0.003 | [-0.001; +0.006] | 0.001 | [-0.004; +0.005] | 0.002 | [-0.003; +0.007] | -0.001 | [-0.003; +0.001] | 0.003 | [-0.002; +0.007] | 0.062 | [+0.056; +0.069] |
| TF-IDF | entidades e datas | 0.012 | [+0.007; +0.018] | 0.005 | [+0.001; +0.008] | 0.008 | [+0.002; +0.014] | 0.008 | [+0.002; +0.015] | 0.004 | [-0.003; +0.011] | 0.001 | [-0.004; +0.005] | 0.003 | [-0.003; +0.010] | 0.078 | [+0.073; +0.084] |
| TF-IDF | os quatro juntos | 0.098 | [+0.086; +0.109] |  | não calculado |  | não calculado | 0.053 | [+0.040; +0.066] | 0.044 | [+0.032; +0.057] |  | não calculado |  | não calculado | 0.300 | [+0.290; +0.310] |
| BERTimbau congelado | comprimento | 0.085 | [+0.073; +0.098] | 0.134 | [+0.120; +0.147] | -0.049 | [-0.061; -0.035] | 0.035 | [+0.023; +0.048] | 0.050 | [+0.040; +0.059] | 0.046 | [+0.035; +0.055] | 0.004 | [-0.006; +0.014] | 0.342 | [+0.330; +0.355] |
| BERTimbau congelado | metatexto de checagem | -0.003 | [-0.008; +0.001] |  | não calculado |  | não calculado | -0.000 | [-0.004; +0.004] | -0.003 | [-0.009; +0.002] |  | não calculado |  | não calculado | 0.082 | [+0.072; +0.094] |
| BERTimbau congelado | marcas de plataforma e veículo | 0.001 | [-0.005; +0.006] |  | não calculado |  | não calculado | 0.023 | [+0.018; +0.029] | -0.023 | [-0.029; -0.016] |  | não calculado |  | não calculado | 0.093 | [+0.086; +0.101] |
| BERTimbau congelado | entidades e datas | 0.015 | [+0.006; +0.023] |  | não calculado |  | não calculado | 0.010 | [+0.002; +0.018] | 0.005 | [-0.004; +0.013] |  | não calculado |  | não calculado | 0.151 | [+0.143; +0.160] |
| BERTimbau congelado | os quatro juntos | 0.087 | [+0.075; +0.098] |  | não calculado |  | não calculado | 0.047 | [+0.035; +0.059] | 0.039 | [+0.029; +0.049] |  | não calculado |  | não calculado | 0.344 | [+0.331; +0.356] |


## R4 — por fonte

| fonte | artefato | queda_id | queda_id_ic | queda_id_placebo | queda_id_placebo_ic | queda_especifica | queda_especifica_ic | queda_ood | queda_ood_ic | reducao_distancia | reducao_distancia_ic | reducao_distancia_placebo | reducao_distancia_placebo_ic | reducao_especifica | reducao_especifica_ic | trocas | trocas_ic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| covid19br | comprimento | 0.044 | [+0.028; +0.060] | 0.039 | [+0.020; +0.056] | 0.006 | [-0.010; +0.021] | -0.007 | [-0.024; +0.010] | 0.051 | [+0.034; +0.069] | 0.111 | [+0.093; +0.130] | -0.060 | [-0.076; -0.043] | 0.303 | [+0.287; +0.318] |
| covid19br | metatexto de checagem | -0.004 | [-0.011; +0.002] |  | não calculado |  | não calculado | -0.005 | [-0.011; +0.001] | 0.000 | [-0.008; +0.009] |  | não calculado |  | não calculado | 0.052 | [+0.027; +0.082] |
| covid19br | marcas de plataforma e veículo | -0.007 | [-0.014; +0.000] |  | não calculado |  | não calculado | -0.004 | [-0.011; +0.004] | -0.003 | [-0.013; +0.006] |  | não calculado |  | não calculado | 0.083 | [+0.071; +0.096] |
| covid19br | entidades e datas | 0.010 | [-0.000; +0.021] |  | não calculado |  | não calculado | -0.000 | [-0.011; +0.010] | 0.011 | [-0.003; +0.024] |  | não calculado |  | não calculado | 0.126 | [+0.116; +0.138] |
| covid19br | os quatro juntos | 0.057 | [+0.040; +0.074] |  | não calculado |  | não calculado | 0.021 | [+0.003; +0.039] | 0.036 | [+0.018; +0.054] |  | não calculado |  | não calculado | 0.301 | [+0.287; +0.314] |
| fakebr | comprimento | 0.136 | [+0.128; +0.145] | 0.152 | [+0.143; +0.161] | -0.016 | [-0.023; -0.010] | 0.065 | [+0.054; +0.076] | 0.071 | [+0.060; +0.083] | 0.056 | [+0.044; +0.068] | 0.015 | [+0.006; +0.025] | 0.385 | [+0.377; +0.393] |
| fakebr | metatexto de checagem | 0.001 | [-0.001; +0.003] |  | não calculado |  | não calculado | 0.007 | [+0.003; +0.011] | -0.006 | [-0.011; -0.001] |  | não calculado |  | não calculado | 0.028 | [+0.021; +0.035] |
| fakebr | marcas de plataforma e veículo | 0.003 | [+0.001; +0.006] |  | não calculado |  | não calculado | 0.015 | [+0.010; +0.019] | -0.011 | [-0.017; -0.006] |  | não calculado |  | não calculado | 0.025 | [+0.021; +0.029] |
| fakebr | entidades e datas | 0.021 | [+0.017; +0.026] |  | não calculado |  | não calculado | 0.029 | [+0.022; +0.036] | -0.008 | [-0.016; -0.000] |  | não calculado |  | não calculado | 0.093 | [+0.088; +0.098] |
| fakebr | os quatro juntos | 0.151 | [+0.142; +0.160] |  | não calculado |  | não calculado | 0.049 | [+0.039; +0.060] | 0.102 | [+0.091; +0.113] |  | não calculado |  | não calculado | 0.369 | [+0.362; +0.377] |
| fakewhatsapp_br | comprimento | 0.028 | [+0.018; +0.038] | 0.024 | [+0.013; +0.035] | 0.005 | [-0.005; +0.013] | -0.011 | [-0.022; -0.001] | 0.040 | [+0.028; +0.052] | 0.050 | [+0.037; +0.062] | -0.010 | [-0.020; +0.000] | 0.301 | [+0.292; +0.309] |
| fakewhatsapp_br | metatexto de checagem | -0.002 | [-0.005; +0.002] |  | não calculado |  | não calculado | -0.001 | [-0.004; +0.003] | -0.001 | [-0.006; +0.004] |  | não calculado |  | não calculado | 0.047 | [+0.029; +0.067] |
| fakewhatsapp_br | marcas de plataforma e veículo | 0.003 | [-0.004; +0.010] |  | não calculado |  | não calculado | 0.033 | [+0.026; +0.039] | -0.030 | [-0.038; -0.022] |  | não calculado |  | não calculado | 0.195 | [+0.185; +0.205] |
| fakewhatsapp_br | entidades e datas | 0.002 | [-0.004; +0.009] |  | não calculado |  | não calculado | -0.016 | [-0.023; -0.009] | 0.019 | [+0.010; +0.028] |  | não calculado |  | não calculado | 0.135 | [+0.129; +0.142] |
| fakewhatsapp_br | os quatro juntos | 0.043 | [+0.032; +0.054] |  | não calculado |  | não calculado | -0.007 | [-0.018; +0.004] | 0.049 | [+0.037; +0.062] |  | não calculado |  | não calculado | 0.336 | [+0.328; +0.344] |
| llm4br300 | comprimento | 0.195 | [+0.154; +0.236] | 0.383 | [+0.342; +0.424] | -0.187 | [-0.224; -0.149] | 0.222 | [+0.180; +0.266] | -0.027 | [-0.059; +0.003] | -0.037 | [-0.067; -0.006] | 0.010 | [-0.023; +0.042] | 0.464 | [+0.425; +0.502] |
| llm4br300 | metatexto de checagem | -0.007 | [-0.018; +0.003] |  | não calculado |  | não calculado | 0.005 | [-0.005; +0.016] | -0.012 | [-0.025; -0.000] |  | não calculado |  | não calculado | 0.007 | [+0.000; +0.023] |
| llm4br300 | marcas de plataforma e veículo | 0.003 | [-0.009; +0.016] |  | não calculado |  | não calculado | 0.011 | [-0.005; +0.026] | -0.007 | [-0.023; +0.008] |  | não calculado |  | não calculado | 0.024 | [+0.009; +0.041] |
| llm4br300 | entidades e datas | 0.019 | [-0.002; +0.041] |  | não calculado |  | não calculado | 0.021 | [+0.000; +0.044] | -0.002 | [-0.023; +0.018] |  | não calculado |  | não calculado | 0.078 | [+0.056; +0.101] |
| llm4br300 | os quatro juntos | 0.156 | [+0.118; +0.196] |  | não calculado |  | não calculado | 0.204 | [+0.165; +0.241] | -0.047 | [-0.079; -0.016] |  | não calculado |  | não calculado | 0.402 | [+0.363; +0.441] |
| selau_pfn | comprimento | 0.036 | [+0.030; +0.041] | 0.034 | [+0.028; +0.040] | 0.002 | [-0.003; +0.006] | -0.024 | [-0.028; -0.019] | 0.059 | [+0.053; +0.066] | 0.069 | [+0.062; +0.076] | -0.010 | [-0.015; -0.005] | 0.180 | [+0.175; +0.184] |
| selau_pfn | metatexto de checagem | 0.002 | [-0.001; +0.006] |  | não calculado |  | não calculado | 0.001 | [-0.001; +0.003] | 0.001 | [-0.002; +0.005] |  | não calculado |  | não calculado | 0.162 | [+0.154; +0.170] |
| selau_pfn | marcas de plataforma e veículo | 0.005 | [+0.002; +0.008] |  | não calculado |  | não calculado | 0.006 | [+0.004; +0.007] | -0.000 | [-0.004; +0.003] |  | não calculado |  | não calculado | 0.063 | [+0.053; +0.073] |
| selau_pfn | entidades e datas | 0.014 | [+0.010; +0.019] |  | não calculado |  | não calculado | 0.012 | [+0.009; +0.015] | 0.002 | [-0.003; +0.008] |  | não calculado |  | não calculado | 0.141 | [+0.137; +0.144] |
| selau_pfn | os quatro juntos | 0.053 | [+0.047; +0.058] |  | não calculado |  | não calculado | -0.016 | [-0.021; -0.012] | 0.069 | [+0.062; +0.075] |  | não calculado |  | não calculado | 0.201 | [+0.197; +0.205] |


## R5 — os mesmos efeitos em AUROC

| medida | artefato | queda_id | queda_id_ic | queda_id_placebo | queda_id_placebo_ic | queda_especifica | queda_especifica_ic | queda_ood | queda_ood_ic | reducao_distancia | reducao_distancia_ic | reducao_distancia_placebo | reducao_distancia_placebo_ic | reducao_especifica | reducao_especifica_ic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AUROC | comprimento | 0.093 | [+0.084; +0.101] | 0.140 | [+0.129; +0.151] | -0.048 | [-0.057; -0.039] | 0.072 | [+0.062; +0.081] | 0.021 | [+0.015; +0.027] | 0.026 | [+0.019; +0.032] | -0.004 | [-0.010; +0.001] |
| AUROC | metatexto de checagem | 0.001 | [-0.001; +0.002] |  | não calculado |  | não calculado | -0.007 | [-0.009; -0.006] | 0.008 | [+0.006; +0.009] |  | não calculado |  | não calculado |
| AUROC | marcas de plataforma e veículo | 0.002 | [-0.001; +0.005] |  | não calculado |  | não calculado | 0.002 | [-0.000; +0.005] | 0.000 | [-0.002; +0.002] |  | não calculado |  | não calculado |
| AUROC | entidades e datas | 0.014 | [+0.011; +0.017] |  | não calculado |  | não calculado | 0.020 | [+0.017; +0.023] | -0.006 | [-0.009; -0.003] |  | não calculado |  | não calculado |
| AUROC | os quatro juntos | 0.097 | [+0.088; +0.105] |  | não calculado |  | não calculado | 0.074 | [+0.064; +0.083] | 0.023 | [+0.016; +0.029] |  | não calculado |  | não calculado |


## R5 — remover o artefato ajuda nas fontes novas do A9? (TF-IDF)

| fonte | artefato | macro_f1_original | ganho_macro_f1 | ganho_macro_f1_ic | ganho_macro_f1_placebo | ganho_macro_f1_placebo_ic | auroc_original | ganho_auroc | ganho_auroc_ic | ganho_auroc_placebo | ganho_auroc_placebo_ic |
|---|---|---|---|---|---|---|---|---|---|---|---|
| média das 4 | comprimento | 0.607 | -0.057 | [-0.077; -0.038] | -0.080 | [-0.101; -0.060] | 0.695 | -0.076 | [-0.098; -0.055] | -0.093 | [-0.116; -0.068] |
| média das 4 | metatexto de checagem | 0.607 | 0.003 | [-0.007; +0.011] | -0.003 | [-0.008; +0.003] | 0.695 | -0.001 | [-0.004; +0.001] | 0.000 | [-0.003; +0.005] |
| média das 4 | marcas de plataforma e veículo | 0.607 | -0.055 | [-0.072; -0.037] | 0.002 | [-0.004; +0.009] | 0.695 | -0.032 | [-0.045; -0.020] | -0.002 | [-0.005; +0.001] |
| média das 4 | entidades e datas | 0.607 | -0.001 | [-0.014; +0.011] | -0.014 | [-0.022; -0.005] | 0.695 | -0.010 | [-0.019; -0.000] | -0.011 | [-0.016; -0.004] |
| média das 4 | os quatro juntos | 0.607 | -0.049 | [-0.070; -0.027] |  | não calculado | 0.695 | -0.073 | [-0.098; -0.048] |  | não calculado |
| brace_br | comprimento | 0.609 | 0.069 | [+0.052; +0.085] | 0.073 | [+0.057; +0.089] | 0.681 | 0.075 | [+0.059; +0.091] | 0.077 | [+0.060; +0.094] |
| brace_br | metatexto de checagem | 0.609 | 0.003 | [-0.002; +0.007] | -0.004 | [-0.008; +0.001] | 0.681 | 0.001 | [-0.001; +0.002] | -0.002 | [-0.004; -0.001] |
| brace_br | marcas de plataforma e veículo | 0.609 | 0.007 | [+0.002; +0.012] | 0.001 | [-0.002; +0.004] | 0.681 | 0.003 | [+0.001; +0.005] | 0.001 | [+0.000; +0.002] |
| brace_br | entidades e datas | 0.609 | -0.013 | [-0.023; -0.003] | -0.016 | [-0.023; -0.009] | 0.681 | -0.015 | [-0.023; -0.007] | -0.017 | [-0.021; -0.013] |
| brace_br | os quatro juntos | 0.609 | 0.082 | [+0.066; +0.099] |  | não calculado | 0.681 | 0.081 | [+0.065; +0.098] |  | não calculado |
| faketrue_br | comprimento | 0.727 | -0.146 | [-0.166; -0.124] | -0.220 | [-0.242; -0.200] | 0.797 | -0.150 | [-0.171; -0.128] | -0.244 | [-0.267; -0.221] |
| faketrue_br | metatexto de checagem | 0.727 | 0.011 | [+0.006; +0.016] | -0.003 | [-0.007; +0.002] | 0.797 | 0.008 | [+0.007; +0.010] | -0.002 | [-0.003; -0.001] |
| faketrue_br | marcas de plataforma e veículo | 0.727 | -0.003 | [-0.011; +0.004] | -0.005 | [-0.009; -0.002] | 0.797 | -0.003 | [-0.005; -0.001] | -0.004 | [-0.005; -0.004] |
| faketrue_br | entidades e datas | 0.727 | -0.011 | [-0.021; -0.001] | -0.006 | [-0.012; +0.000] | 0.797 | -0.009 | [-0.015; -0.003] | -0.005 | [-0.008; -0.003] |
| faketrue_br | os quatro juntos | 0.727 | -0.112 | [-0.132; -0.091] |  | não calculado | 0.797 | -0.129 | [-0.151; -0.107] |  | não calculado |
| faketweet_br | comprimento | 0.592 | -0.092 | [-0.163; -0.024] | -0.094 | [-0.171; -0.029] | 0.641 | -0.144 | [-0.222; -0.073] | -0.127 | [-0.205; -0.050] |
| faketweet_br | metatexto de checagem | 0.592 | -0.011 | [-0.044; +0.019] | -0.007 | [-0.026; +0.014] | 0.641 | -0.010 | [-0.021; +0.001] | 0.003 | [-0.009; +0.018] |
| faketweet_br | marcas de plataforma e veículo | 0.592 | -0.108 | [-0.167; -0.049] | 0.001 | [-0.021; +0.023] | 0.641 | -0.083 | [-0.128; -0.039] | -0.006 | [-0.018; +0.005] |
| faketweet_br | entidades e datas | 0.592 | 0.019 | [-0.023; +0.064] | -0.012 | [-0.041; +0.015] | 0.641 | 0.001 | [-0.030; +0.034] | -0.008 | [-0.028; +0.013] |
| faketweet_br | os quatro juntos | 0.592 | -0.044 | [-0.121; +0.025] |  | não calculado | 0.641 | -0.109 | [-0.192; -0.030] |  | não calculado |
| whavax | comprimento | 0.501 | -0.061 | [-0.095; -0.027] | -0.079 | [-0.114; -0.041] | 0.662 | -0.083 | [-0.123; -0.044] | -0.078 | [-0.120; -0.033] |
| whavax | metatexto de checagem | 0.501 | 0.008 | [-0.003; +0.018] | 0.003 | [-0.006; +0.013] | 0.662 | -0.004 | [-0.007; -0.001] | 0.003 | [-0.001; +0.007] |
| whavax | marcas de plataforma e veículo | 0.501 | -0.115 | [-0.142; -0.086] | 0.012 | [+0.002; +0.024] | 0.662 | -0.046 | [-0.069; -0.023] | 0.002 | [-0.002; +0.007] |
| whavax | entidades e datas | 0.501 | -0.001 | [-0.021; +0.020] | -0.022 | [-0.036; -0.008] | 0.662 | -0.018 | [-0.032; -0.004] | -0.011 | [-0.021; -0.002] |
| whavax | os quatro juntos | 0.501 | -0.121 | [-0.156; -0.083] |  | não calculado | 0.662 | -0.137 | [-0.181; -0.093] |  | não calculado |


## R6 — fatorial: contribuição, interação e ordem cumulativa (TF-IDF)

| medida | termo | valor | valor_ic |
|---|---|---|---|
| queda dentro da fonte | comprimento (média das ordens) | 0.086 | [+0.077; +0.095] |
| queda dentro da fonte | metatexto de checagem (média das ordens) | -0.000 | [-0.002; +0.002] |
| queda dentro da fonte | marcas de plataforma e veículo (média das ordens) | 0.004 | [+0.002; +0.006] |
| queda dentro da fonte | entidades e datas (média das ordens) | 0.008 | [+0.002; +0.014] |
| queda dentro da fonte | soma = os quatro juntos | 0.098 | [+0.086; +0.109] |
| queda dentro da fonte | interação (juntos − soma dos isolados) | -0.007 | [-0.020; +0.005] |
| queda dentro da fonte | cumulativo: comp | 0.091 | [+0.079; +0.102] |
| queda dentro da fonte | cumulativo: comp + ent | 0.097 | [+0.086; +0.109] |
| queda dentro da fonte | cumulativo: comp + ent + marc | 0.099 | [+0.087; +0.110] |
| queda dentro da fonte | cumulativo: comp + ent + marc + meta | 0.098 | [+0.086; +0.109] |
| queda fora da fonte | comprimento (média das ordens) | 0.054 | [+0.043; +0.063] |
| queda fora da fonte | metatexto de checagem (média das ordens) | 0.001 | [-0.002; +0.003] |
| queda fora da fonte | marcas de plataforma e veículo (média das ordens) | 0.000 | [-0.002; +0.003] |
| queda fora da fonte | entidades e datas (média das ordens) | -0.001 | [-0.007; +0.005] |
| queda fora da fonte | soma = os quatro juntos | 0.053 | [+0.040; +0.066] |
| queda fora da fonte | interação (juntos − soma dos isolados) | -0.022 | [-0.037; -0.006] |
| queda fora da fonte | cumulativo: comp | 0.063 | [+0.050; +0.075] |
| queda fora da fonte | cumulativo: comp + ent | 0.056 | [+0.043; +0.068] |
| queda fora da fonte | cumulativo: comp + ent + marc | 0.055 | [+0.042; +0.067] |
| queda fora da fonte | cumulativo: comp + ent + marc + meta | 0.053 | [+0.040; +0.066] |
| redução da distância | comprimento (média das ordens) | 0.032 | [+0.024; +0.041] |
| redução da distância | metatexto de checagem (média das ordens) | -0.001 | [-0.003; +0.002] |
| redução da distância | marcas de plataforma e veículo (média das ordens) | 0.003 | [+0.000; +0.007] |
| redução da distância | entidades e datas (média das ordens) | 0.009 | [+0.003; +0.016] |
| redução da distância | soma = os quatro juntos | 0.044 | [+0.032; +0.057] |
| redução da distância | interação (juntos − soma dos isolados) | 0.015 | [-0.002; +0.031] |
| redução da distância | cumulativo: comp | 0.028 | [+0.016; +0.040] |
| redução da distância | cumulativo: comp + ent | 0.041 | [+0.029; +0.053] |
| redução da distância | cumulativo: comp + ent + marc | 0.044 | [+0.032; +0.056] |
| redução da distância | cumulativo: comp + ent + marc + meta | 0.044 | [+0.032; +0.057] |


## R7 — dose do corte (TF-IDF)

| palavras | queda_id | queda_id_ic | queda_id_placebo | queda_id_placebo_ic | queda_especifica | queda_especifica_ic | reducao_distancia | reducao_distancia_ic | reducao_distancia_placebo | reducao_distancia_placebo_ic |
|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 0.091 | [+0.079; +0.102] | 0.119 | [+0.106; +0.132] | -0.028 | [-0.039; -0.017] | 0.028 | [+0.016; +0.040] | 0.054 | [+0.042; +0.066] |
| 24 | 0.061 | [+0.050; +0.071] | 0.067 | [+0.057; +0.078] | -0.006 | [-0.015; +0.003] | 0.014 | [+0.004; +0.025] | 0.025 | [+0.015; +0.037] |
| 48 | 0.032 | [+0.025; +0.041] | 0.035 | [+0.026; +0.043] | -0.002 | [-0.010; +0.006] | 0.015 | [+0.006; +0.024] | 0.010 | [+0.001; +0.019] |


## R7 — AUROC entre itens de tamanho parecido

| fonte | detector | avaliacao | itens_em_faixas_mistas | auroc | auroc_tamanho_parecido | diferenca | diferenca_ic |
|---|---|---|---|---|---|---|---|
| covid19br | TF-IDF | RG | 1.000 | 0.793 | 0.816 | -0.023 | [-0.035; -0.012] |
| covid19br | TF-IDF | LODO | 1.000 | 0.675 | 0.737 | -0.061 | [-0.075; -0.047] |
| covid19br | BERTimbau congelado | RG | 1.000 | 0.742 | 0.742 | 0.000 | [-0.010; +0.011] |
| covid19br | BERTimbau congelado | LODO | 1.000 | 0.627 | 0.680 | -0.053 | [-0.067; -0.035] |
| fakebr | TF-IDF | RG | 1.000 | 0.954 | 0.958 | -0.004 | [-0.006; -0.002] |
| fakebr | TF-IDF | LODO | 1.000 | 0.735 | 0.739 | -0.004 | [-0.007; -0.001] |
| fakebr | BERTimbau congelado | RG | 1.000 | 0.981 | 0.979 | 0.002 | [+0.001; +0.003] |
| fakebr | BERTimbau congelado | LODO | 1.000 | 0.738 | 0.740 | -0.002 | [-0.005; +0.000] |
| fakewhatsapp_br | TF-IDF | RG | 1.000 | 0.751 | 0.771 | -0.020 | [-0.026; -0.014] |
| fakewhatsapp_br | TF-IDF | LODO | 1.000 | 0.599 | 0.657 | -0.057 | [-0.064; -0.050] |
| fakewhatsapp_br | BERTimbau congelado | RG | 1.000 | 0.715 | 0.707 | 0.008 | [+0.003; +0.013] |
| fakewhatsapp_br | BERTimbau congelado | LODO | 1.000 | 0.578 | 0.622 | -0.044 | [-0.051; -0.037] |
| llm4br300 | TF-IDF | RG | 0.102 | 0.993 | 1.000 | -0.007 | [-0.015; -0.001] |
| llm4br300 | TF-IDF | LODO | 0.102 | 0.987 | 1.000 | -0.013 | [-0.026; -0.004] |
| llm4br300 | BERTimbau congelado | RG | 0.102 | 0.944 | 0.922 | 0.022 | [-0.076; +0.155] |
| llm4br300 | BERTimbau congelado | LODO | 0.102 | 0.934 | 0.906 | 0.027 | [-0.084; +0.180] |
| selau_pfn | TF-IDF | RG | 1.000 | 0.751 | 0.754 | -0.002 | [-0.005; +0.001] |
| selau_pfn | TF-IDF | LODO | 1.000 | 0.624 | 0.609 | 0.016 | [+0.013; +0.019] |
| selau_pfn | BERTimbau congelado | RG | 1.000 | 0.745 | 0.738 | 0.007 | [+0.004; +0.011] |
| selau_pfn | BERTimbau congelado | LODO | 1.000 | 0.569 | 0.556 | 0.012 | [+0.009; +0.016] |


## R8 — identificar a fonte sem o artefato (TF-IDF)

| artefato | macro_f1_original | macro_f1_neutralizado | queda | queda_ic | queda_placebo | queda_placebo_ic |
|---|---|---|---|---|---|---|
| comprimento | 0.773 | 0.582 | 0.190 | [+0.176; +0.204] | 0.229 | [+0.214; +0.242] |
| metatexto de checagem | 0.773 | 0.773 | -0.001 | [-0.004; +0.003] | 0.001 | [-0.001; +0.003] |
| marcas de plataforma e veículo | 0.773 | 0.753 | 0.019 | [+0.013; +0.027] | 0.005 | [+0.001; +0.010] |
| entidades e datas | 0.773 | 0.712 | 0.060 | [+0.051; +0.071] | 0.015 | [+0.008; +0.022] |
| os quatro juntos | 0.773 | 0.519 | 0.254 | [+0.242; +0.268] |  | não calculado |


## R9 — peso do artefato no escore (TF-IDF)

| artefato | fonte | itens_tocados | peso_no_escore | parte_das_palavras | razao |
|---|---|---|---|---|---|
| comprimento | covid19br | 1801 | 0.663 | 0.673 | 0.985 |
| comprimento | fakebr | 7187 | 0.853 | 0.890 | 0.958 |
| comprimento | fakewhatsapp_br | 5581 | 0.653 | 0.665 | 0.981 |
| comprimento | llm4br300 | 262 | 0.731 | 0.753 | 0.971 |
| comprimento | selau_pfn | 14496 | 0.362 | 0.364 | 0.993 |
| metatexto de checagem | covid19br | 74 | 0.034 | 0.040 | 0.851 |
| metatexto de checagem | fakebr | 676 | 0.021 | 0.026 | 0.822 |
| metatexto de checagem | fakewhatsapp_br | 215 | 0.041 | 0.042 | 0.974 |
| metatexto de checagem | llm4br300 | 61 | 0.006 | 0.009 | 0.729 |
| metatexto de checagem | selau_pfn | 2227 | 0.243 | 0.235 | 1.035 |
| marcas de plataforma e veículo | covid19br | 557 | 0.044 | 0.035 | 1.260 |
| marcas de plataforma e veículo | fakebr | 2613 | 0.031 | 0.019 | 1.664 |
| marcas de plataforma e veículo | fakewhatsapp_br | 2965 | 0.172 | 0.130 | 1.330 |
| marcas de plataforma e veículo | llm4br300 | 161 | 0.060 | 0.041 | 1.474 |
| marcas de plataforma e veículo | selau_pfn | 958 | 0.117 | 0.082 | 1.428 |
| entidades e datas | covid19br | 1894 | 0.174 | 0.161 | 1.083 |
| entidades e datas | fakebr | 7181 | 0.211 | 0.178 | 1.184 |
| entidades e datas | fakewhatsapp_br | 5591 | 0.187 | 0.178 | 1.049 |
| entidades e datas | llm4br300 | 275 | 0.209 | 0.172 | 1.216 |
| entidades e datas | selau_pfn | 18554 | 0.243 | 0.212 | 1.145 |


## Sensibilidades (S1–S3)

| sensibilidade | hipotese | queda_id | queda_id_ic | reducao_distancia | reducao_distancia_ic | trocas | decisao | falta |
|---|---|---|---|---|---|---|---|---|
| S1 sem covid19br | H4a | 0.099 | [+0.084; +0.114] | 0.036 | [+0.024; +0.048] | 0.332 | refutada | specific: excluído; specific_gap: não demonstrado |
| S1 sem covid19br | H4b | -0.001 | [-0.006; +0.003] | -0.005 | [-0.010; +0.000] | 0.061 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S1 sem covid19br | H4c | 0.004 | [-0.002; +0.009] | -0.012 | [-0.019; -0.005] | 0.077 | refutada | delta_id: excluído; gap_reduction: excluído; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S1 sem covid19br | H4d | 0.014 | [+0.006; +0.023] | 0.003 | [-0.006; +0.011] | 0.112 | refutada | delta_id: excluído; gap_reduction: não demonstrado; specific: não calculado; specific_gap: não calculado |
| S1 sem fakebr | H4a | 0.076 | [+0.061; +0.092] | 0.031 | [+0.017; +0.045] | 0.312 | refutada | specific: excluído; specific_gap: excluído |
| S1 sem fakebr | H4b | -0.003 | [-0.008; +0.002] | -0.003 | [-0.009; +0.002] | 0.067 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S1 sem fakebr | H4c | 0.001 | [-0.005; +0.007] | -0.010 | [-0.017; -0.003] | 0.091 | refutada | delta_id: excluído; gap_reduction: excluído; flip: não demonstrado; specific: não calculado; specific_gap: não calculado |
| S1 sem fakebr | H4d | 0.012 | [+0.003; +0.020] | 0.007 | [-0.002; +0.016] | 0.120 | refutada | delta_id: excluído; gap_reduction: não demonstrado; specific: não calculado; specific_gap: não calculado |
| S1 sem fakewhatsapp_br | H4a | 0.103 | [+0.088; +0.118] | 0.039 | [+0.026; +0.052] | 0.333 | refutada | specific: excluído; specific_gap: não demonstrado |
| S1 sem fakewhatsapp_br | H4b | -0.002 | [-0.007; +0.003] | -0.004 | [-0.010; +0.001] | 0.062 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S1 sem fakewhatsapp_br | H4c | 0.001 | [-0.004; +0.006] | -0.006 | [-0.012; +0.001] | 0.048 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S1 sem fakewhatsapp_br | H4d | 0.016 | [+0.008; +0.025] | 0.001 | [-0.009; +0.009] | 0.110 | refutada | delta_id: excluído; gap_reduction: não demonstrado; specific: não calculado; specific_gap: não calculado |
| S1 sem llm4br300 | H4a | 0.061 | [+0.053; +0.069] | 0.055 | [+0.047; +0.064] | 0.292 | refutada | specific: não demonstrado; specific_gap: excluído |
| S1 sem llm4br300 | H4b | -0.001 | [-0.004; +0.002] | -0.001 | [-0.005; +0.002] | 0.072 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S1 sem llm4br300 | H4c | 0.001 | [-0.003; +0.005] | -0.011 | [-0.016; -0.006] | 0.091 | refutada | delta_id: excluído; gap_reduction: excluído; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S1 sem llm4br300 | H4d | 0.012 | [+0.007; +0.017] | 0.006 | [-0.000; +0.012] | 0.124 | refutada | delta_id: excluído; gap_reduction: não demonstrado; specific: não calculado; specific_gap: não calculado |
| S1 sem selau_pfn | H4a | 0.101 | [+0.086; +0.117] | 0.034 | [+0.020; +0.047] | 0.363 | refutada | specific: excluído; specific_gap: não demonstrado |
| S1 sem selau_pfn | H4b | -0.003 | [-0.008; +0.002] | -0.005 | [-0.010; +0.001] | 0.034 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S1 sem selau_pfn | H4c | 0.001 | [-0.005; +0.006] | -0.013 | [-0.020; -0.006] | 0.082 | refutada | delta_id: excluído; gap_reduction: excluído; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S1 sem selau_pfn | H4d | 0.013 | [+0.005; +0.022] | 0.005 | [-0.005; +0.014] | 0.108 | refutada | delta_id: excluído; gap_reduction: não demonstrado; specific: não calculado; specific_gap: não calculado |
| S2 só TF-IDF | H4a | 0.091 | [+0.075; +0.107] | 0.028 | [+0.012; +0.045] | 0.311 | refutada | specific: excluído; specific_gap: excluído |
| S2 só TF-IDF | H4b | -0.001 | [-0.004; +0.003] | -0.004 | [-0.010; +0.000] | 0.036 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não demonstrado; specific_gap: não demonstrado |
| S2 só TF-IDF | H4c | 0.002 | [-0.002; +0.007] | 0.002 | [-0.005; +0.008] | 0.062 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não demonstrado; specific_gap: não demonstrado |
| S2 só TF-IDF | H4d | 0.012 | [+0.005; +0.020] | 0.004 | [-0.006; +0.014] | 0.078 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não demonstrado; specific_gap: não demonstrado |
| S2 só BERTimbau congelado | H4a | 0.085 | [+0.069; +0.102] | 0.050 | [+0.035; +0.063] | 0.342 | refutada | specific: excluído; specific_gap: não demonstrado |
| S2 só BERTimbau congelado | H4b | -0.003 | [-0.010; +0.003] | -0.003 | [-0.011; +0.005] | 0.082 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S2 só BERTimbau congelado | H4c | 0.001 | [-0.007; +0.009] | -0.023 | [-0.032; -0.014] | 0.093 | refutada | delta_id: excluído; gap_reduction: excluído; flip: não demonstrado; specific: não calculado; specific_gap: não calculado |
| S2 só BERTimbau congelado | H4d | 0.015 | [+0.003; +0.026] | 0.005 | [-0.007; +0.016] | 0.151 | refutada | delta_id: excluído; gap_reduction: não demonstrado; specific: não calculado; specific_gap: não calculado |
| S3 trocas em todos os itens | H4a | 0.088 | [+0.075; +0.101] | 0.039 | [+0.028; +0.050] | 0.287 | refutada | specific: excluído; specific_gap: excluído |
| S3 trocas em todos os itens | H4b | -0.002 | [-0.006; +0.002] | -0.004 | [-0.008; +0.001] | 0.010 | refutada | delta_id: excluído; gap_reduction: não demonstrado; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S3 trocas em todos os itens | H4c | 0.002 | [-0.003; +0.006] | -0.010 | [-0.016; -0.005] | 0.037 | refutada | delta_id: excluído; gap_reduction: excluído; flip: excluído; specific: não calculado; specific_gap: não calculado |
| S3 trocas em todos os itens | H4d | 0.013 | [+0.006; +0.020] | 0.004 | [-0.003; +0.012] | 0.103 | refutada | delta_id: excluído; gap_reduction: não demonstrado; specific: não calculado; specific_gap: não calculado |


## Controles

| controle | medida | valor | valor_ic |
|---|---|---|---|
| positivo: atalho artificial | delta_id | 0.059 | [+0.051; +0.067] |
| positivo: atalho artificial | gap_reduction | 0.071 | [+0.059; +0.084] |
| negativo: placebo × placebo (metatexto de checagem) | delta_id | 0.002 | [-0.003; +0.007] |
| negativo: placebo × placebo (metatexto de checagem) | delta_id | 0.001 | [-0.003; +0.005] |
| negativo: placebo × placebo (marcas de plataforma e veículo) | delta_id | -0.003 | [-0.008; +0.002] |
| negativo: placebo × placebo (marcas de plataforma e veículo) | delta_id | -0.006 | [-0.012; -0.001] |
| negativo: placebo × placebo (entidades e datas) | delta_id | 0.002 | [-0.005; +0.009] |
| negativo: placebo × placebo (entidades e datas) | delta_id | 0.004 | [-0.003; +0.011] |
| positivo: atalho artificial | flip | 0.235 |  |


## Verificações

{'V2_max_abs_diff': {'tfidf_RG': 0.0, 'tfidf_LODO': 0.0, 'bert_RG': 3.3306690738754696e-16, 'bert_LODO': 7.771561172376096e-16}, 'V3_controle_positivo_ok': True, 'V4_controle_negativo_ok': False}
