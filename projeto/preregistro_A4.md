# Adendo A4 ao pré-registro — calibração e limiar de decisão fora da fonte

> **Status:** ver [`preregistro_A4.yaml`](preregistro_A4.yaml). Enquanto `status: frozen`, este texto,
> `params.yaml` (seção `a4` e `seed`), o código em `src/provbias/a4` e os arquivos com os hashes
> registrados definem a análise confirmatória do adendo. Mudanças posteriores são **desvios** (§7). O
> portão `provbias.a4.common.require_frozen_a4` impede rodar `a4-calibration` em modo confirmatório se o
> estado não estiver congelado ou se o corpus, as predições ou as tabelas do H3a tiverem mudado.

Base: [pré-registro original](preregistro.md) (`78794f1`) · [A1](preregistro_A1.md) (`a244d98`) ·
[A3](preregistro_A3.md) (`2040def`) · achados do [A3](../achados/2026-12-26_A3_ajuste_fino.md).

## 0. Motivação, escopo e o que já se sabia

O A3 mostrou um padrão no deixa-uma-fonte-de-fora (LODO): com o BERTimbau ajustado, o **AUROC sobe**
(média de 5 fontes: 0,689 no congelado → 0,756 no ajustado), mas o **macro-F1 cai** (0,606 → 0,576).
Em COVID-19.BR e FakeWhatsApp.BR o macro-F1 OOD do ajustado fica em ≈ 0,42, perto do trivial. A
leitura do A3 foi: o modelo **ordena** bem fora da fonte, mas o **limiar de decisão** (0,5) não se
transfere. Essa leitura não foi testada; o A4 a testa.

**Perguntas.**
1. Quanto da queda de macro-F1 RG → LODO (H3a) é perda de **limiar**, e quanto é perda de
   **ranqueamento**?
2. Quanto dessa perda de limiar métodos **realizáveis** recuperam: (a) sem nenhum rótulo da fonte nova
   e (b) com poucos rótulos dela (k = 10, 20, 50, 100)?
3. Corrigido o limiar, a vantagem de ranqueamento do modelo ajustado vira vantagem de decisão?

**O que já se conhecia ao escrever este texto.** As tabelas do H3a dos três modelos (macro-F1 e AUROC,
ID e OOD por fonte, limiar 0,5), publicadas no E2, A1 e A3. **Nenhuma** quantidade do A4 (limiar
ótimo, métodos de correção, EM, calibração) foi calculada nos dados reais antes do congelamento; o
código foi exercitado só com dados sintéticos (`tests/test_a4.py`).

**Escopo.** Só CPU, sem retreinar nada: usa as predições por item já congeladas. Só o detector (F1),
só o par RG/LODO (os únicos protocolos com o modelo ajustado). LOPO e WP ficam fora.

## 1. Dados e artefatos congelados

- Predições por item (cenário `main`, `score_F1` = P(fake)):
  - TF-IDF: `data/processed/predictions/e2.parquet` (E2);
  - BERTimbau congelado: `data/processed/encoders/bertimbau_base/predictions/e2.parquet` (A1);
  - BERTimbau ajustado: `data/processed/encoders/bertimbau_base_ft/predictions/e2.parquet` (A3).
- Tabelas do H3a de cada modelo (só para a verificação V2).
- `data/processed/corpus.parquet` (rótulos e fontes).
- Hashes de todos em `preregistro_A4.yaml`.

## 2. Desenho

### 2.1 Unidade e pareamento

Para cada fonte, cada item tem dois escores do mesmo tipo de modelo: o **ID** (RG agrupado, modelo
treinado com a fonte) e o **OOD** (LODO, modelo treinado sem a fonte). É exatamente o pareamento do
H3a. As médias usam as **5 fontes elegíveis do H3a** (≥ 50 itens por classe): covid19br, fakebr,
fakewhatsapp_br, llm4br300, selau_pfn. O MuMiN-PT é reportado à parte (descritivo).

### 2.2 Modelos

TF-IDF (E2), BERTimbau congelado (A1) e BERTimbau ajustado (A3). **Modelo primário: o ajustado.** As
decisões são reportadas para os três, com os mesmos critérios.

### 2.3 Métodos de limiar

Todos produzem um limiar `t` sobre o escore original (decisão "fake" se `s ≥ t`). São transformações
**monótonas**: o AUROC não muda (V3). Os detectores foram treinados com pesos de classe balanceados,
então a priori implícita no treino é 0,5.

| Método | Informação da fonte nova | Regra |
|---|---|---|
| **FIX** | nenhuma | `t = 0,5` (o que E2, A1 e A3 usaram) |
| **O1** | prevalência verdadeira (oráculo) | `t` = quantil que faz a fração prevista como fake igual à prevalência |
| **O2** | rótulos de todos os itens (oráculo) | limiar que maximiza o macro-F1, com **ajuste cruzado**: escolhido numa metade estratificada dos itens, avaliado na outra, nos dois sentidos; média de 200 divisões |
| **U1** | escores sem rótulos | priori estimada pelo EM de Saerens et al. (2002); posterior ajustada a ela; limiar 0,5 |
| **U2** | escores sem rótulos | `t` = quantil com a priori estimada pelo EM (fração prevista = estimada) |
| **K1(k)** | k itens rotulados | limiar que maximiza o macro-F1 nos k |
| **K2(k)** | k itens rotulados | quantil com a prevalência dos k, suavizada: (n_fake + 1)/(k + 2) |
| **K3(k)** | k itens rotulados | Platt (a·logit(s) + b) com pesos balanceados, penalidade (λ/2)[(a−1)² + b²], λ = 1, limiar 0,5 |

Detalhes fixados:
- **Limiar ótimo** (O2, K1): só cortes entre valores distintos de escore, mais "nenhum fake" e "todos
  fake"; empate no máximo → corte mediano entre os ótimos; o limiar fica no ponto médio entre o menor
  escore incluído e o maior excluído.
- **EM:** supõe mudança só de priori e posteriores calibradas. O EM converge para o máximo da
  verossimilhança da priori (côncava). Ela é maximizada diretamente (raiz da derivada por Brent,
  `tol = 1e-10`), o que dá o mesmo ponto fixo (equivalência testada). `clip = 1e-12` nos escores.
- **Recuos para FIX:** K1 e K3 recuam para `t = 0,5` se os k itens tiverem uma só classe; K3 também
  se a inclinação ajustada for ≤ 0. As taxas de recuo são reportadas (V5).
- **Temperatura.** Num classificador binário, dividir o logit por T > 0 **não muda nenhuma decisão a
  0,5** (o sinal do logit é o mesmo). Por isso a calibração de temperatura **não é um método de limiar
  aqui**: entra só na leitura de calibração (R5), e a invariância das decisões é verificada (V4).

### 2.4 Rótulos da fonte nova (K1–K3)

- Os k itens são um **sorteio aleatório simples** da fonte (sem estratificar, como na prática), sem
  reposição. Os escores **sem rótulo** de todos os itens da fonte estão disponíveis (os textos da fonte
  nova estão em mãos; só os rótulos custam). Os quantis de K2, O1 e U2 usam esses escores.
- O desempenho é medido nos itens **não sorteados**. O ganho de cada método é **pareado** contra o FIX
  nos mesmos itens avaliados.
- Grade: k ∈ {10, 20, 50, 100} (k ≤ metade da menor fonte elegível, LLM4BR-300 com 294 itens).
  **k = 50** é o orçamento das decisões (rotular 50 itens de uma fonte nova é um custo realista).
- Estimativa pontual: média de 1.000 sorteios por k.

### 2.5 Decomposição da queda

Com macro-F1 médio sobre as 5 fontes:

- queda total (= H3a): `Δ = F1_ID(FIX) − F1_OOD(FIX)`
- queda de **ranqueamento**: `Δ_rank = F1_ID(O2) − F1_OOD(O2)` (limiar ótimo nos dois lados)
- componente de **limiar**: `Δ_thr = Δ − Δ_rank = [F1_OOD(O2) − F1_OOD(FIX)] − [F1_ID(O2) − F1_ID(FIX)]`,
  ou seja, o excesso de perda de limiar fora da fonte em relação à perda que já existe dentro dela
- **fração da queda devida ao limiar:** `Δ_thr / Δ` (razão das médias)
- **lacuna de limiar OOD:** `g = F1_OOD(O2) − F1_OOD(FIX)`
- **fração da lacuna fechada** por um método m: `G_m = [F1_OOD(m) − F1_OOD(FIX)] / g` (para K, o
  numerador é a média dos ganhos pareados)

### 2.6 Sementes

Derivadas por nome (`derive_seed`), **compartilhadas entre os três modelos**, para que os contrastes
entre modelos sejam pareados (mesmas reamostras, divisões e sorteios):
- divisões do O2 na estimativa pontual: `("a4", "point", "O2", fonte, r)`;
- sorteios de k na estimativa pontual: `("a4", "point", "K", fonte, k, r)`;
- reamostras do bootstrap: `("a4", "boot", fonte)`;
- divisão e sorteios dentro da réplica b: `("a4", "boot", fonte, b)`.

## 3. Hipóteses, critérios e regras de leitura

### 3.1 Com decisão (para cada modelo; sufixo ·tfidf, ·frozen, ·ft; primário: ·ft)

| ID | Estatística | Suportada se | Refutada se |
|---|---|---|---|
| **H6a** | fração da queda devida ao limiar, `Δ_thr / Δ` | ≥ 0,50 **e** IC inf ≥ 0,35 | < 0,20 |
| **H6b** | `G_U2` (sem rótulos) | ≥ 0,25 **e** IC inf > 0 | IC sup < 0,10 |
| **H6c** | `G_K1` com k = 50 | ≥ 0,50 **e** IC inf ≥ 0,25 | IC sup < 0,25 |

- Fora desses casos: **inconclusiva**.
- **Sem lacuna a fechar:** se `g` (pontual) < 0,02, H6b e H6c são inconclusivas por definição.
- Os limiares de H6a repetem os do H2 ("mais da metade"). U2 e K1 foram escolhidos **antes** dos dados
  como os métodos de decisão: U2 por ser a correção sem rótulos coerente com uma métrica balanceada
  (macro-F1), K1 por ser a forma mais direta de usar k rótulos para o limiar.
- Sem correção de multiplicidade: as decisões são por intervalo, os três modelos são reportados
  integralmente, e a interpretação principal é a do modelo primário.

### 3.2 Expectativas (registradas para transparência; não decidem nada)

- E1: H6a·ft suportada (AUROC OOD sobe e macro-F1 cai no A3).
- E2: U1 **não** ajuda e pode piorar: o EM supõe mudança só de priori, e o deslocamento entre fontes
  parece ser do próprio escore (mudança de covariáveis), não só da prevalência.
- E3: K1 com k = 50 fecha a maior parte da lacuna.

### 3.3 Leituras pré-registradas (descritivas; regra do A1)

- **Regra geral:** "difere" só se o IC 95% excluir 0; caso contrário, "compatível com igualdade". A
  magnitude é sempre reportada.
- **R1 — curva em k:** `G` de K1, K2 e K3 em cada k; qual é o maior em cada k (pontual).
- **R2 — modelos depois da correção:** macro-F1 OOD sob FIX, O2, U2, K1(50) e K3(50), e `Δ_thr/Δ`, `g`,
  `G_K1(50)` e `G_U2`: ajustado − TF-IDF, ajustado − congelado e congelado − TF-IDF (pareados).
- **R3 — perda de limiar dentro da fonte:** `F1_ID(O2) − F1_ID(FIX)`.
- **R4 — diagnóstico de mudança de priori:** por fonte, priori do EM vs prevalência verdadeira, e a
  fração prevista como fake sob FIX.
- **R5 — calibração fora da fonte:** ECE (15 bins) e Brier do escore bruto, da temperatura e do Platt
  sem pesos (k = 50, nos itens avaliados), e das posteriores ajustadas pelo EM.
- **R6 — por fonte:** todas as quantidades, inclusive MuMiN-PT.
- **R7 — só a prevalência basta?** `G_O1` (saber só a prevalência) vs 1 (saber o limiar ótimo).

## 4. Plano de análise

- **Bootstrap:** 1.000 réplicas por fonte, reamostrando itens com reposição **dentro de cada rótulo**
  (como no H3a). Em cada réplica: uma divisão do O2 e um sorteio por k, com os k itens tirados entre
  os itens **distintos** da reamostra e a avaliação nas posições cujos itens não foram sorteados (sem
  vazamento por duplicata). As réplicas incorporam, portanto, a variação dos itens e a do sorteio.
- **Agregação:** em cada réplica, média simples sobre as 5 fontes, depois as razões. IC percentil de
  95%.
- **Estimativas pontuais:** dados originais; O2 = média de 200 divisões; K = média de 1.000 sorteios.
- **Relato completo:** todas as fontes, modelos, métodos e k.

## 5. Verificações

- **V1.** Portão: estado congelado e hashes do corpus, das predições e das tabelas do H3a iguais aos
  congelados.
- **V2.** O FIX reproduz `id_rg` e `ood_lodo` (macro-F1) das tabelas do H3a de cada modelo
  (|Δ| ≤ 1e-6). Se falhar, a execução **para** (os dados não são os mesmos do H3a).
- **V3.** AUROC das probabilidades transformadas (EM, temperatura, Platt com a > 0) igual ao do
  escore original (|Δ| ≤ 1e-9).
- **V4.** A temperatura não muda nenhuma decisão a 0,5.
- **V5.** Taxas de recuo para FIX por modelo, fonte e k; sinalizadas se > 5% com k ≥ 20.
- **V6.** Determinismo: duas execuções dão réplicas idênticas (testado; só operações determinísticas
  em numpy, sem BLAS multithread nas decisões).

## 6. Exclusões, execução e regras de parada

- **Nenhuma exclusão por desempenho** e nenhum método trocado depois de ver os dados.
- **Ordem:** congelar → `python -m provbias a4-calibration` → `dvc commit` → achados.
- **Limitações conhecidas antes:**
  - o oráculo O2 com ajuste cruzado usa metade dos itens para escolher o limiar: é uma estimativa
    **conservadora** do teto de limiar (o oráculo na amostra toda seria otimista);
  - razões com denominador pequeno são instáveis; por isso a regra `g < 0,02` e as razões de médias
    (não médias de razões);
  - LLM4BR-300 tem 294 itens: com k = 100, um terço da fonte vai para a calibração;
  - uma semente por fold nos modelos (herdado do A3).

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| 2026-12-27 | **V3 falhou em 2 de 54 checagens:** TF-IDF em covid19br (|Δ AUROC| = 2,6e-6) e em mumin_pt (7,7e-6), só para as posteriores ajustadas pelo EM. | Nessas fontes o máximo da verossimilhança do EM fica na borda (π ≈ 1 − 1e-12). As posteriores ajustadas ficam comprimidas perto de 1, e o arredondamento em ponto flutuante junta escores distintos (covid19br: 2.212 → 1.776 valores únicos). | Nenhum nas decisões: U1 e U2 usam limiares sobre o escore ORIGINAL (0 divergências conferidas entre "escore ≥ limiar" e "posterior ajustada ≥ 0,5"). Afeta só a ECE/Brier das posteriores do EM (R5) nessas duas fontes, em magnitude desprezível. Temperatura e Platt passaram em todas. |
| 2026-12-27 | **V5 sinalizou 22 combinações** (modelo × fonte × k ≥ 20) com recuo para FIX acima de 5%. | Quase todas são do K3 (Platt com inclinação ≤ 0) em fontes onde o ranqueamento fora da fonte é fraco (selau_pfn, fakewhatsapp_br no congelado; até 38% dos sorteios com k = 20) e do MuMiN-PT (inelegível; 96% fake, amostras de uma classe só). O K1 com k = 50 (método do H6c) recua em ≤ 0,3% dos sorteios nas fontes elegíveis. | H6c não é afetada. As médias do K3 incluem os recuos (pré-registrado), o que o desfavorece onde o ranqueamento é fraco; isso é parte do resultado, não um ajuste. |

## 8. Congelamento

O adendo é congelado pelo assistente de pesquisa (Claude) por delegação explícita do discente (mensagem
de 26/12/2026: "pode prosseguir para a seguinte frente de maneira mais robusta e metodológica
possível", referindo-se à Frente 1, calibração e decisão fora da fonte). A revisão formal da
orientadora está pendente. O commit e os hashes ficam em `preregistro_A4.yaml`.
