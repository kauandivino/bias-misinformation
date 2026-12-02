# Adendo A2 ao pré-registro — Estudo 4 com o encoder congelado e brechas do A1

> **Status:** ver [`preregistro_A2.yaml`](preregistro_A2.yaml) (`status`, data, commit e hashes do
> corpus, dos splits e de cada artefato lido). Enquanto `status: frozen`, este texto, `params.yaml`
> (seções `a2`, `a1` e `hypotheses`) e os arquivos com os hashes registrados definem a análise
> confirmatória do adendo. Mudanças posteriores são **desvios** (§7). O portão
> `provbias.e4.common.require_frozen_a2` impede rodar `a2-probe`, `a2-tension`, `a2-erasure`,
> `a2-cgrid` e `a2-report` em modo confirmatório se o estado não estiver congelado ou se algum artefato
> mudou.

Base: [pré-registro original](preregistro.md) (commit `78794f1`) · [adendo A1](preregistro_A1.md)
(commit `a244d98`) · [achados do A1](../achados/2026-12-01_A1_embeddings_congelados.md) ·
[pré-projeto](pre-projeto.md) §3.3 (H5), §4 (L6) e §9.7 (Estudo 4).

## 0. Motivação, escopo e o que já se sabia

A orientadora deu o aval para prosseguir (comunicado pelo discente em 01/12/2026). Antes do ajuste
fino em GPU, este adendo usa o que já está salvo em disco para três perguntas:

1. **Estudo 4 com o encoder congelado (SP4/H5).**
   - Em que camadas do BERTimbau a proveniência fica linearmente recuperável?
   - Removê-la da representação usada pelo detector do A1 prejudica mais o desempenho dentro da
     distribuição (ID) que fora dela (OOD)?
2. **A tensão E1 × E2 do A1.** A representação congelada identifica **pior** a fonte exata (E1), mas
   os modelos que só usam proveniência ficam **melhores** com ela (B2, B4 no E2). A explicação
   candidata é que os embeddings capturam bem as distinções de coleta que importam para a taxa-base
   do rótulo (gênero, registro) e mal as distinções finas entre fontes parecidas. O adendo testa essa
   explicação e uma alternativa: o B4 aproveitaria um estilo que acompanha a veracidade **dentro** das
   fontes.
3. **Brechas do A1:**
   - **G1:** C na borda da grade;
   - **G2:** o sentido da diferença de AUROC no LODO dependia da agregação;
   - **G3:** truncamento em 512 tokens.

**Escopo.**
- **Representações usadas:** só as já extraídas, sem extração nova:
  - as médias por camada (`*_layers.npy`: 13 camadas, 0 = saída da camada de embeddings, 1–12 =
    camadas do transformer, float16);
  - a média da última camada usada no A1 (`L0.npy`, float32).
- **Predições e saídas lidas:** as já congeladas do E1/E2 (TF-IDF) e do A1.
- **Escopo do H5:** o H5 do pré-projeto fala de encoders **ajustados**. Aqui ele é testado no encoder
  **congelado** com o detector linear do A1 (sufixo **·C**). A versão com ajuste fino fica para o
  adendo seguinte, que passa a se chamar **A3** (os achados do A1 o chamavam de A2).

**O que já se sabia** (todos os resultados do E1/E2 e do A1; ver os achados):
- prov5 com a última camada: macro-F1 0,758 em L0 e 0,699 em L4;
- detector no RG: AUROC 0,851;
- B4 0,705 e B2 0,719;
- PSR(B4, AUROC) 0,583;
- LODO: média por fold do AUROC 0,703 (BERT) e 0,730 (TF-IDF);
- 3,65% de textos truncados;
- C = 0,01 escolhido em 59 de 75 ajustes do E1;
- as taxas de falsas por fonte (E0): COVID19.BR 0,384, Fake.br 0,500, FakeWhatsApp.BR 0,477,
  LLM4BR-300 0,486, MuMiN-PT 0,964 e Selau 0,881.

Consequências:
- **H5a·C fica praticamente determinada pelo A1:** só a última camada já dá macro-F1 bem acima de
  0,3 + acaso. Ela é incluída por fidelidade ao H5 do pré-projeto. As partes informativas são H5b·C,
  o perfil por camada e T1–T2.
- As matrizes de confusão do E1 (usadas na T1) já existiam e estavam versionadas, mas a decomposição
  de custo da T1 **não** tinha sido calculada.

**Nada disto foi calculado antes do congelamento:**
- métricas das camadas 0–11;
- qualquer apagamento;
- as decomposições T1 e T2;
- as diferenças pareadas por fold do LODO;
- o subconjunto sem truncados;
- a grade estendida.

**Operações feitas antes do congelamento** (nenhuma com rótulos ou fontes reais como alvo):
- medição de tempo com dados sintéticos e com a camada 12 real, usando como alvo faixas de comprimento
  em tokens;
- testes de todo o código com dados sintéticos (`tests/test_e4.py`);
- leitura de formatos de arquivo e das contagens por fonte do E0.

## 1. Dados e artefatos congelados

| Artefato | Uso |
|---|---|
| corpus e splits | mesmos hashes do pré-registro original |
| `embeddings/bertimbau_base/L0_layers.npy`, `L4_layers.npy` (+ índices) | E4.1 (sondas por camada) |
| `embeddings/bertimbau_base/L0.npy` (+ índice) | E4.3 (mesma entrada do detector do A1), G3 (flag de truncamento) |
| `embeddings/bertimbau_base/L4.npy`, `L5.npy` (+ índices) | G1 (E1 com grade estendida) |
| `predictions/e2.parquet` (TF-IDF) e `encoders/bertimbau_base/predictions/e2.parquet` (A1) | T2, G2, G3 e V1 |
| `results/e1/e1_details.json` e `results/encoders/bertimbau_base/e1/e1_details.json` | T1 (matrizes de confusão) |
| saídas do A1 (`e1_by_fold`, `e1_summary`, `hypotheses_e1`, `e2_model_selection`, `hypotheses_e2`, `compare_e2_detector`) | verificações V3, ponte e comparação de decisões |

Os SHA-256 de todos ficam em `preregistro_A2.yaml` (`artifacts_sha256`).

## 2. Desenho das análises (fixado antes de qualquer resultado)

### 2.1 E4.1 — sondagem por camada

- **Representações:**
  - L0, nas 13 camadas, com todas as tarefas abaixo;
  - L4, nas 13 camadas, só com as tarefas de identificação. L4 é o nível do H1a, e para um modelo
    *cased* fica fora da distribuição de pré-treino.
- **Protocolo:** RG (5 folds do E1/E2). Padronização ajustada só no treino de cada (camada, fold).
- **Sonda:** regressão ridge linear em forma fechada, com pesos de classe balanceados (como o
  `class_weight=balanced` do A1).
  - Grade de regularização: α = (soma dos pesos) × 10^k, k ∈ {−6; −5,5; …; 2} (17 valores).
  - α é escolhido na validação do fold; em empate, fica o menor α.
  - A fração de escolhas na borda da grade é reportada.
  - Por que ridge:
    - é exata (sem avisos de convergência);
    - permite uma grade larga, de 8 ordens de grandeza, o que evita a brecha G1 nas sondas;
    - cabe na CPU para 13 camadas × 5 folds × 8 tarefas.
  - Não é o estimador do A1. A comparação com o A1 na última camada é uma **ponte descritiva**.
- **Tarefas de identificação** (macro-F1; seleção por macro-F1 de validação):
  - `src6`: 6 fontes;
  - `prov5`: tarefa principal do E1, com MuMiN-PT e Selau fundidos em "claims";
  - `genre3`: notícia (Fake.br), mensagem (COVID19.BR, FakeWhatsApp.BR) e alegação (MuMiN-PT, Selau),
    os grupos de gênero de `splits.platform_groups`. É o análogo auditado do `source_type` do
    pré-projeto. O LLM4BR-300 fica fora por ter gênero misto;
  - `pair`: COVID19.BR × FakeWhatsApp.BR (distinção fina dentro do mesmo gênero);
  - `control`: **tarefa de controle** (Hewitt & Liang, 2019, adaptada ao nível do documento): os
    rótulos de `src6` embaralhados entre itens, com semente `derive_seed(seed, "a2", "control")`,
    fixos por item e com a mesma distribuição marginal. Sob o split agrupado, o esperado é o acaso
    (≈ 0,12–0,17 de macro-F1 para as proporções das fontes).
- **Tarefas ligadas à veracidade** (só L0; AUROC no RG agrupado, decomposto como na T2):
  - `veracity`: sonda-detector com o rótulo verdadeiro; seleção por AUROC de validação;
  - `b4r`: rótulos permutados dentro da fonte com **a mesma permutação** do B4 do A1 (mesma semente do
    fold do E2 principal); seleção por AUROC de validação contra os rótulos permutados;
  - `b2r`: regressão da taxa de falsas da fonte no treino (π_s), isto é, o "prior esperado da fonte"
    que o B2 estima; sem pesos; seleção por erro quadrático médio de validação;
  - derivados por camada: PSR_ℓ(B4r) = (AUROC_b4r − 0,5) / (AUROC_veracity − 0,5), e o mesmo para
    B2r. O 0,5 é o AUROC do B0, que é constante.
- **Seletividade** (H5a·C): macro-F1(`src6`) − macro-F1(`control`), por camada, em L0.
- **Omissões em relação ao pré-projeto, declaradas:**
  - **MDL** (Voita & Titov, 2020). Exige sondas probabilísticas com hiperparâmetros fixos, o que
    acrescentaria graus de liberdade. Além disso, com sonda linear de 768 dimensões e ~32 mil exemplos
    por treino, a preocupação de capacidade que motiva o MDL é pequena;
  - **sonda MLP no perfil por camada.** O MLP entra só no teste de recuperação residual após o
    apagamento (§2.3);
  - **INLP.** O LEACE dá o apagamento linear exato em forma fechada; o INLP seria a alternativa
    iterativa.

### 2.2 Tensão E1 × E2 (T1, T2, T3)

**T1 — custo de rótulo dos erros de identificação** (E1, prov5, folds somados; L0 e L4; as duas
representações).
- Um erro que troca a fonte *a* por *b* custa |π_a − π_b|, com π = taxa de falsas da classe no corpus
  auditado. Para "claims", π vem de MuMiN-PT e Selau juntos.
- Medidas balanceadas por classe, como o macro-F1:
  - erro Ē, a média por classe verdadeira de 1 − acerto;
  - custo Γ, a média por classe de Σ_b (n_ab / n_a)·|π_a − π_b|;
  - custo por erro κ = Γ / Ē.
- IC 95% por bootstrap por linha: cada classe verdadeira é reamostrada como uma multinomial com as
  proporções da sua linha. As matrizes não identificam o item, então as reamostras das duas
  representações são independentes; o IC da diferença fica **conservador**.
- Diferenças: BERT − TF-IDF.

**T2 — AUROC em pares dentro/entre fontes** (RG agrupado; F1, B1, B2, B4; as duas representações;
mesmas reamostras):

  AUROC = w_dentro·AUC_dentro + w_entre·AUC_entre

- AUC_dentro só usa pares (falsa, verdadeira) da mesma fonte: é o AUROC intrafonte agregado.
- AUC_entre só usa pares de fontes diferentes.
- Os pesos são fixos, dados pelo número de pares.
- Medidas:
  - a diferença BERT − TF-IDF de cada componente;
  - a fração da diferença de AUROC que vem dos pares entre fontes:
    `share_between = w_entre·ΔAUC_entre / ΔAUROC`.

**T3 — perfil por camada** (E4.1, L0). Contrastes pré-especificados entre a última camada e a camada 0
(saída da camada de embeddings, não contextual: a representação mais próxima de um saco de subpalavras).
Cada contraste tem IC por reamostras pareadas entre camadas. A camada de máximo é reportada sem IC,
porque escolher o máximo enviesa o IC.

### 2.3 E4.3 — apagamento linear da fonte (H5b·C)

- **Representação:** a do detector do A1 (L0, última camada, padronizada no treino do fold).
- **Protocolos e reajuste:** RG (5 folds) e LODO (6 folds). O detector é reajustado com o procedimento
  do A1: regressão logística balanceada, C ∈ {0,01; 0,1; 1}, mesma semente do fold.
- **Apagadores**, ajustados só no treino de cada fold e aplicados como x' = x − E (x − μ):
  - **LEACE condicional (principal).** E = W⁺ U Uᵀ W, com:
    - W = Σ_XX^(−1/2);
    - U uma base ortonormal do espaço coluna de W·[Σ_XS|falsa, Σ_XS|verdadeira], ou seja, as
      covariâncias cruzadas entre a representação e a fonte (one-hot das fontes do treino) **dentro**
      de cada classe de rótulo.

    O resultado zera a covariância cruzada com a fonte em cada classe (f(X) ⊥ S | Y, linearmente;
    pré-projeto §7.3) com um único mapa, que não depende do rótulo no teste. É a solução de menor
    distorção do LEACE sob essas restrições. O posto apagado é ≤ 2(K − 1).
  - **LEACE marginal (secundário, descritivo).** Usa Σ_XS sem condicionar. Ilustra o alerta de Kumar
    et al. (2022): com fonte e rótulo correlacionados, o apagamento marginal também remove veracidade.
  - **Controle aleatório (validade).** Apaga direções aleatórias com o mesmo posto do condicional, no
    espaço branqueado e com a mesma forma. São 5 sorteios por fold, com semente
    `derive_seed(seed, "a2", "erasure", "random", protocolo, fold, r)`.
- **Estatística do H5b·C**, nos mesmos itens e com a mesma convenção do H3a:
  - fontes elegíveis: as do H3a (≥ 50 itens por classe);
  - métrica: macro-F1 dentro da fonte, limiar 0,5;
  - para cada fonte *s*:

    `D_s = [F1_RG,orig(s) − F1_RG,apag(s)] − [F1_LODO,orig(s) − F1_LODO,apag(s)]`

    ou seja, a queda dentro da distribuição (RG) menos a queda fora dela (LODO);
  - D é a média de D_s sobre as fontes elegíveis;
  - IC por bootstrap dentro de cada fonte, estratificado por rótulo, com semente
    `derive_seed(seed, "a2", "h5b", s)`; as médias são combinadas pelo índice da reamostra;
  - para o controle aleatório, D é a média sobre os sorteios.
- **Descritivos:**
  - versão com AUROC;
  - RG agrupado antes e depois do apagamento (AUROC total, dentro e entre fontes; macro-F1);
  - LODO por fold;
  - fonte residual **dentro de cada classe de rótulo** no teste do RG:
    - sonda ridge linear sobre orig, condicional e marginal;
    - MLP com 256 unidades e parada antecipada sobre orig e condicional. Mede o que sobra para um
      leitor não linear, alerta de Elazar & Goldberg (2018).

### 2.4 Brechas do A1 (G1–G3)

- **G1 — grade de C estendida.** O A1 é refeito com C ∈ {0,0001; 0,001; 0,01; 0,1; 1}, e todo o resto
  é idêntico (código das famílias, folds, sementes, padronização, estimadores).
  - Escopo:
    - E1: as tarefas × níveis que decidem H1a–H1e;
    - E2: RG e LODO com F1, B2 e B4. B0 e B1 não dependem de C e vêm do A1.
  - As decisões H1a–H1e, H2 e H3a são reaplicadas pelo **avaliador congelado**, sem alteração.
- **G2 — AUROC no LODO por fold.** Cada fold do LODO testa uma única fonte, então o AUROC por fold é
  intrafonte e é a leitura correta de "ordenação fora da fonte". Pede-se:
  - a diferença pareada BERT − TF-IDF por fold, com IC (bootstrap estratificado por rótulo, semente
    `derive_seed(seed, "a2", "g2", fold)`);
  - a média sobre os folds elegíveis do H3b (≥ 50 por classe).

  O AUROC das predições agrupadas do LODO mistura escores de seis modelos e passa a ser declarado
  **não interpretável** como capacidade de ordenação.
- **G3 — truncamento.** H2, H3a, H3b e H3c são reaplicadas pelo avaliador congelado só aos itens cujo
  texto L0 coube inteiro em 512 tokens, nas duas representações e no mesmo subconjunto.

## 3. Hipóteses, critérios e regras de leitura

### 3.1 Hipóteses com decisão (aplicação mecânica por `provbias.e4.report`)

| ID | Estatística | Suportada se | Refutada se | Validade |
|---|---|---|---|---|
| H5a·C | máximo, entre as 13 camadas de L0, da seletividade macro-F1(src6) − macro-F1(controle) | ≥ 0,30 | < 0,05 | macro-F1 máximo do controle ≤ 0,25; senão, inconclusiva |
| H5b·C | D (LEACE condicional), média sobre as fontes elegíveis | D ≥ δ **e** IC inf > 0 | IC sup < δ (efeito diferencial menor que δ, nulo ou invertido) | controle aleatório com \|D\| ≥ δ e IC excluindo 0 torna H5b·C inconclusiva |
| H5·C | conjunção, como no H5 do pré-projeto | H5a·C e H5b·C suportadas | alguma refutada | — |

δ = 0,02 de macro-F1 é o menor efeito diferencial de interesse. Os limiares de H5a·C vêm do
pré-projeto: "seletividade ≥ 0,3" e "≈ 0" operacionalizado como < 0,05.

### 3.2 Leituras pré-registradas da tensão (direção com IC; sem limiar de magnitude)

- **P1 (T1, L0 e L4).** A explicação "grossa" prevê que os erros a mais do BERT sejam menos relevantes
  para o rótulo: κ menor. As leituras são avaliadas em ordem:
  - "favorável forte": IC de ΔΓ < 0 (o BERT erra **menos** na partição relevante, apesar de errar
    mais a fonte exata);
  - "favorável": IC de Δκ < 0;
  - "contrária": IC de Δκ > 0;
  - "não favorável": caso contrário.

  L0 é a leitura principal, porque o E2 usa L0.
- **P2 (T2; B4 principal e B2).**
  - "favorável": IC de ΔAUC_entre > 0 **e** `share_between` ≥ 0,5 (a vantagem do BERT nos modelos de
    proveniência vem da ordenação entre fontes);
  - "contrária": IC de ΔAUC_entre < 0;
  - "não favorável": caso contrário.

  Leitura complementar, para cada representação: se o IC de AUC_dentro(B4) ficar acima de 0,5, então
  "o B4 ordena itens dentro da fonte acima do acaso". Isso significa que o modelo treinado sem relação
  conteúdo–rótulo dentro das fontes aproveita traços que acompanham a veracidade entre fontes e que
  também a acompanham dentro delas. É uma ressalva de interpretação do PSR, nas duas representações.
- **P3 (T3, L0).** Contrastes da última camada menos a camada 0:
  - "favorável": IC de Δ macro-F1(prov5) < 0 **e** IC de Δ AUROC(b4r) > 0 (a contextualização perde
    identificação fina e ganha proveniência relevante ao rótulo);
  - "contrária": o oposto, com os dois IC excluindo 0;
  - "mista": caso contrário.

### 3.3 Regras de leitura das brechas

- **G1 e G3.** As decisões confirmatórias continuam sendo as do A1. Se uma decisão mudar, ela é
  reportada como "sensível à grade" ou "sensível ao truncamento", com as duas estimativas. Em G1,
  também se reporta a fração de C escolhidos fora da grade do A1 e se o novo extremo, C = 0,0001, é
  escolhido.
- **G2.** "Ordenação fora da fonte melhor ou pior com BERT" só se afirma se o IC da média das diferenças
  por fold excluir 0. Caso contrário, é "compatível com igualdade". Esta passa a ser a leitura de AUROC
  do LODO na dissertação.

## 4. Plano de análise

- **Bootstrap:** 1.000 reamostras. Estratos fonte × rótulo nas medidas agrupadas e rótulo dentro de
  fonte ou fold nas medidas por fonte/fold. IC percentil de 95%.
- **Sementes:** sempre derivadas por nome:
  - `("a2", "probe", nível)`;
  - `("a2", "t1", rep, nível)`;
  - `("a2", "t2", "RG")`;
  - `("a2", "g2", fold)`;
  - `("a2", "h5b", fonte)`;
  - `("a2", "erasure", "RG")`;
  - `("a2", "control")`;
  - aleatórias do apagamento, ver §2.3.
- **Seleção de modelo:** exclusivamente na validação ID de cada fold.
- **Relato completo:** todas as camadas, tarefas, folds e variantes são reportados.

## 5. Verificações (antes de interpretar; falha = não interpretar e registrar)

- **V1.** O detector original recalculado no E4.3 reproduz as predições do A1 em todos os folds de RG e
  LODO: diferença máxima ≤ 10⁻¹².
- **V2.** Após o LEACE condicional, a covariância cruzada intraclasse no treino fica ≤ 10⁻⁶ (o valor antes
  do apagamento também é reportado). O posto de cada apagador é reportado.
- **V3.** Na grade estendida, todo fold cujo C escolhido pertence à grade do A1 reproduz o A1
  exatamente: macro-F1 do E1 e escores do E2 com diferença ≤ 10⁻¹².
- **V4.** A tarefa de controle fica perto do acaso: macro-F1 máximo ≤ 0,25. Esta é a validade do H5a·C.
- **V5.** Na T2, a decomposição reproduz o AUROC (identidade ≤ 10⁻⁹). O B1 tem AUC_dentro ≈ 0,5: é
  constante por fonte dentro de cada fold, e o desvio vem só de agrupar folds com priores de treino
  ligeiramente diferentes.
- **V6.** Ponte: a sonda na última camada fica próxima dos estimadores do A1 (descritivo; diferenças
  esperadas pelo estimador e pelo float16).

## 6. Exclusões, execução e regras de parada

- Nenhum fold, camada ou tarefa é descartado por desempenho. Falhas técnicas são registradas e o
  passo é reexecutado com as mesmas sementes.
- **Ordem de execução:** `a2-probe`, `a2-tension`, `a2-erasure`, `a2-cgrid` e `a2-report`, todos pelo
  CLI com manifesto e registrados no DVC. Os folds rodam em paralelo (4 processos), sem efeito nos
  resultados: cada fold tem semente própria.
- **Custo estimado em CPU:** 3–4 h no total.

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| 2026-12-01 | A verificação V3 falhou para o **B2** na grade estendida (G1): com o mesmo C do A1, os escores diferem em até 0,047, e num fold o C muda por quase-empate. V3 passou para o E1 (0,0) e para F1 e B4 (≤ 10⁻¹⁵). | Causa diagnosticada e confirmada depois da execução (`results/encoders/bertimbau_base/a2/diagnostics/`). O B2 é o único modelo `lbfgs` multinomial, e o `a2-cgrid` rodou em processos paralelos com 1 thread de BLAS, contra 4 no A1. Refeito com 4 threads, o B2 reproduz o A1 exatamente; com 1 thread, reproduz a diferença observada. | O B2 da grade estendida não é interpretado. As decisões de G1 (H1a–H1e, H2 com B4, H3a com F1) não dependem do B2 e seguem interpretáveis. Nenhuma outra verificação de reprodução do A1 depende de BLAS (F1 e B4 usam `liblinear`). As análises novas (ridge, LEACE, MLP) usam BLAS e se reproduzem com a mesma configuração de threads: `a2-probe` e `a2-tension` em processo único com 4 threads; `a2-erasure` e `a2-cgrid` em 4 processos com 1 thread cada. |

## 8. Congelamento

O adendo é congelado pelo assistente de pesquisa (Claude) por delegação explícita do discente (Kauan
Divino Pouso Mariano, mensagem de 01/12/2026: "a orientadora deu o aval de prosseguir … pode fazer o
Estudo 4 (análise camada por camada), nesta máquina, sem nova extração … mantendo sempre o mesmo rigor
metodológico e científico, e aproveitando para tentar fechar brechas que podem ter ficado"). O aval da
orientadora para prosseguir foi comunicado pelo discente. Uma revisão formal deste texto pela
orientação, se houver, será registrada na §7. O commit e os hashes ficam em `preregistro_A2.yaml`.
