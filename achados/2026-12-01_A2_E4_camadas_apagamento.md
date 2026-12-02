# Adendo A2 — Estudo 4 com o BERTimbau congelado (camadas e apagamento) e brechas do A1

- **Data:** 2026-12-01.
- **Modo:** confirmatório. Adendo A2 congelado no commit `87b74ac`, estado em `2fadce5`; todas as
  etapas rodaram em `2fadce5` com árvore limpa e foram registradas no DVC.
- **Pré-registro:** [projeto/preregistro_A2.md](../projeto/preregistro_A2.md).
- **Resultados:** `results/encoders/bertimbau_base/a2/{probe,tension,erasure,cgrid,report}/` (todos com
  `_run.json`). Figura: `a2/probe/fig_probe_layers.png`.
- **Decisões:** aplicadas mecanicamente por `provbias.e4.report`. As brechas G1 e G3 reaplicam o
  avaliador **congelado** do E1/E2.
- **Desvios:** um. A verificação V3 falhou só para o B2 (número de threads de BLAS no `lbfgs`); o B2 da
  grade estendida não é interpretado. Ver o pré-registro A2, §7, e `a2/diagnostics/`.
- **Escopo:** encoder **congelado** e detector linear do A1; nenhuma extração nova (usa as médias por
  camada já salvas). O H5 do pré-projeto fala de encoders ajustados; aqui vale para o congelado (·C).
  O ajuste fino fica para o adendo A3.

## Resumo das decisões e leituras

| Item | Resultado | Critério | Decisão / leitura |
|---|---|---|---|
| **H5a·C** — a fonte é linearmente recuperável além da tarefa de controle | seletividade máxima **0,492** [0,486; 0,497] (camada 10); controle 0,10 | ≥ 0,30 / < 0,05; controle ≤ 0,25 | **suportada** (esperada pelo A1) |
| **H5b·C** — apagar a fonte afeta mais o ID que o OOD | D = **0,028** [0,019; 0,036]; controle aleatório −0,007 [−0,012; −0,003] | D ≥ 0,02 e IC inf > 0 | **suportada** |
| **H5·C** — conjunção (H5 do pré-projeto) | — | H5a·C e H5b·C | **suportada** |
| P1 — os erros de identificação do BERT pesam menos para o rótulo (T1) | L0: custo balanceado −0,008 [−0,014; −0,001] | §3.2 | L0 "favorável forte"; L4 "favorável" — **com ressalva**: a versão ponderada por item vai no sentido oposto |
| P2 — a vantagem do BERT nos modelos de proveniência vem da ordenação entre fontes (T2) | B4: 89% da diferença vem dos pares entre fontes; B2: a diferença vem dos pares dentro das fontes | §3.2 | B4 **favorável**; B2 **contrária** |
| P3 — as camadas profundas trocam identidade fina por proveniência relevante ao rótulo | tudo cresce com a profundidade | §3.2 | **mista** |
| G1 — grade de C estendida (até 0,0001) | estimativas do E1 mudam ≤ 0,009 em média; H2·B 0,577 (A1: 0,583) | as decisões mudam? | **nenhuma muda** |
| G2 — AUROC do LODO por fold (intrafonte) | BERT − TF-IDF: **−0,035** [−0,043; −0,026]; macro-F1 +0,020 [0,010; 0,029] | IC exclui 0 | **o BERT ordena pior dentro de fontes não vistas** |
| G3 — sem os 3,65% de textos truncados | H2·B 0,587; H3a·B 0,138; H3b·B 0,569 | as decisões mudam? | **nenhuma muda** (BERT e TF-IDF) |

Fontes: `report/report_a2.md`, `probe/probe_report.md`, `tension/tension_report.md`,
`erasure/erasure_report.md`, `cgrid/cgrid_report.md`.

## Achado 1 — Apagar a fonte desloca o detector de "qual coleção" para "qual item" (H5b·C)

O LEACE condicional removeu da entrada do detector do A1 a covariância com a fonte dentro de cada
classe de rótulo. Isso apagou 10 das 768 dimensões no RG e 8 no LODO. Depois, o detector foi reajustado
com o mesmo procedimento do A1.

- **No RG, o desempenho agregado cai, mas por um motivo específico** (`erasure/erasure_rg_pooled.md`):

  | Detector (RG agrupado) | AUROC | entre fontes | **dentro das fontes** | macro-F1 |
  |---|---|---|---|---|
  | original (A1) | 0,851 | 0,874 | 0,781 [0,774; 0,788] | 0,742 |
  | **LEACE condicional** | 0,808 | 0,810 | **0,801** [0,794; 0,807] | 0,714 |
  | LEACE marginal | 0,791 | 0,791 | 0,790 | 0,688 |
  | controle aleatório (mesmo posto) | 0,849 | 0,872 | 0,778 | 0,741 |

  A queda vem toda da ordenação **entre** fontes (0,874 → 0,810). A ordenação **dentro** das fontes,
  que é a que mede veracidade sem ajuda da proveniência, **melhora** (0,781 → 0,801). O controle
  aleatório não muda nada, o que mostra que o efeito é das direções da fonte e não da perda de
  dimensões.
- **Fora da distribuição, o detector melhora** (`erasure/erasure_lodo_by_fold.md`). O AUROC por fonte
  retirada sobe em 5 de 6 fontes:
  - COVID19.BR: 0,627 → 0,757;
  - Fake.br: 0,738 → 0,771;
  - FakeWhatsApp.BR: 0,578 → 0,629;
  - MuMiN-PT: 0,773 → 0,825;
  - Selau: 0,569 → 0,626;
  - a exceção é o LLM4BR-300: 0,934 → 0,878.

  Na média das cinco fontes elegíveis, o AUROC passa de 0,689 para 0,732. É uma média descritiva, sem IC
  pré-registrado, e fica acima da do TF-IDF original (0,724, ver G2).
- **Estatística pré-registrada.** Na média sobre as fontes, a queda dentro da distribuição foi −0,009 e
  a queda fora foi −0,037; os dois sinais negativos indicam que o macro-F1 melhorou nos dois casos,
  mais fora da distribuição. A diferença D = 0,028 [0,019; 0,036] passa o critério (≥ 0,02, IC > 0).
  Por fonte:
  - Fake.br: +0,127;
  - Selau: +0,045;
  - COVID19.BR: +0,030;
  - FakeWhatsApp.BR: −0,024;
  - LLM4BR-300: −0,041.

  **Leitura honesta:** o H5 do pré-projeto pedia que o apagamento afetasse "mais o ID que o OOD", e isso
  vale no sentido diferencial. Mas o mecanismo **não** é uma perda dentro da distribuição: é um **ganho
  fora dela**, maior que o pequeno ganho dentro.
- **O apagamento marginal confirma o alerta de Kumar et al. (2022).** Sem condicionar ao rótulo, ele
  remove também sinal de veracidade:
  - macro-F1 RG 0,688, contra 0,714 do condicional;
  - o LLM4BR-300 cai para AUROC 0,786 no LODO;
  - D em macro-F1 não passa o critério: 0,007 [−0,003; 0,016].
- **A fonte some para um leitor linear, não para um não linear** (`erasure/erasure_residual.md`;
  macro-F1 de fonte dentro de cada classe de rótulo, média dos 5 folds do RG):
  - sonda linear: 0,638 → **0,079**, no nível da tarefa de controle (≈ 0,10);
  - MLP: 0,683 → **0,633**.

  É o alerta de Elazar & Goldberg (2018): a informação continua presente de forma não linear, e um
  detector não linear poderia reaprendê-la.

**Interpretação.** No detector linear sobre o BERTimbau congelado, a proveniência funciona como atalho
no sentido estrito:
- ajuda a ordenar coleções inteiras dentro da distribuição;
- atrapalha a ordenação de itens dentro de cada coleção;
- atrapalha a transferência para coleções novas.

É a primeira evidência **intervencional** do projeto (não só correlacional) de que o detector **usa** a
proveniência e de que esse uso prejudica a generalização.

## Achado 2 — A tensão E1 × E2: o B4 do BERT ordena melhor as coleções, não os itens

O A1 deixou uma tensão: o BERTimbau congelado identifica pior a fonte exata (E1), mas os modelos que só
usam proveniência ficam melhores com ele (B2, B4).

- **T2 (decisiva).** A diferença de AUROC entre as representações foi decomposta em pares (falsa,
  verdadeira) da mesma fonte e de fontes diferentes. Só 24% dos pares são da mesma fonte
  (`tension/t2_diff.md`):

  | Modelo | ΔAUROC (BERT − TF-IDF) | Δ entre fontes | Δ dentro das fontes | Leitura |
  |---|---|---|---|---|
  | **B4** (permutação intrafonte) | +0,019 [0,016; 0,023] | **+0,022** [0,019; 0,025] | +0,009 [−0,001; 0,019] | 89% vem da ordenação **entre** coleções: P2 favorável |
  | **B2** (fonte inferida) | +0,015 [0,012; 0,019] | −0,006 [−0,009; −0,002] | **+0,081** [0,071; 0,090] | a vantagem vem de **dentro** das fontes: P2 contrária |
  | F1 (detector) | −0,005 [−0,009; −0,001] | −0,005 [−0,009; −0,002] | −0,005 [−0,012; 0,002] | iguais dentro das fontes |

  - **Para o B4,** que é o baseline do H2, a explicação "grossa" se confirma. O modelo treinado sem
    nenhuma relação conteúdo–rótulo dentro das fontes ordena as coleções pela taxa-base melhor com o
    BERT (AUROC entre fontes 0,791 contra 0,768), embora o BERT erre mais a identidade exata. Como
    referência, o B1, que conhece a fonte declarada, chega a 0,839 nos pares entre fontes.
  - **Para o B2,** a história é outra. O B2 do TF-IDF ordenava **abaixo do acaso** dentro das fontes
    (0,424), e o do BERT fica neutro (0,505). A vantagem do B2 com BERT não vem de reconhecer melhor as
    coleções.
- **T1 (as matrizes de confusão do E1) não resolve sozinha** (`tension/t1_diff.md`). Na medida
  pré-registrada, balanceada por classe como o macro-F1, os erros do BERT pesam menos para o rótulo:
  - L0: custo −0,008 [−0,014; −0,001], com erro balanceado igual: −0,005 [−0,021; 0,012];
  - L4: custo por erro −0,034 [−0,055; −0,014].

  Mas, ponderado por item (dominado pelas alegações, 60% dos itens), o BERT troca alegações por outras
  fontes **mais** vezes que o TF-IDF: custo +0,008 [0,007; 0,010] em L0 e +0,013 [0,011; 0,015] em L4. A
  leitura P1 é favorável pelo critério pré-registrado, mas depende da ponderação. As matrizes vêm do
  LinearSVC por classe vencedora, não das probabilidades que o B2 e o B4 usam. Por isso a evidência
  decisiva é a T2, não a T1.

## Achado 3 — Dentro de cada fonte, os modelos "só de proveniência" ordenam ABAIXO do acaso

- **O padrão se repete nas duas representações e em todas as camadas.** O AUROC dentro das fontes
  (`tension/t2_auc_decomposition.md`, `probe/probe_metrics.md`) é:
  - B4: 0,428 [0,421; 0,436] com TF-IDF e 0,437 [0,429; 0,445] com BERT;
  - B4r e B2r (sondas) nas 13 camadas: 0,40–0,42.

  Os traços de texto que marcam as coleções com mais falsas (sobretudo as alegações checadas) são, dentro
  de cada coleção, **mais típicos dos itens verdadeiros**.
- **Consequências:**
  - **O PSR(B4) não é inflado por veracidade que vaze dentro das fontes.** A parte dentro das fontes do
    B4 é **negativa**, e o AUROC dele (0,70) é o saldo de uma ordenação forte entre coleções (0,77–0,79)
    com uma ordenação invertida dentro delas. A ressalva de interpretação do PSR prevista no
    pré-registro A2 (§3.2) não se aplica: o B4 não "aproveita veracidade".
  - **Isso explica o Achado 1.** Um detector que dá peso às direções da proveniência empurra a
    ordenação dentro da fonte no sentido errado. Removê-las melhora essa ordenação (0,781 → 0,801).
  - **O mecanismo textual ainda é desconhecido.** Que traços produzem a inversão é pergunta para o E3
    (intervenções por artefato).

## Achado 4 — Perfil por camada: tudo cresce com a profundidade, mas a veracidade cresce mais

Sonda ridge com o RG agrupado, da camada 0 (saída da camada de embeddings, não contextual) à 12
(`probe/probe_contrasts.md`):

| L0 | camada 0 | camada 12 | Δ (12 − 0) [IC 95%] |
|---|---|---|---|
| proveniência prov5 (macro-F1) | 0,616 | 0,682 | +0,066 [0,061; 0,071] |
| par COVID19.BR × FakeWhatsApp.BR | 0,888 | 0,924 | +0,036 [0,028; 0,043] |
| gênero (3) | 0,868 | 0,908 | +0,040 [0,037; 0,044] |
| sonda-detector (AUROC) | 0,792 | 0,853 | **+0,061** [0,057; 0,065] |
| B4r (AUROC) | 0,685 | 0,701 | +0,016 [0,014; 0,019] |
| **PSR com B4r** | **0,633** | **0,570** | **−0,063** [−0,073; −0,054] |

- **P3 é "mista".** Não há dissociação entre identidade fina e proveniência relevante ao rótulo ao longo
  das camadas: as duas crescem. Em L4, o par WhatsApp fica estável (0,921 → 0,920) e prov5 sobe
  (0,586 → 0,632).
- **A contextualização acrescenta mais veracidade que proveniência.** A fração do desempenho alcançável
  só com proveniência é **máxima na camada não contextual** (0,63) e mínima perto da camada 10 (0,55). A
  média de embeddings de subpalavras, a representação mais "lexical", é a mais dominada pelo atalho.
- **Validade.** A tarefa de controle fica no acaso em todas as camadas (0,096–0,103), e a seletividade
  fica entre 0,42 e 0,49 em L0 e entre 0,39 e 0,44 em L4.
- **Ponte com o A1** (`report/bridge_a1.md`):
  - na última camada, a sonda reproduz o detector (AUROC 0,853 contra 0,851), o B4 (0,701 contra 0,705)
    e o B2 (0,707 contra 0,719);
  - para identificação multiclasse, a ridge é **mais fraca** que o LinearSVC: prov5 0,682 contra 0,758.
    Os valores absolutos de identificação no perfil são, portanto, conservadores; as comparações entre
    camadas usam a mesma sonda.

## Brechas do A1 — fechadas

- **G1 — borda da grade de C: não afetava as conclusões** (`cgrid/`).
  - **E1:** com C até 0,0001, metade dos ajustes escolheu um C abaixo da grade do A1, mas as
    estimativas quase não mudaram. As decisões são as mesmas.

    | Hipótese | A1 | Grade estendida |
    |---|---|---|
    | H1a·B | 0,699 | 0,697 |
    | H1b·B (mín.) | 0,646 | 0,651 |
    | H1c·B | 0,921 | 0,920 |
    | H1d·B | 0,535 | 0,536 |
    | H1e·B | 0,454 | 0,463 |

    Só no H1e (L5) o novo extremo (C = 0,0001) foi escolhido nos 5 folds. O ganho foi de +0,009, longe
    do limiar de 0,60. A desvantagem do BERT no E1 **não** era artefato da grade.
  - **E2:** o detector manteve os mesmos C e reproduziu o A1 exatamente, e o H3a·B ficou igual
    (0,135). O B4 passou a escolher C = 0,001 em 10 de 11 folds, e o H2·B ficou em 0,577
    [0,564; 0,588] (A1: 0,583), ainda suportado.
- **G2 — AUROC do LODO: a vantagem "agrupada" do BERT era artefato de agregação**
  (`tension/g2_lodo_mean.md`). Cada fold do LODO testa uma única fonte, então o AUROC por fold é
  intrafonte. Medido assim, o BERT congelado ordena **pior** dentro das fontes não vistas: −0,035
  [−0,043; −0,026], com perdas em COVID19.BR, FakeWhatsApp.BR, LLM4BR-300 e Selau e empate no Fake.br.
  Ao mesmo tempo, acerta mais o limiar: macro-F1 +0,020 [0,010; 0,029]. A leitura de AUROC no LODO passa
  a ser esta.
- **G3 — truncamento: irrelevante para as decisões.** Sem os 1.458 textos truncados (3,65%), as decisões
  ficam iguais nas duas representações:
  - BERT: H2·B 0,587, H3a·B 0,138, H3b·B 0,569;
  - TF-IDF: H2 0,534, H3a 0,194, H3b 0,588.

## Verificações

- **V1.** O detector original recalculado reproduz o A1: diferença máxima de 8 × 10⁻¹⁶.
- **V2.** Depois do LEACE condicional, a covariância intraclasse com a fonte vai de 0,31–0,42 para
  ≤ 7,5 × 10⁻¹⁰.
- **V3.** A grade estendida reproduz o A1 no E1 (diferença 0,0) e no F1 e B4 (≤ 10⁻¹⁵) quando o C
  coincide. **Falhou no B2.** A causa foi diagnosticada e confirmada: com 4 threads de BLAS o B2
  reproduz o A1 exatamente, com 1 thread não. O B2 da grade estendida não é interpretado (desvio
  registrado).
- **V4.** Tarefa de controle no acaso: máximo de 0,103.
- **V5.** A decomposição reproduz o AUROC exatamente, e o B1 tem AUC dentro das fontes de 0,5002.
- **Convergência.** Nenhum aviso no apagamento (88 ajustes). Na grade estendida, 6 avisos no E1 e
  nenhum no E2.
- **Sondas.** A regularização ficou na borda da grade em no máximo 3,1% das escolhas, exceto no gênero (22%, na
  borda de *menor* regularização, que equivale a mínimos quadrados) e no controle (14%, alvo aleatório).

## Interpretação para a dissertação

1. **O H5 vale para o encoder congelado.** A proveniência está codificada linearmente em todas as
   camadas, e removê-la da entrada do detector tem efeito diferencial: o detector perde a ordenação de
   coleções inteiras e ganha ordenação dentro das coleções e transferência para coleções novas. É o
   elo intervencional que faltava entre o E2 ("dá para acertar ~58% só com proveniência") e a
   conclusão "o detector **usa** a proveniência, e isso atrapalha".
2. **A tensão E1 × E2 se resolve.** Identificar a fonte exata (E1) e ordenar coleções pela taxa-base
   (o que o B4 explora) são capacidades diferentes. O BERTimbau congelado faz pior a primeira e melhor a
   segunda. Isso reforça que E1 e PSR devem ser reportados juntos.
3. **O PSR é uma medida conservadora quanto a vazamento dentro das fontes.** Os modelos só de
   proveniência ordenam dentro das fontes **abaixo** do acaso, nas duas representações.
4. **Fora da distribuição, a resposta depende da métrica.** O BERT congelado ordena pior que o TF-IDF
   dentro de fontes não vistas e acerta melhor o limiar. Sem a fonte (LEACE condicional), passa a
   ordenar melhor que o TF-IDF original (descritivo).
5. **Prévia de mitigação para o E6.** O LEACE condicional é um candidato barato, de forma fechada e sem
   GPU. Deve entrar no E6 com seleção de modelo cega ao OOD e com as ressalvas abaixo.

## Limitações

- **Só o encoder congelado e um detector linear.** O ajuste fino (A3) pode mudar tudo, sobretudo
  porque um detector não linear pode reaprender a fonte que o MLP ainda recupera (0,63).
- **H5a·C já era esperada pelo A1.** A parte informativa é H5b·C.
- **H5b·C é suportada por ganho fora da distribuição, não por perda dentro dela.** A formulação do
  pré-projeto ("afeta mais o ID") se cumpre no sentido diferencial, e o texto da dissertação deve
  descrever o mecanismo real.
- **A melhora no LODO e a comparação com o TF-IDF depois do apagamento são descritivas.** Elas não eram
  estatísticas pré-registradas com IC. O LLM4BR-300 (294 itens) piora.
- **A sonda ridge é mais fraca que o LinearSVC para identificação multiclasse** (−0,08 em prov5 na
  última camada). Os valores absolutos do perfil por camada são conservadores.
- **A T1 depende da ponderação** (balanceada × por item). Usa classes vencedoras do LinearSVC, e o IC
  da diferença não é pareado (conservador).
- **Uma semente por fold**, como no A1.
- **O B2 só se reproduz com o mesmo número de threads de BLAS**, que os manifestos ainda não registram
  (desvio do A2).
- **Figura:** nos dois primeiros painéis de `fig_probe_layers.png`, a legenda cobre a linha da tarefa
  de controle (cosmético; os valores estão nas tabelas).

## Execução (registro operacional)

- **Ordem.** O pré-registro foi congelado antes de qualquer análise com rótulos reais. Antes disso só
  houve medições de tempo com dados sintéticos e com um alvo sem rótulo (faixas de comprimento) e
  testes sintéticos.
- **Execução.** Duas cadeias em paralelo pelo CLI, em `2fadce5`, com árvore limpa:
  - sondas (65 min) e tensão (3 min);
  - apagamento (98 min, 4 processos) e grade estendida (74 min, 4 processos).

  O relatório rodou em seguida. Tudo foi registrado com `dvc commit`, e `dvc status` está limpo.
- **Falha de V3 (B2).** Foi detectada no relatório da grade. O diagnóstico (script versionado em
  `a2/diagnostics/`) foi feito depois da execução, e o desvio registrado antes da redação destes achados.

## Próximos passos sugeridos

1. **Adendo A3 (ajuste fino; Kaggle/Colab).** Repetir o E4 nas camadas do modelo ajustado com o mesmo
   código (`provbias.e4`). A pergunta central do H5 passa a ser se o ajuste para veracidade **aumenta**
   a codificação de proveniência em relação ao congelado (H5·C como referência).
2. **E3.** Descobrir que traços produzem a inversão dentro das fontes (Achado 3) e a ordenação entre
   coleções que o B4 explora.
3. **E6.** Pré-registrar o LEACE condicional como método de mitigação, com seleção cega ao OOD e
   detector não linear para testar o resíduo.
4. **Manutenção.** Registrar o número de threads de BLAS nos manifestos. Isso muda
   `provbias.utils`, que é dependência de todos os estágios, então deve ser feito num commit de
   manutenção planejado.
5. **Revisão formal pela orientação** dos textos do A1 e do A2.
