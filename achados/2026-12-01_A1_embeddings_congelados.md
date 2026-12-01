# Adendo A1 — E1 e E2 com embeddings congelados do BERTimbau-base

- **Data:** 2026-12-01 · **Modo:** confirmatório (adendo A1 congelado no commit `a244d98`, estado em
  `bdc39ba`; E1/E2 executados em `bdc39ba` com árvore limpa)
- **Resultados:** `results/encoders/bertimbau_base/{e1,e2/main,e2/sensitivity/S1–S4,compare,consistency}/`
  (todos com `_run.json`) · figuras em `results/encoders/bertimbau_base/compare/`
- **Decisões:** aplicadas mecanicamente pelo **mesmo** avaliador congelado do E1/E2
  (`provbias.experiments.hypotheses`, critérios de `params.yaml → hypotheses`, sem alteração)
- **Desvios:** um técnico, sem efeito analítico (adendo §7: verificação de consistência versionada)
- **Escopo:** detector **linear** sobre a média da última camada do BERTimbau-base **congelado**
  (512 tokens). Não houve ajuste fino (exige GPU; fica para um adendo futuro).

## Resumo das decisões

| Hipótese | BERTimbau congelado | TF-IDF (referência) | Critério | Decisão ·B |
|---|---|---|---|---|
| H1a·B — fonte identificável em L4 (5 classes) | macro-F1 0,699 (DP 0,010) | 0,792 | ≥ 0,80 / < 0,50 | **inconclusiva** |
| H1b·B — identificável dentro de cada rótulo | só falsas 0,646; só verdadeiras 0,865 | 0,704; 0,911 | ambas ≥ 0,80 | **inconclusiva** |
| H1c·B — par COVID19.BR × FakeWhatsApp.BR | 0,921 | 0,975 | ≥ 0,75 | **suportada** |
| H1d·B — MuMiN-PT × Selau (exploratória) | 0,535 | 0,635 | — | exploratória |
| H1e·B — sobrevive sem comprimento/posição (L5) | 0,454 | 0,494 | ≥ 0,60 / < 0,40 | **inconclusiva** |
| H2·B — PSR(B4, AUROC), RG agrupado | **0,583** [0,570; 0,594] | 0,521 | ≥ 0,50 e IC inf ≥ 0,35 | **suportada** |
| H3a·B — queda RG → LODO (média de 5 fontes) | 0,135 | 0,179 | ≥ 0,15 / < 0,05 | **inconclusiva** |
| H3b·B — algum fold OOD com AUROC < 0,5 | menor AUROC elegível 0,569 | 0,588 | Holm, α = 0,05 | **não suportada** |
| H3c·B — vazamento do split ingênuo (R − RG) | +0,006 [0,003; 0,008] | +0,030 | descritiva | inflação quase some |

Fontes: `e1/hypotheses_e1.md`, `e2/main/hypotheses_e2.md`.

## Achado principal — a dependência de proveniência não é um artefato do TF-IDF

- **H2·B suportada.** Com embeddings congelados, **58%** do ganho de AUROC do detector sobre o trivial
  é alcançável por um modelo que não pode aprender a relação conteúdo–rótulo dentro das fontes (B4).
  Pela regra de leitura pré-registrada (adendo §3, regra 1), pode-se afirmar que **a dependência de
  proveniência não é específica do TF-IDF**.
- **É maior que no TF-IDF, não menor.** A diferença pareada é de **+0,062 [0,051; 0,073]** em
  PSR(B4, AUROC), e todas as seis medidas de PSR (B1, B2, B4 × AUROC, macro-F1) são maiores com
  embeddings, com IC excluindo 0 (`compare/compare_e2_psr_rg.md`):

  | Baseline | PSR AUROC: TF-IDF → BERT | Diferença [IC 95%] |
  |---|---|---|
  | B1 (fonte declarada) | 0,719 → 0,729 | +0,011 [0,002; 0,019] |
  | B2 (fonte inferida) | 0,570 → 0,622 | +0,052 [0,043; 0,063] |
  | B4 (permutação intrafonte) | 0,521 → 0,583 | +0,062 [0,051; 0,073] |

- **De onde vem a diferença.** O detector com embeddings é quase igual ao do TF-IDF no RG (AUROC
  0,851 vs 0,857; −0,005 [−0,009; −0,001]), mas os modelos que só têm acesso à proveniência ficam
  **melhores**: B4 tem AUROC 0,705 vs 0,686 (+0,019 [0,015; 0,023]) e B2 tem 0,719 vs 0,703
  (+0,015 [0,012; 0,019]) (`compare/compare_e2_detector.md`). A representação pré-treinada entrega
  ao classificador linear **mais** do sinal "de que tipo de coleção este texto vem" e **não mais**
  sinal de veracidade dentro de cada coleção.
- **Robusto nas sensibilidades.** H2·B é suportada nos quatro cenários. O cenário S4 (sem duplicatas
  entre fontes) também conta, embora nele o TF-IDF tenha ficado inconclusivo:

  | Cenário | PSR(B4, AUROC) BERT | TF-IDF | Δ macro-F1 médio (H3a) BERT | TF-IDF |
  |---|---|---|---|---|
  | principal | 0,583 | 0,521 | 0,135 | 0,179 |
  | S1 sem pt-PT | 0,647 | 0,598 | 0,152 | 0,189 |
  | S2 sem LLM4BR | 0,566 | 0,519 | 0,172 | 0,240 |
  | S3 com `label_alt` | 0,581 | 0,537 | 0,140 | 0,177 |
  | S4 sem duplicatas entre fontes | 0,561 | 0,499 | 0,136 | 0,182 |

- Figura: `compare/fig_psr.png`.

## E1 — a fonte continua no texto, mas o TF-IDF a recupera melhor

- Com embeddings congelados, a fonte ainda é identificada muito acima do acaso (0,20): macro-F1
  **0,758 em L0 e 0,699 em L4**. Mesmo com uma janela aleatória de 12 tokens (L5) e com entidades e
  números mascarados (L6), o macro-F1 fica em 0,454 e 0,428, mais que o dobro do acaso.
- O TF-IDF é melhor em **todas** as 15 combinações de tarefa × nível, em 73 de 75 folds
  (`compare/compare_e1.md`). As diferenças vão de −0,012 (só verdadeiras, L0) a −0,100
  (MuMiN-PT × Selau, L4). N-gramas lexicais capturam idiossincrasias de coleta, como fórmulas fixas,
  vocabulário de época e marcas de plataforma, que a média de uma representação contextual dilui.
- O padrão qualitativo do E1 se repete: as verdadeiras são mais identificáveis que as falsas (0,865
  vs 0,646 em L4), o par WhatsApp é quase separável (0,921) e MuMiN-PT × Selau fica perto do acaso
  (0,535), coerente com E0-F5.
- **H1a·B, H1b·B e H1e·B ficam inconclusivas**, mais longe dos limiares do que no TF-IDF. Pelo
  critério pré-registrado, **não** são refutadas.
- Figura: `compare/fig_e1_levels.png`.

> **Tensão a explorar (E4).** A representação congelada identifica **pior** a fonte exata (E1), mas
> serve **melhor** aos modelos de proveniência do E2 (B2, B4). Uma explicação compatível com os dois
> resultados, ainda não testada, é que os embeddings codificam bem propriedades **grossas** da coleta
> (gênero, registro, extensão: notícia × post × alegação curta), que bastam para prever a taxa-base
> do rótulo, e codificam pior as distinções finas entre fontes do mesmo gênero. A sondagem por camada
> (E4) pode testar isso: as médias de todas as camadas já estão salvas.

## E2 — desempenho fora da distribuição e vazamento

- **H3a·B inconclusiva (0,135; limiar 0,15).** Na média, a queda RG → LODO é **menor** que no TF-IDF
  (−0,044 [−0,053; −0,035]), mas o efeito é heterogêneo entre fontes (`compare/compare_e2_h3a_drops.md`):
  - COVID19.BR e FakeWhatsApp.BR caem metade do que caíam: 0,116 vs 0,253 e 0,098 vs 0,207;
  - Fake.br cai **mais**: 0,300 vs 0,207. Com a fonte no treino, o detector chega a AUROC 0,981
    nesse corpus, e cai para 0,738 quando o Fake.br sai do treino;
  - o LLM4BR-300 não cai (−0,008);
  - sem o LLM4BR (S2) e sem o pt-PT (S1), H3a·B passaria a suportada (0,172 e 0,152).
- **Desempenho do detector fora da fonte: sem vantagem consistente.** No LODO, o macro-F1 é um pouco
  maior com embeddings (média por fold 0,596 vs 0,581; agrupado +0,040 [0,035; 0,045]). Já o sentido
  da diferença de AUROC **depende da agregação**:
  - média por fold: 0,703 vs 0,730, menor com embeddings;
  - predições agrupadas: 0,574 vs 0,508, maior com embeddings.

  O AUROC agrupado do LODO mistura escores de seis modelos diferentes, um por fonte retirada, com
  calibrações diferentes. Por isso não deve ser lido como capacidade de ordenação dentro de uma
  fonte. Conclusão: **os embeddings congelados não generalizam claramente melhor para fontes não
  vistas.**
- **H3b·B não suportada.** Nenhum fold OOD ficou abaixo do acaso. O pior foi LODO/Selau, com AUROC
  0,569 [0,558; 0,580].
- **H3c·B: a inflação do split ingênuo quase desaparece**: +0,006 [0,003; 0,008], contra +0,030 no
  TF-IDF. Isso é coerente com a ideia de que a inflação do TF-IDF vem da memorização lexical de
  quase-duplicatas, que uma representação densa congelada com um classificador linear explora menos.
  É um resultado descritivo, sem critério de decisão.
- **Outros protocolos** (média por fold; descritivo, sem IC pareado): o macro-F1 do detector com
  embeddings é menor no LOPO (0,452 vs 0,473), praticamente igual no WP (0,625 vs 0,617) e maior no
  temporal T (0,779 vs 0,729) e no IF (0,803 vs 0,785) (`e2/main/e2_metrics_summary.md`).
- Figura: `compare/fig_h3a.png`.

## Verificações (todas OK)

- **Pareamento e reamostras** (`consistency/consistency_report.md`). Nos cinco cenários, as predições
  das duas representações cobrem exatamente as mesmas chaves (protocolo, fold, item). B0, B1 e B3
  são **idênticos** ao E2 com TF-IDF, assim como suas métricas e IC por fold (diferença máxima 0).
  Logo, as comparações usam os mesmos itens e as mesmas reamostras de bootstrap.
- **Embeddings** (`embed_verify/`). A recodificação isolada de 30 itens por nível reproduz as linhas
  armazenadas (diferença relativa ≤ 5 × 10⁻⁷), e a cobertura por nível é idêntica à do E1 com TF-IDF.
- **Estimadores.**
  - E2: nenhum aviso de não convergência em 100 folds × modelos.
  - E1: 18 avisos (LinearSVC), em 18 de 75 combinações fold × tarefa, metade em prov5 só falsas.
    Eles são contados sobre todos os C da grade, não só o escolhido.

## Interpretação para a dissertação

1. **O resultado central do E2 não depende da representação.** Trocar TF-IDF por um modelo de
   linguagem pré-treinado em português (congelado) **aumenta** a fração do desempenho alcançável só
   com proveniência, de ~52% para ~58%. O argumento "é só porque o modelo é lexical" não se sustenta
   para a família linear.
2. **Pré-treino não é antídoto para atalho de coleta.** A representação pré-treinada reduz o
   vazamento por quase-duplicatas (H3c) e suaviza a queda OOD em parte das fontes. Ainda assim, ela
   não aumenta a parcela de veracidade "dentro da fonte" no desempenho, e não generaliza claramente
   melhor para fontes novas.
3. **Identificar a fonte e usá-la como atalho são coisas diferentes.** O TF-IDF identifica melhor a
   fonte exata, mas o detector com embeddings depende mais de proveniência. Isso reforça que o PSR (E2)
   e a identificabilidade (E1) medem aspectos complementares e devem ser reportados juntos.

## Limitações

- **Só o encoder congelado com uma camada linear.** O ajuste fino (família F2) pode mudar a magnitude
  em qualquer direção. Esse é o próximo passo com GPU (Kaggle/Colab), com adendo próprio.
- **Borda da grade de C.** O menor valor da grade (C = 0,01) foi o escolhido na maioria dos folds:
  E1 em 59 de 75; detector do E2 em 36 de 56. Uma regularização mais forte poderia melhorar um pouco
  o desempenho dos embeddings, sobretudo no E1. A grade foi fixada a priori e vale igualmente para
  detector e baselines, mas a **magnitude** da desvantagem do E1 pode estar levemente superestimada.
- **Truncamento** em 512 tokens afeta 3,65% dos textos L0, concentrados no LLM4BR-300 (40%), no
  COVID19.BR (12%) e no FakeWhatsApp.BR (11%). L4 (minúsculas e sem acentos) está fora da
  distribuição de pré-treino de um modelo *cased* (adendo §2.5).
- O PSR depende da escolha do baseline de proveniência (B1, B2 e B4 dão 0,58–0,73).
- O AUROC agrupado do LODO não é comparável à média por fold (ver acima).

## Execução (registro operacional)

- **Extração.** ~6,5 h de CPU (i5-3570, 4 núcleos). Foi feita antes do congelamento, sem rótulos, e
  registrada no `dvc.lock` com `dvc commit`.
- **Primeira tentativa do E1/E2.** Falhou antes de qualquer análise: o DVC chamou o Python do sistema
  em vez do ambiente do projeto. Nada foi produzido.
- **Rodada que valeu.** E1 e E2 rodaram em paralelo pelo CLI, para usar mais de um núcleo, e foram
  registrados com `dvc commit`. O código, as sementes e as saídas são os mesmos de um `dvc repro`.
- **Reexecução acidental do E0.** Uma reexecução forçada do comparador (`dvc repro -f`, que refaz toda
  a cadeia a montante) rodou `acquire`, `build` e `audit` e foi interrompida no `splits`. O estado foi
  restaurado do `dvc.lock` e do cache. O `corpus.parquet` regenerado saiu **byte a byte idêntico** ao
  congelado (`31d69e03…`), o que é uma evidência indireta de reprodutibilidade do E0.
- **Manifesto do `build`.** Nunca tinha sido versionado: um padrão `build/` no `.gitignore` o
  escondia. O padrão foi corrigido, e o manifesto foi regenerado num commit limpo, com o
  `corpus_raw.parquet` idêntico.

## Próximos passos sugeridos

1. **E4 (sondagem por camada)** sobre as médias por camada já extraídas. Ele testa a tensão
   E1 × E2 acima e localiza em que camada a proveniência fica linearmente acessível. Roda em CPU.
2. **E3 (intervenções por artefato)** com as duas representações.
3. **Ajuste fino** do BERTimbau num adendo A2 (GPU do Kaggle/Colab, matriz reduzida: RG, LODO e
   uma semente por fold), reaproveitando o mesmo avaliador e a mesma comparação pareada.
