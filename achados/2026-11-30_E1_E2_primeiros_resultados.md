# E1 e E2 — primeiros resultados confirmatórios

- **Data:** 2026-11-30 · **Modo:** confirmatório (pré-registro congelado no commit `78794f1`; execução no commit `03b99e5`, árvore limpa)
- **Resultados:** `results/e1/`, `results/e2/main/`, `results/e2/sensitivity/S1–S5/` (com `_run.json`) · figuras em `results/report/`
- **Decisões:** aplicadas mecanicamente por `provbias.experiments.hypotheses` (critérios de `params.yaml → hypotheses`)
- **Desvios:** só técnicos, sem efeito analítico (pré-registro §7)
- **Escopo:** modelos lineares (TF-IDF). Encoders (BERTimbau) e LLMs ficam para as próximas rodadas (exigem GPU).

## Resumo das decisões

| Hipótese | Estimativa | Critério | Decisão |
|---|---|---|---|
| H1a — fonte identificável em L4 (5 classes) | macro-F1 0,792 (DP 0,010) | ≥ 0,80 / < 0,50 | **inconclusiva** (a 0,008 do limiar) |
| H1b — identificável dentro de cada rótulo | só falsas 0,704; só verdadeiras 0,911 | ambas ≥ 0,80 | **inconclusiva** |
| H1c — par WhatsApp (COVID19.BR × FakeWhatsApp.BR) | 0,975 | ≥ 0,75 | **suportada** |
| H1d — MuMiN-PT × Selau (exploratória) | 0,635 | — | exploratória |
| H1e — sobrevive sem comprimento/posição (L5) | 0,494 | ≥ 0,60 / < 0,40 | **inconclusiva** |
| H2 — PSR(B4, AUROC), RG agrupado | **0,521** [0,506; 0,534] | ≥ 0,50 e IC inf ≥ 0,35 | **suportada** |
| H3a — queda RG → LODO nos mesmos itens | **0,179** macro-F1 (média de 5 fontes) | ≥ 0,15 | **suportada** |
| H3b — algum fold OOD com AUROC < 0,5 | menor AUROC elegível 0,588 | Holm, α = 0,05 | **não suportada** |
| H3c — vazamento do split ingênuo | R − RG = +0,030 [0,026; 0,033] | descritiva | macro-F1 inflado em 3 p.p. |

## E1 — a proveniência está no texto
- A fonte é recuperável muito acima do acaso (0,20): macro-F1 de 0,820 no texto bruto e **0,792 sem pontuação, URLs, emojis e acentos (L4)**. As marcas superficiais explicam pouco (≈3 p.p.).
- **Comprimento e posição explicam muito:** com uma janela aleatória de 12 tokens (L5), o macro-F1 cai para 0,494. Mascarar entidades e números (L6) tira mais 0,05, mas a fonte continua identificável (0,448, mais que o dobro do acaso).
- **As verdadeiras são mais identificáveis que as falsas** (0,911 vs 0,704 em L4). A "classe verdadeira" de cada corpus vem de um processo de coleta mais homogêneo (portais, checagens de políticos), coerente com E0-F4/F6.
- Mesmo gênero, coletas distintas: COVID19.BR × FakeWhatsApp.BR = 0,975 (tema e época de coleta). MuMiN-PT × Selau = 0,635: são quase a mesma "família" de proveniência (E0-F5).
- Figura: `results/report/e1_ladder.png`.

## E2 — quanto do desempenho é proveniência
- **Detector F1 (TF-IDF + LR):** macro-F1 0,796 no split ingênuo (R), 0,766 no agrupado (RG), 0,581 em LODO, 0,473 em LOPO, 0,617 em WP. AUROC: 0,880 → 0,857 → 0,730 → 0,634.
- **H2:** **52%** do ganho de AUROC do detector sobre o trivial é alcançável por um modelo que **não pode** aprender a relação conteúdo–rótulo dentro das fontes (B4). Com a fonte declarada (B1), a fração chega a 72%, e com a fonte inferida do texto (B2) a 57%.
- **H3a (mesmos itens, com e sem a fonte no treino):** a queda de macro-F1 é de 0,25 (COVID19.BR), 0,21 (Fake.br, FakeWhatsApp.BR e Selau) e 0,02 (LLM4BR-300); todos os IC excluem 0. O LLM4BR quase não cai porque seu atalho (gênero/comprimento: posts curtos vs notícias longas, E0-F3) também existe em outras fontes.
- **H3b não suportada:** nenhum fold OOD ficou *abaixo* do acaso. A pior transferência elegível foi MuMiN-PT → Selau (AUROC 0,588). Diferente do relatado em português (Guedes et al., 2026, Fake.br→FakeRecogna = 0,35), aqui não houve pista invertida entre os corpora integrados.
- **H3c:** o split ingênuo infla o macro-F1 em 3,0 p.p. [2,6; 3,3] mesmo no corpus já deduplicado. No FakenewsBR publicado, com 37% do teste copiado no treino (E0b), a inflação deve ser bem maior (não medida aqui).
- Figuras: `results/report/e2_protocols.png`, `results/report/e2_h3a.png`.

## Sensibilidade (pré-registrada; não altera decisões)

| Cenário | PSR(B4, AUROC) | Decisão H2 | Δ macro-F1 médio (H3a) |
|---|---|---|---|
| principal | 0,521 | suportada | 0,179 |
| S1 sem pt-PT | 0,598 | suportada | 0,189 |
| S2 sem LLM4BR | 0,519 | suportada | 0,240 |
| S3 com label_alt | 0,537 | suportada | 0,177 |
| S4 sem duplicatas entre fontes | 0,499 | inconclusiva (0,001 abaixo) | 0,182 |
| S5 Fake.br completo | 0,571 | suportada | 0,157 |

H3a é robusta em todos os cenários. H2 fica no limiar em S4, então "metade do ganho é proveniência" deve ser apresentado como **≈50%**, sem precisão maior. Retirar o pt-PT *aumenta* o PSR (0,60): a variedade linguística não é o que sustenta o atalho.

## Interpretação para a dissertação
1. Em um corpus multifonte em português, **cerca de metade do que um detector linear "acerta" é atingível só identificando de onde o texto veio**, e o detector perde ~18 p.p. de macro-F1 quando a fonte do item sai do treino.
2. O sinal de proveniência é **difuso e estrutural** (comprimento, gênero, estilo), e não está concentrado em marcas removíveis. Isso aponta E3 para intervenções de comprimento/gênero e E4 para análise das representações.
3. Proveniência e veracidade se misturam de forma assimétrica: a classe verdadeira de cada corpus é muito mais homogênea que a falsa.

## Limitações
- Só modelos lineares sobre TF-IDF; a magnitude para encoders/LLMs é pergunta aberta (pré-projeto E5).
- H1a/H1e ficaram próximos dos limiares: são **inconclusivas** pelo critério pré-registrado, e não devem ser apresentadas como "suportadas".
- O PSR depende da escolha de B4 (proveniência inferida por um modelo de mesma capacidade); B1/B2 dão 0,57–0,72.

## Próximos passos sugeridos
E3 (intervenções por artefato: comprimento, metatexto, marcadores) e rodada com BERTimbau (exige GPU do AKCIT), cada um com pré-registro próprio.
