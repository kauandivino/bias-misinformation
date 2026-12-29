# Achados — Adendo A7: detector mitigado e rótulos locais juntos (2026-12-29)

- **Pré-registro:** [projeto/preregistro_A7.md](../projeto/preregistro_A7.md), congelado em `1d8b57c` antes
  da execução. Nenhum valor do classificador conjunto era conhecido; os termos de comparação (A6) eram.
- **Execução:** `a7-joint` confirmatório, árvore limpa (commit `c5b8fb4`), 27 min em CPU, uma única vez.
  Nenhum detector foi treinado. Nenhum desvio.
- **Resultados:** `results/a7/` (confirmatório) e `results/a7_exploratory/` (análises feitas **depois** dos
  resultados, por `python -m provbias.exploratory.a7_ceiling`).
- **Status:** confirmado (decisões); descritivo (R1–R7); **exploratório** (Achados 3 e 4).

**Em uma frase:** com 50 rótulos da fonte nova, treinar um classificador sobre os rótulos *e* o escore do
detector rende o mesmo que treinar só nos rótulos, e tanto faz se o detector foi mitigado ou não.

## Decisões (k = 50 rótulos; IC de 98,75%; tamanho de interesse 0,03 de macro-F1)

| Hipótese | reponderação (`rw`) | PoE |
|---|---|---|
| **H9a** (principal) — o detector acrescenta aos rótulos: conjunto − só os rótulos | −0,002 [−0,024; 0,020] **refutada** | +0,001 [−0,026; 0,024] **refutada** |
| **H9b** — treinar sobre os dois supera só ajustar o limiar: conjunto − [detector + limiar] | +0,048 [0,012; 0,081] **suportada** | +0,041 [0,003; 0,072] **suportada** |
| **H9c** — a mitigação importa no uso conjunto: conjunto(m) − conjunto(ERM) | +0,000 [−0,019; 0,018] **refutada** | +0,003 [−0,018; 0,021] **refutada** |
| **Uso conjunto justificado** (H9a e H9b) | **refutado** | **refutado** |

Em H9a e H9c a direção é "compatível com igualdade"; em H9b, positiva.

## Achado 1 — O classificador conjunto empata com treinar só nos rótulos

| k rótulos | Só os rótulos | PoE + limiar | Conjunto com PoE | Conjunto com ERM |
|---|---|---|---|---|
| 10 | 0,658 | 0,689 | 0,676 | 0,664 |
| 20 | 0,701 | 0,700 | 0,709 | 0,702 |
| **50** | **0,749** | 0,709 | **0,751** | 0,748 |
| 100 | 0,777 | 0,713 | 0,777 | 0,776 |

- **O suporte de H9b vem do treino local, não da combinação.** O conjunto supera o detector com limiar
  ajustado na mesma medida em que "só os rótulos" já o superava no A6 (0,040 no PoE).
- **O conjunto não perde para nenhum dos dois** em nenhum k (R1), mas também não ganha dos dois em nenhum.
- **O peso do detector cai com os rótulos (R2).** No Fake.br, a parte da variância do escore que vem do
  PoE vai de 58% (k = 10) a 3% (k = 100); no covid19br, de 53% a 26%.
- **Por fonte (R3)**, nenhuma diferença do conjunto para "só os rótulos" exclui 0. Os maiores ganhos pontuais
  estão onde se esperava: fakewhatsapp_br (+0,023 com PoE) e covid19br (+0,013). No selau_pfn, o conjunto
  fica abaixo (−0,026) e perde em metade dos sorteios (R6).

## Achado 2 — No uso conjunto, a mitigação no treino deixa de importar

- Trocar o detector comum pelo mitigado muda o conjunto em +0,000 (`rw`) e +0,003 (PoE). Sem treinar nos
  rótulos (A6), a mesma troca valia +0,018 e +0,027.
- Em AUROC (R4) vale o mesmo: +0,003 e +0,005, compatíveis com igualdade.
- O adversário e o Group DRO também não acrescentam nada (R7).

## Achado 3 (exploratório) — O critério de 0,03 estava fora do alcance deste classificador

Um "zero" pode significar que o detector não tem o que acrescentar ou que o desenho não consegue ver. Para
separar os dois casos, o escore do PoE foi trocado por um **escore sintético com o mesmo AUROC em cada
fonte**, mas com erros independentes dos do classificador local: o caso favorável.

| Ganho sobre "só os rótulos" (macro-F1, k = 50) | Escore real do PoE | Escore sintético favorável |
|---|---|---|
| Mistura aprendida (o conjunto do A7) | +0,001 | **+0,020** |
| Soma simples dos escores padronizados | +0,010 | **+0,034** |

- **A refutação de H9a precisa ser lida com cuidado.** Mesmo no caso favorável, a mistura aprendida ganharia
  ≈0,02, abaixo do critério. "Refutada" quer dizer "o ganho não chega a 0,03", e **não** "o detector não
  sabe nada além dos rótulos". O IC de H9a (até 0,020 no `rw` e 0,024 no PoE) não exclui com folga um
  ganho desse tamanho.
- **O detector real está abaixo do caso favorável** nas duas formas de combinar. Parte do que ele sabe
  coincide com o que o classificador local aprende.
- **Falha de planejamento, declarada:** esta conta podia ter sido feita com dados sintéticos antes de
  congelar. Convém incluí-la nos próximos adendos.

## Achado 4 (exploratório) — Somar os escores, sem aprender a mistura, ajuda quando há poucos rótulos

A soma simples era a sensibilidade S2, prevista só para k = 50. Os outros k e o AUROC foram calculados
depois.

| k | Só os rótulos | PoE + limiar | **Soma simples com PoE** | Soma − só os rótulos (IC 95%) | Soma − [PoE + limiar] (IC 95%) |
|---|---|---|---|---|---|
| 10 | 0,658 | 0,689 | 0,699 | +0,041 [0,022; 0,063] | +0,010 [−0,020; 0,037] |
| **20** | 0,701 | 0,700 | **0,728** | **+0,027 [0,011; 0,044]** | **+0,028 [0,002; 0,050]** |
| 50 | 0,749 | 0,709 | 0,760 | +0,010 [−0,002; 0,025] | +0,051 [0,031; 0,069] |
| 100 | 0,777 | 0,713 | 0,778 | +0,001 [−0,010; 0,017] | +0,065 [0,047; 0,081] |

- **Com cerca de 20 rótulos, a soma supera os dois sinais separados.** Com 100, o detector já não
  acrescenta nada.
- **Com k = 50, a soma melhora o ranqueamento** (AUROC +0,021 [0,007; 0,038] sobre só os rótulos), mas o
  ganho em macro-F1 não exclui 0.
- **Por que somar pode render mais que aprender:** com poucos rótulos, a escolha do peso é instável, e um
  atributo inútil já custa ≈0,007 de macro-F1 na estimativa pontual do N1 (o IC inclui 0). A diferença direta entre soma e mistura aprendida,
  porém, é compatível com igualdade em todos os k. Não está demonstrado que somar é melhor.
- **Na soma, a mitigação ainda aparece** (S2, pré-registrada): +0,010 [0,001; 0,020] no `rw` e +0,013
  [0,002; 0,024] no PoE. A direção é positiva, mas o ganho fica abaixo do tamanho de interesse.
- São IC de 95% sem correção para as várias comparações, vistos depois dos resultados. É uma **hipótese
  para testar**, não uma conclusão.

## Robustez

| Sensibilidade | H9a (detector acrescenta) | H9b (treinar × só limiar) | H9c (mitigação) |
|---|---|---|---|
| S1: ERM só com r1 e r2 | — | — | igual |
| S2: soma simples | `rw` refutada (+0,008); PoE **inconclusiva** (+0,010) | suportada | refutada, com **direção positiva** |
| S3: sem uma fonte por vez | `rw` igual em todas; PoE **inconclusiva** sem selau_pfn | **dependente da fonte** | igual em todas |
| S4: TF-IDF no lugar do embedding | inconclusiva (+0,011; +0,016) | **não suportada** (`rw` inconclusiva; PoE refutada) | inconclusiva (+0,013; +0,018) |
| S5: sem quase-duplicatas | igual | igual | igual |

- **H9b depende da fonte e da representação.** Sem o Fake.br, passa a inconclusiva nos dois métodos
  (+0,032 e +0,022); no PoE, também sem covid19br ou sem selau_pfn. Com TF-IDF, não se sustenta. É o mesmo
  padrão do A6: a vantagem de treinar localmente exige um bom embedding e é maior no Fake.br.
- **H9a·PoE é dependente da fonte pela regra do pré-registro:** sem o selau_pfn, o limite superior passa de
  0,024 para 0,034. A direção não muda em nenhuma retirada.

**Verificações.**
- **V2:** reproduz o A6 com diferença 0 em 405.000 valores.
- **N1 (escore embaralhado):** −0,007 [−0,027; 0,001] em macro-F1 e −0,012 [−0,049; 0,000] em AUROC. Não é
  positivo, como exigido.
- **Conferência adicional, depois dos resultados:** o conjunto foi reimplementado de forma independente
  (junção por `rid`, deixa-um-fora por reajuste, ajuste final no scikit-learn). Nos 30 casos conferidos (5
  fontes, 3 sorteios, PoE e ERM), a penalidade, o peso e o macro-F1 coincidem, e o AUROC difere no máximo
  em 4 × 10⁻⁸. O zero de H9a não vem de erro de código.

## Expectativas registradas

- **E1 errada:** esperava-se ganho de 0,02 a 0,03 em H9a; ficou em zero. O padrão por fonte foi o previsto
  nas estimativas pontuais, mas nenhuma exclui 0.
- **E2 confirmada:** H9b suportada.
- **E3 confirmada na decisão** (H9c refutada), mas a diferença positiva esperada não apareceu.
- **E4 confirmada em 4 de 5 fontes:** no selau_pfn, o peso do detector não cai de forma regular com k.

## Limitações

- **O detector entra só como um escore.** O A7 não testa treinar sobre a representação interna do modelo
  ajustado, que exige GPU.
- O critério de 0,03 não era alcançável pela mistura aprendida (Achado 3).
- Uma semente por método; 5 fontes tratadas como fixas; só o BERTimbau; rótulos supostos corretos e
  sorteados ao acaso.
- O classificador local pode usar atalhos internos à fonte. O A7 mede desempenho na fonte nova, não
  "compreensão de veracidade".

## Consequências para o projeto

- **O valor do detector transferido se concentra onde há poucos rótulos.** É o mesmo quadro do A6: o que se
  aprende em outras coleções é superado por algumas dezenas de exemplos locais.
- **O valor da mitigação no treino também.** Ela é útil sem rótulos ou com poucos, e perde importância
  quando dá para treinar na fonte nova.
- **Recomendação prática atualizada:**
  - nenhum rótulo: detector com PoE;
  - ≈10–20: detector com PoE + limiar ajustado; somar o escore de um classificador local é promissor, mas
    exploratório;
  - ≈50 ou mais: treinar nos rótulos locais. Incluir o detector não prejudica na média, mas não traz ganho
    demonstrado.
- **Próximas perguntas:** (1) confirmar a soma simples com 10–20 rótulos em sementes ou modelo novos; (2)
  continuar o ajuste fino do detector mitigado nos rótulos locais, usando a representação e não só o escore
  (GPU).
