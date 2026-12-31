# Achados — Adendo A9, parte L: a soma de escores em fontes nunca usadas, detectores lineares (2026-12-30)

- **Pré-registro:** [projeto/preregistro_A9.md](../projeto/preregistro_A9.md), congelado em `c5077d0` antes
  da execução.
- **Execução:** `a9-embed` e `a9-linear` confirmatórios (commit `774cb0d`), CPU, uma única vez. Nenhum desvio.
- **Resultados:** `results/a9/l/`.
- **Status:** concluída. A pergunta principal é respondida pela
  [parte G](2026-12-31_A9G_soma_fontes_novas_ajustados.md), congelada junto e analisada depois.

**Em uma frase:** em 4 fontes que nunca entraram no projeto, com detectores lineares e 20 rótulos, somar o
escore do detector ao do classificador local supera o detector, mas **não** supera usar só os rótulos: na média,
piora.

## Decisões (k = 20; IC de 98,75%; tamanho de interesse 0,02)

| Hipótese | Estimativa | Decisão | Direção |
|---|---|---|---|
| **H12a·L** — soma(PoE) − só os rótulos, macro-F1 | −0,020 [−0,036; −0,005] | **refutada** | negativa |
| **H12b·L** — soma(PoE) − PoE com limiar ajustado, macro-F1 | +0,111 [0,098; 0,125] | **suportada** | positiva |
| **Soma confirmada em fontes novas** (H12a e H12b) | — | **refutada** | — |
| **H12c·L** — PoE − ERM sem rótulos, AUROC | +0,042 [0,033; 0,050] | **suportada; depende do BRACE.br** | positiva |

- **H12a·L** não é falta de precisão: o IC inteiro está abaixo de zero.
- **H12c·L** atende ao critério, mas sem o BRACE.br cai para +0,009 [−0,002; 0,021], inconclusiva. Pela regra
  do §3.1, a conclusão é "depende da fonte", e a fonte é o BRACE.br.

## Por fonte (R3; k = 20; IC 95%)

| Fonte | Origem dos rótulos | Só os rótulos | PoE + limiar | Soma | Soma − só os rótulos | PoE − ERM (AUROC) |
|---|---|---|---|---|---|---|
| WhaVax | mesma | 0,601 | 0,625 | **0,642** | +0,041 [0,018; 0,070] | +0,028 [0,014; 0,041] |
| FakeTweet.Br | mesma | **0,669** | 0,581 | 0,648 | −0,021 [−0,054; 0,014] | +0,008 [−0,014; 0,029] |
| FakeTrue.Br | diferente | **0,881** | 0,585 | 0,802 | −0,078 [−0,096; −0,062] | −0,008 [−0,014; −0,002] |
| BRACE.br | diferente | **0,875** | 0,709 | 0,852 | −0,023 [−0,033; −0,013] | +0,140 [0,134; 0,146] |

- **A soma só ganha dos rótulos no WhaVax**, a única fonte em que o detector vai melhor que os 20 rótulos.
- **A maior perda é no FakeTrue.Br**, onde os rótulos vão muito bem e o detector transfere mal. Com o BERTimbau
  congelado, o PoE tem AUROC de 0,519 ali, quase acaso (R7).
- O padrão é compatível com uma causa simples: com pesos iguais, um detector fraco acrescenta ruído a um
  classificador local forte. O estudo não testa essa causa.

## Outras leituras (IC 95%)

| k | Só os rótulos | PoE + limiar | Soma | Soma − só os rótulos |
|---|---|---|---|---|
| 10 | 0,712 | 0,618 | 0,707 | −0,004 [−0,018; 0,008] |
| **20** | **0,756** | 0,625 | 0,736 | −0,020 [−0,033; −0,008] |
| 50 | 0,807 | 0,630 | 0,767 | −0,040 [−0,051; −0,028] |

- **Orçamento (R1):** nem com 10 rótulos a soma ganha dos rótulos na média, e a perda cresce com k.
- **Tipo de fonte (R4):** com a mesma origem para os dois rótulos, a soma é compatível com igualdade
  (+0,010 [−0,010; 0,032]). Com origem diferente, perde (−0,051 [−0,062; −0,041]). A afirmação "vale quando os
  dois rótulos têm a mesma origem" **não** é autorizada.
- **Por modelo (R2):** compatível com igualdade no TF-IDF (−0,003) e negativa no BERTimbau congelado (−0,038).
- **Ranqueamento (R8):** em AUROC, a soma é compatível com só os rótulos (−0,018 [−0,042; 0,021]).
- **Risco de um sorteio (R6; k = 20):** a soma perde para os dois sinais ao mesmo tempo em no máximo 0,8% dos
  sorteios. Ela funciona como proteção contra o pior sinal, não como melhora sobre o melhor.
- **Mitigação dentro da soma (R8):** soma(PoE) − soma(ERM) = +0,014 [0,010; 0,018].

## Comparação com o A8, parte L

| | A8 (5 fontes da descoberta) | A9 (4 fontes novas) |
|---|---|---|
| Soma − só os rótulos | +0,020 (inconclusiva) | −0,020 (refutada) |
| Soma − detector com limiar | +0,062 (suportada) | +0,111 (suportada) |
| Só os rótulos, k = 20 | 0,701 | 0,756 |
| Detector PoE com limiar, k = 20 | 0,659 | 0,625 |

Nas fontes novas, os rótulos locais valem mais e o detector transferido vale menos. Os níveis não são
diretamente comparáveis, porque as fontes são outras.

## Sensibilidades e verificações

- **H12a·L** é refutada em todas as sensibilidades, menos com um sorteio por réplica (S3), em que o IC se alarga
  e ela fica inconclusiva. A estimativa nunca é positiva.
- **H12b·L** é suportada em todas. **H12c·L** só muda sem o BRACE.br.
- **N1:** a soma com escore embaralhado piora (−0,082), como exigido.
- **V2:** o ajuste linear reproduz as 294 predições de referência do A8 (diferença 0).
- O `_run.json` da análise marca o repositório como modificado porque `a9-embed` tinha acabado de gravar suas
  saídas e o `dvc.lock`. O portão conferiu os hashes congelados.

## Expectativas

- **E1** (H12b suportada): confirmada.
- **E2** (H12a é a dúvida, sobretudo com origem diferente por rótulo): confirmada, e o efeito ali é negativo.
- **E3** (a soma ajuda no WhaVax): confirmada sobre só os rótulos; sobre o detector, compatível com igualdade
  (+0,017 [−0,006; 0,039]).
- **E4** (H12c positiva, menor que +0,035): direção confirmada; o valor não foi menor. O A5 usou outro tipo de
  modelo.
- **E5** (detector pior no BRACE.br): **não confirmada**. É a fonte em que o PoE vai melhor (AUROC 0,794).

## O que isto muda

- A recomendação do A8 ("com cerca de 20 rótulos, some os escores") **não vale em geral para detectores
  lineares**. Quando os 20 rótulos já separam bem as classes, a soma piora o resultado.
- O A8, parte G, continua válido para o que testou: detectores ajustados nas 5 fontes antigas. A
  [parte G do A9](2026-12-31_A9G_soma_fontes_novas_ajustados.md) mostra que ele não se estende às fontes novas.

## Limitações

- São 4 fontes, tratadas como fixas. O IC não cobre a escolha das fontes.
- No FakeTrue.Br e no BRACE.br o rótulo coincide com a origem do texto. O desempenho alto dos 20 rótulos pode
  vir do estilo de cada origem, e não da veracidade. O mesmo vale para o ganho do PoE no BRACE.br.
- As duas fontes tiram as falsas do Boatos.org e não são independentes entre si.
- Rótulos supostos corretos e sorteados ao acaso.
