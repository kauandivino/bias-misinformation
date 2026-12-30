# Achados — Adendo A8, parte L: a soma de escores em detectores lineares (2026-12-29)

- **Pré-registro:** [projeto/preregistro_A8.md](../projeto/preregistro_A8.md), congelado em `f405583` antes
  da execução.
- **Execução:** `a8-linear` confirmatório (commit `3591a65`), CPU, uma única vez. Nenhum desvio.
- **Resultados:** `results/a8/l/`.
- **Status:** concluída. A pergunta principal é respondida pela
  [parte G](2026-12-30_A8G_soma_detectores_ajustados.md), congelada junto e analisada depois.

**Em uma frase:** com 20 rótulos, somar o escore de um detector linear ao do classificador local ajuda, mas
o ganho sobre usar só os rótulos ficou no limite do tamanho de interesse, e a decisão é inconclusiva.

## Decisões (k = 20; IC de 99%; tamanho de interesse 0,02 de macro-F1)

| Hipótese | Estimativa | Decisão | Direção |
|---|---|---|---|
| **H10a·L** — soma(PoE) − só os rótulos | +0,020 [0,012; 0,028] | **inconclusiva** | positiva |
| **H10b·L** — soma(PoE) − PoE com limiar ajustado | +0,062 [0,049; 0,076] | **suportada** | positiva |
| **H10c·L** — soma(PoE) − soma(ERM) | +0,012 [0,008; 0,016] | **refutada** | positiva |
| **Soma confirmada** (H10a e H10b) | — | **inconclusiva** | — |

- **H10a·L:** a estimativa arredonda para 0,020, mas fica abaixo de 0,02 sem arredondar
  (`hypotheses.csv`). A regra não foi relaxada. O ganho existe (o IC exclui 0); não se demonstrou que ele
  atinge o tamanho de interesse.
- **H10c·L:** a mitigação ajuda na soma, mas menos que o tamanho de interesse.

## Leituras (descritivas, IC 95%)

| k | Só os rótulos | PoE + limiar | Soma com PoE | Soma − só os rótulos |
|---|---|---|---|---|
| 10 | 0,658 | 0,651 | 0,693 | +0,035 [0,028; 0,042] |
| **20** | 0,701 | 0,659 | **0,721** | +0,020 [0,014; 0,026] |
| 50 | 0,749 | 0,665 | 0,752 | +0,002 [−0,002; 0,008] |

- **O ganho cai com os rótulos** e some em k = 50 (R1), como no A7.
- **Por modelo (R2),** H10a e H10b são positivas nos dois. O ganho sobre só os rótulos é maior com TF-IDF
  (+0,025) que com o BERTimbau congelado (+0,014). O segundo usa o mesmo encoder do classificador local, o
  que é compatível com sinais mais redundantes; o estudo não testa essa causa.
- **Por fonte (R3),** o ganho sobre só os rótulos vem de covid19br (+0,048) e fakewhatsapp_br (+0,041). Em
  fakebr, llm4br300 e selau_pfn é compatível com zero.
- **Ranqueamento (R4):** a soma também melhora o AUROC (+0,032 sobre só os rótulos; +0,070 sobre o PoE).
- **Risco de um sorteio (R5):** a soma quase nunca perde para os dois sinais ao mesmo tempo (≤ 0,1% dos
  sorteios), mas pode perder para o melhor deles.
- **PoE linear:** AUROC médio fora da fonte maior que o do ERM nas duas representações (0,755 contra 0,724;
  0,720 contra 0,689), mas menor no llm4br300. O ERM gravado usa pesos de classe e o PoE não.

## Sensibilidades e verificações

- **H10a·L depende da fonte e do modelo (S1, S2):** passa a suportada sem fakebr, sem llm4br300, sem
  selau_pfn ou só com TF-IDF; segue inconclusiva sem covid19br, sem fakewhatsapp_br ou só com o BERTimbau. A
  direção é positiva em todos os casos.
- **H10b·L** é suportada em todas as sensibilidades. **H10c·L** fica inconclusiva sem llm4br300 e com um
  sorteio por réplica (S3), e refutada nas demais.
- **S4** (sem quase-duplicatas) não muda nada. **S5:** com critério de 0,03, H10a·L é refutada.
- **N1:** a soma com escore embaralhado piora (−0,067). O ganho não vem da soma em si.
- **V2:** os 45.000 valores comparados com o A7 são idênticos (diferença 0).

## Expectativas

- **E2** (ganho menor na parte L): vale para H10a (+0,020 contra +0,025 na parte G), não para H10b.
- **E3** (H10c refutada ou inconclusiva) e **E5** (ganho some perto de k = 50): confirmadas na parte L.

## Limitações

- Mesmas 5 fontes e mesmos itens da descoberta; as fontes são tratadas como fixas.
- O classificador local é o mesmo do A7: só o detector é novo.
- Rótulos supostos corretos e sorteados ao acaso.
