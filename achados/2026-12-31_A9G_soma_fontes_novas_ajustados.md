# Achados — Adendo A9, parte G: a soma de escores em fontes nunca usadas, detectores ajustados (2026-12-31)

- **Pré-registro:** [projeto/preregistro_A9.md](../projeto/preregistro_A9.md), congelado em `c5077d0` antes
  da execução.
- **Execução:** treino no Google Colab (1 GPU L4, 5,0 h, código do commit `774cb0d`), 21 de 21 tarefas.
  `a9-analysis` confirmatório em CPU (40 min), uma única vez. Nenhum desvio. A árvore do git tinha alterações não
  gravadas (resultados da parte L); o código, os parâmetros e o pré-registro eram os congelados.
- **Resultados:** `results/a9/g/`. Análise exploratória: `results/a9_exploratory/`
  (`python -m provbias.exploratory.a9_length`). Parte L: [achados](2026-12-30_A9L_soma_fontes_novas_lineares.md).
- **Status:** confirmado (decisões); descritivo (R1–R8); **exploratório** (seção própria).

**Em uma frase:** em 4 fontes que nunca entraram no projeto, a soma de escores com 20 rótulos supera o detector
transferido, mas perde para só os rótulos; o ganho visto no A8 não se generaliza, e o da mitigação fica
inconclusivo.

## Decisões (k = 20; IC de 98,75%; tamanho de interesse 0,02)

| Hipótese | Estimativa | Decisão | Direção |
|---|---|---|---|
| **H12a·G** — soma(PoE) − só os rótulos, macro-F1 | −0,021 [−0,038; −0,004] | **refutada** | negativa |
| **H12b·G** — soma(PoE) − PoE com limiar ajustado, macro-F1 | +0,104 [0,087; 0,122] | **suportada** | positiva |
| **Soma confirmada em fontes novas** (H12a e H12b) | — | **refutada** | — |
| **H12c·G** — PoE − ERM sem rótulos, AUROC | +0,019 [−0,002; 0,039] | **inconclusiva** | compatível com igualdade |

- **H12a·G depende do FakeTrue.Br (S1):** sem ele, passa a +0,011 [−0,006; 0,031], inconclusiva. Em nenhuma
  retirada de fonte ou de modelo ela é suportada.
- **H12c·G depende da fonte e do modelo:** é suportada sem o FakeTweet.Br (+0,025) ou sem o RoBERTaCrawlPT
  (+0,041).

## Por fonte (R3; k = 20; IC 95%)

| Fonte | Origem dos rótulos | Só os rótulos | PoE + limiar | Soma | Soma − só os rótulos | Soma − detector |
|---|---|---|---|---|---|---|
| WhaVax | mesma | 0,599 | 0,654 | 0,658 | +0,059 [0,038; 0,084] | +0,004 [−0,016; 0,023] |
| FakeTweet.Br | mesma | 0,670 | 0,605 | 0,665 | −0,005 [−0,039; 0,033] | +0,060 [0,033; 0,089] |
| FakeTrue.Br | diferente | 0,886 | 0,528 | 0,768 | −0,118 [−0,149; −0,087] | +0,239 [0,200; 0,276] |
| BRACE.br | diferente | 0,868 | 0,732 | 0,847 | −0,021 [−0,033; −0,009] | +0,115 [0,101; 0,129] |

- **Em nenhuma das 4 fontes a soma supera os dois sinais ao mesmo tempo.** No WhaVax ela empata com o detector; no
  FakeTweet.Br, com os rótulos; nas outras duas, perde para os rótulos.
- **Tipo de fonte (R4).** Com a mesma origem para os dois rótulos, a soma é positiva contra os dois sinais: +0,027
  [0,008; 0,049] e +0,032 [0,015; 0,049]. Pela regra do §3.1, isso autoriza dizer que ela "vale quando os dois
  rótulos têm a mesma origem". A frase precisa de duas ressalvas: é uma leitura, não uma decisão, e a média junta
  duas fontes em que a soma ganha de um sinal diferente em cada uma. Na parte L o mesmo não ocorreu.
- **Com origem diferente por rótulo**, a soma perde para só os rótulos (−0,069 [−0,087; −0,052]).

## Outras leituras (IC 95%)

| k | Só os rótulos | PoE + limiar | Soma | Soma − só os rótulos |
|---|---|---|---|---|
| 10 | 0,711 | 0,622 | 0,708 | −0,003 [−0,019; 0,011] |
| **20** | **0,756** | 0,630 | 0,735 | −0,021 [−0,034; −0,007] |
| 50 | 0,806 | 0,636 | 0,764 | −0,042 [−0,055; −0,029] |

- **Por modelo (R2),** a soma contra só os rótulos é compatível com igualdade no BERTimbau (−0,013) e no XLM-R
  (−0,005), e negativa no RoBERTaCrawlPT (−0,046).
- **Mitigação por modelo (R2):** o PoE melhora o AUROC no BERTimbau (+0,051 [0,044; 0,057]), o modelo em que o A5 o
  escolheu. No XLM-R (+0,032 [−0,003; 0,069]) e no RoBERTaCrawlPT (−0,025 [−0,051; 0,002]) é compatível com
  igualdade.
- **Mitigação por fonte (R3):** positiva no WhaVax (+0,020) e no BRACE.br (+0,028); compatível com igualdade no
  FakeTweet.Br e no FakeTrue.Br.
- **Mitigação dentro da soma (R8):** +0,004 [−0,004; 0,013], compatível com igualdade.
- **Sem nenhum rótulo (R7),** médias das 4 fontes: AUROC de 0,666 (ERM) e 0,685 (PoE); macro-F1 com limiar 0,5 de
  0,606 e 0,637. A transferência continua fraca.
- **Risco de um sorteio (R6; k = 20):** a soma perde para os dois sinais ao mesmo tempo em no máximo 0,8% dos
  sorteios.

## Um modelo que ordena ao contrário

No FakeTrue.Br, o RoBERTaCrawlPT tem AUROC muito abaixo de 0,5 nas três sementes: 0,24 a 0,32 com ERM e 0,14 a 0,17
com PoE. Ele dá escore de falsa mais alto justamente às verdadeiras. O XLM-R, com os mesmos dados de treino, chega a
0,763 e 0,815.

- Os dados de treino contêm uma pista que se inverte nessa fonte, e a escolha do modelo pré-treinado decide se ela é
  usada.
- No RoBERTaCrawlPT, o PoE **reforçou** a inversão (0,285 → 0,153). A mitigação usa a fonte declarada e não protege
  contra pistas que ela não descreve.
- É o tipo de transferência abaixo do acaso que a H3b previa e que não apareceu nas fontes antigas. Não é um teste
  da H3b: o protocolo é outro.

## Exploratório (feito depois dos resultados; não decide nada)

1. **O tamanho do texto não explica a inversão.** No FakeTrue.Br, só o tamanho já separa as classes (AUROC 0,894, com
   as verdadeiras mais longas). Mas, entre textos de tamanho parecido, o RoBERTaCrawlPT com PoE continua em 0,149. A
   causa segue desconhecida (`length_detectors.md`).
2. **O tamanho também não explica sozinho o bom resultado dos 20 rótulos.** Entre textos de tamanho parecido, o
   classificador local mantém AUROC de 0,937 no FakeTrue.Br e de 0,959 no BRACE.br. Usando só o tamanho, o macro-F1
   seria 0,793 e 0,679, contra 0,881 e 0,875 (`length_fewshot.md`). Outras marcas de estilo do site continuam
   possíveis.
3. **Quando a soma ajuda.** Juntando as 9 fontes do A8 e do A9, o ganho sobre só os rótulos acompanha a distância
   entre o detector e os rótulos (Spearman 0,93 na parte G e 0,92 na L; `gain_vs_gap.md`). A soma ajuda quando o
   detector é pelo menos comparável aos rótulos e atrapalha quando é bem pior. Parte dessa correlação é mecânica,
   porque os dois lados usam o desempenho de só os rótulos.

## Comparação com o A8 e com a parte L

| k = 20 | A8·L | A8·G | A9·L | A9·G |
|---|---|---|---|---|
| Fontes | 5 da descoberta | 5 da descoberta | 4 novas | 4 novas |
| Soma − só os rótulos | +0,020 inconclusiva | **+0,025 suportada** | −0,020 refutada | **−0,021 refutada** |
| Soma − detector com limiar | +0,062 suportada | +0,032 suportada | +0,111 suportada | +0,104 suportada |
| Só os rótulos | 0,701 | 0,697 | 0,756 | 0,756 |
| Detector PoE com limiar | 0,659 | 0,691 | 0,625 | 0,630 |

- **O que se repetiu nos quatro estudos:** acrescentar 20 rótulos locais a um detector transferido o melhora.
- **O que não se repetiu:** acrescentar o detector aos rótulos. O ganho do A8 vale para aquelas fontes.
- **O ajuste fino não resolve:** as partes L e G chegam à mesma conclusão, com estimativas quase iguais.

## Sensibilidades e verificações

- **H12a·G:** também inconclusiva com um sorteio por réplica (S3); refutada nas demais. **H12b·G** é suportada em
  todas.
- **N1:** com o escore embaralhado, a soma piora (−0,098), como exigido.
- **V1:** SHA-256 das 21 tarefas conferido; pacote igual ao gerado no commit congelado. **V3:** diferença máxima de
  2,7·10⁻⁶ para o embedding calculado na CPU. **V4:** nenhum ajuste degenerado.

## Expectativas

- **E1** (H12b suportada): confirmada. **E2** (H12a é a dúvida, sobretudo com origem diferente por rótulo):
  confirmada, com efeito negativo ali.
- **E3** (a soma ajuda no WhaVax): confirmada sobre só os rótulos; sobre o detector, empate.
- **E4** (H12c positiva, menor que +0,035): a estimativa é menor (+0,019), mas o IC da decisão inclui 0.
- **E5** (detector pior no BRACE.br): **não confirmada**. É a fonte em que o PoE vai melhor (AUROC 0,810).

## Recomendação prática que os dados sustentam

1. Se houver 20 rótulos da fonte nova, treinar neles é, em média, melhor que usar só o detector transferido
   (0,756 contra 0,630). O WhaVax é a exceção.
2. Some os escores só se o detector for, naquela fonte, pelo menos comparável ao classificador local. Medir isso com
   os próprios 20 rótulos é uma ideia ainda não testada.
3. Não confie num detector transferido sem conferir alguns rótulos: ele pode ordenar ao contrário.

## Limitações

- São 4 fontes, tratadas como fixas. O IC não cobre a escolha das fontes.
- No FakeTrue.Br e no BRACE.br, o rótulo coincide com a origem do texto. O acerto dos 20 rótulos pode vir do estilo
  de cada site, e não da veracidade. As duas tiram as falsas do Boatos.org e não são independentes entre si.
- O WhaVax sozinho sustenta o ganho sobre os rótulos no grupo de mesma origem.
- Três sementes por modelo; três encoders de tamanho parecido.
- Rótulos supostos corretos e sorteados ao acaso.
