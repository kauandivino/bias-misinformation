# Achados — Adendo A6: mitigação no treino + poucos rótulos no limiar (2026-12-29)

- **Pré-registro:** [projeto/preregistro_A6.md](../projeto/preregistro_A6.md), congelado em `c62f653` antes
  da execução. **Conhecimento prévio parcial, declarado no §0.1:** H8a não é cega; H8b é.
- **Execução:** `a6-combine` confirmatório, árvore limpa (commit `9ef70f1`), ≈10 min em CPU, uma única vez.
  Nenhum detector foi treinado. Nenhum desvio.
- **Resultados:** `results/a6/` (`report_a6.md`, tabelas, figuras).
- **Status:** confirmado (decisões); descritivo (leituras R1–R7).

## Decisões (k = 50 rótulos; IC de 98,75%; tamanho de interesse 0,03 de macro-F1)

| Hipótese | reponderação (`rw`) | PoE |
|---|---|---|
| **H8a** — a mitigação acrescenta aos rótulos: [método + 50] − [ERM + 50] | +0,018 [0,001; 0,037] **inconclusiva**, direção positiva | +0,027 [0,009; 0,047] **inconclusiva**, direção positiva |
| **H8b** — o detector acrescenta aos rótulos: [método + 50] − [treinado só nos 50] | −0,049 [−0,080; −0,011] **refutada**, direção negativa | −0,040 [−0,070; −0,001] **refutada**, direção negativa |
| **Receita completa** (H8a e H8b) | **refutada** | **refutada** |

## Achado 1 — Os dois ingredientes se somam, mas o ganho da mitigação é pequeno

| Receita (macro-F1 médio em 5 fontes novas) | Macro-F1 | Fração da queda recuperada (R6) |
|---|---|---|
| ERM, limiar 0,5 | 0,586 | — |
| PoE, limiar 0,5 | 0,597 | 5% |
| ERM + 50 rótulos no limiar | 0,682 | 42% |
| reponderação + 50 rótulos no limiar | 0,700 | 50% |
| **PoE + 50 rótulos no limiar** | **0,709** | **53%** |

- A receita completa com PoE ganha +0,123 [0,098; 0,142] sobre o ERM com limiar 0,5. **Os rótulos
  respondem pela maior parte** (+0,112 no PoE; +0,095 no ERM).
- A mitigação acrescenta +0,027 (PoE) e +0,018 (`rw`). O ganho é positivo, mas não se sabe se chega ao
  tamanho de interesse (0,03).
- **Não há interação detectável** (R2): +0,017 [−0,003; 0,037] no PoE. Os ganhos se somam.
- O ganho do PoE é parecido em todos os orçamentos de rótulos (+0,026 a +0,028 com K2, de k = 10 a 100).

## Achado 2 — Com 50 rótulos da fonte nova, treinar só neles supera o detector transferido

| k rótulos | PoE + rótulos no limiar | Só os rótulos (BERTimbau congelado + ridge) | Diferença (IC 95%) |
|---|---|---|---|
| 10 | 0,689 | 0,658 | +0,031 [−0,009; 0,073] |
| 20 | 0,700 | 0,701 | −0,001 [−0,033; 0,036] |
| **50** | 0,709 | **0,749** | **−0,040 [−0,064; −0,010]** |
| 100 | 0,713 | 0,777 | −0,064 [−0,084; −0,038] |

- **O detector transferido satura; o classificador local continua melhorando.** Os rótulos no limiar só
  corrigem um número (a taxa prevista de falsas). O teto dessa correção é o ranqueamento do detector: o
  limiar ótimo do PoE dá 0,720. Os mesmos rótulos, usados para treinar, melhoram a própria ordenação.
- **O ponto de troca fica em torno de 20 rótulos.** Com 10 a 20, as duas opções são compatíveis com
  igualdade.
- **Por fonte (R4), com 50 rótulos:** o controle ganha com clareza no Fake.br (0,859 contra 0,739 do PoE) e
  no selau_pfn (0,592 contra 0,515). São justamente as fontes em que o A4 achou perda de *ranqueamento*. Em
  covid19br, fakewhatsapp_br e llm4br300, a diferença é compatível com igualdade.

**Interpretação.** O que os detectores aprendem nas outras fontes vale, na fonte nova, menos que 50
exemplos locais. É a mesma conclusão do resto do projeto por outro caminho: boa parte do que se aprende é
específica da coleção.

**O que este achado não diz.**
- Não diz que o classificador local "entende" veracidade. Ele vê a própria fonte e pode usar atalhos
  internos a ela. O AUROC de 0,94 no Fake.br com 50 exemplos é compatível com isso, mas o A6 não testa a
  causa.
- Não diz que o detector é inútil: sem rótulos ou com menos de ≈20, ele é a melhor ou a única opção.
- Não testa o uso **conjunto** (detector e rótulos treinando algo em cima dele), que é o próximo passo
  natural.

## Achado 3 — Risco prático de um sorteio (R5)

- Com 50 rótulos, em 4 das 5 fontes a receita com PoE **nunca** ficou abaixo do ERM com limiar 0,5 em
  1.000 sorteios.
- **A exceção é o llm4br300**, em que o detector já acerta com limiar 0,5 (0,941). Ali o ajuste piora o
  resultado em 63% dos sorteios com PoE (média 0,924). **Ajustar o limiar só compensa quando ele está
  errado.**

## Robustez

| Sensibilidade | H8a (mitigação) | H8b (detector contra rótulos) |
|---|---|---|
| S1: ERM só com r1 e r2 | decisões iguais; `rw` perde a direção positiva | — |
| S2: regra K1 no lugar de K2 | decisões iguais; as duas direções ficam compatíveis com igualdade | refutada nos dois; no PoE, compatível com igualdade |
| S3: sem uma fonte por vez | **dependente da fonte** (abaixo) | **refutada em todas as retiradas**; a direção depende da fonte |
| S4: controle com TF-IDF | — | `rw` −0,002 (refutada); PoE +0,007 (inconclusiva): **empate** |
| S5: sem quase-duplicatas dos rotulados | decisões iguais; `rw` perde a direção positiva | igual |

- **H8a depende da fonte.**
  - `rw`: sem o Fake.br, o ganho cai para +0,006 e a hipótese passa a refutada. O efeito vem quase todo
    dali.
  - PoE: a direção é positiva em todas as retiradas, e a decisão passa a suportada sem llm4br300 (+0,033)
    ou sem selau_pfn (+0,031). O PoE é o mais robusto dos dois.
- **H8b nunca é suportada pelo detector na análise principal nem nas retiradas**, mas a *vantagem* do
  controle deixa de excluir 0 sem o Fake.br (nos dois métodos) e sem o selau_pfn (no PoE).
- **A vantagem do controle exige uma boa representação pré-treinada.** Com TF-IDF, treinar só nos 50
  rótulos empata com o detector mitigado.

**Verificações.**
- V2: reproduz as réplicas do A5 com diferença 0 em 455.455 valores. V3: diferença 0.
- V4: uma combinação sinalizada (selau_pfn com k = 20: 8,5% dos sorteios têm uma classe só). Com k = 50 são
  0,3%, sem efeito nas decisões.
- Conferência adicional, feita depois dos resultados: o controle reimplementado com o scikit-learn dá os
  mesmos valores em 25 sorteios por fonte. Com rótulos embaralhados, o AUROC fica entre 0,46 e 0,52
  (acaso). Não há vazamento de rótulo.

## Expectativas registradas

- **E1 confirmada:** ganho positivo do PoE, com magnitude perto de 0,03 e sem suporte.
- **E2 errada em parte:** esperava-se vantagem do detector em llm4br300 e covid19br; houve empate. A perda
  no Fake.br foi prevista.
- **E3 confirmada:** interação compatível com zero.

## Limitações

- **H8a não é cega, e `rw`/PoE foram escolhidos nestes mesmos dados.** As estimativas de H8a tendem a ser
  otimistas. Falta replicar com sementes ou modelo novos.
- Uma semente por método; 5 fontes tratadas como fixas; só o BERTimbau.
- Os rótulos são supostos corretos e sorteados ao acaso.

## Consequências para o projeto

- **A frase "50 rótulos no limiar bastam" (A4) precisa de qualificação.** Eles fecham a lacuna de *limiar*.
  Mas, para quem tem 50 rótulos e uma boa representação, treinar neles rende mais que só ajustar o limiar.
- **Recomendação prática por orçamento de rótulos da fonte nova:**
  - nenhum: detector com PoE, ciente de que o limiar pode estar errado;
  - ≈10–20: detector com PoE + limiar pela prevalência dos rotulados;
  - ≈50 ou mais: treinar com os rótulos locais.
- **Próxima pergunta:** usar o detector mitigado e os rótulos locais **juntos** supera os dois separados?
  Respondida no [A7](2026-12-29_A7_mitigado_e_rotulos_juntos.md): com 50 rótulos, não.
