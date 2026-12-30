# Achados — Adendo A8, parte G: a soma de escores em detectores ajustados novos (2026-12-30)

- **Pré-registro:** [projeto/preregistro_A8.md](../projeto/preregistro_A8.md), congelado em `f405583` antes
  da execução.
- **Execução:** treino no Google Colab (1 GPU L4, 12,6 h de GPU, código do commit `3591a65`), núcleo completo
  (53 de 53 tarefas). `a8-analysis` confirmatório em CPU, uma única vez. Nenhum desvio. Os modelos opcionais
  (R8) não foram rodados. Na análise, a árvore do git tinha alterações não gravadas (resultados da parte L e o
  estágio novo em `dvc.yaml`); o código, os parâmetros e o pré-registro eram os congelados.
- **Resultados:** `results/a8/g/`. Parte L: [achados](2026-12-29_A8L_soma_detectores_lineares.md).
- **Status:** confirmado, com a ressalva de que o ganho sobre só os rótulos **depende da fonte**.

**Em uma frase:** com 20 rótulos de uma fonte nova, somar o escore do detector transferido ao do classificador
local supera cada um deles, em três modelos pré-treinados; a mitigação ajuda pouco na soma, e a representação
interna do detector não substitui o encoder congelado.

## Decisões (k = 20; IC de 99%; tamanho de interesse 0,02 de macro-F1)

| Hipótese | Estimativa | Decisão | Direção |
|---|---|---|---|
| **H10a·G** — soma(PoE) − só os rótulos | +0,025 [0,019; 0,032] | **suportada** | positiva |
| **H10b·G** — soma(PoE) − PoE com limiar ajustado | +0,032 [0,023; 0,040] | **suportada** | positiva |
| **H10c·G** — soma(PoE) − soma(ERM) | +0,011 [0,007; 0,014] | **refutada** | positiva |
| **H11·G** — representação do PoE − encoder congelado | +0,007 [−0,003; 0,018] | **refutada** | compatível com igualdade |
| **Soma confirmada** (H10a e H10b) | — | **confirmada** | — |

O critério exige estimativa ≥ 0,02 e IC acima de 0. Ele **não** demonstra que o ganho verdadeiro da H10a passa
de 0,02: o limite inferior do IC é 0,019.

## O que funcionou

1. **A soma se repetiu em detectores que não participaram da descoberta.** O A7 (exploratório) sugeria +0,027
   sobre só os rótulos e +0,028 sobre o detector; o A8 obteve +0,025 e +0,032.
2. **Vale nos três modelos (R2).** Sobre só os rótulos: BERTimbau +0,025, XLM-R +0,028, RoBERTaCrawlPT +0,024.
   Nenhuma retirada de modelo muda H10a ou H10b (S2).
3. **É a melhor das receitas baratas em todos os k (R1),** na média:

| k | Só os rótulos | PoE + limiar | Representação do PoE | Soma com PoE | Soma − só os rótulos (IC 95%) |
|---|---|---|---|---|---|
| 10 | 0,657 | 0,681 | 0,673 | **0,696** | +0,039 [0,033; 0,046] |
| **20** | 0,697 | 0,691 | 0,704 | **0,723** | +0,025 [0,020; 0,031] |
| 50 | 0,742 | 0,700 | 0,738 | **0,751** | +0,010 [0,006; 0,014] |

4. **Empata com o ajuste fino continuado em k = 20 (R7):** 0,724 contra 0,725. Em k = 50 o ajuste fino
   continuado fica +0,004 [0,002; 0,006] acima. A soma não exige GPU na adaptação. Esse IC cobre só os 10
   sorteios, não itens nem sementes.
5. **O ganho do PoE em ranqueamento reaparece em outros modelos** (descritivo, sem IC; `detectors.csv`). AUROC
   médio fora da fonte, ERM → PoE: BERTimbau 0,752 → 0,781; XLM-R 0,740 → 0,763; RoBERTaCrawlPT 0,756 → 0,781.
   O A5 só tinha o BERTimbau.

## O que não funcionou

1. **O ganho sobre só os rótulos depende da fonte (S1, R3).** Ele vem de fakewhatsapp_br (+0,057) e covid19br
   (+0,054). É pequeno em fakebr (+0,014) e compatível com zero em selau_pfn e llm4br300. Sem covid19br ou sem
   fakewhatsapp_br, H10a cai para +0,018 e fica **inconclusiva**; a direção segue positiva.
2. **A soma não supera sempre o melhor dos dois sinais.** Em fakewhatsapp_br, empata com o detector (+0,001). Em
   fakebr com o RoBERTaCrawlPT, perde para só os rótulos em 77% dos sorteios com k = 20 e em 99% com k = 50
   (R5). Perder para os dois ao mesmo tempo é raro (≤ 0,9% dos sorteios).
3. **A mitigação importa pouco na soma (H10c).** O efeito é positivo e consistente, mas cerca de metade do
   tamanho de interesse.
4. **A representação interna não ajuda na média (H11).** A média esconde efeitos opostos: +0,039 em covid19br e
   +0,041 em fakewhatsapp_br, −0,031 em fakebr. A decisão depende da fonte e do modelo (passa a inconclusiva
   sem fakebr, sem llm4br300, sem selau_pfn ou sem o RoBERTaCrawlPT). Ela fica abaixo da soma em todos os k (R6).
5. **Sem rótulos locais, a transferência continua fraca.** Com limiar 0,5, o macro-F1 médio fora da fonte é
   0,597 (ERM) e 0,612 (PoE). O selau_pfn segue o caso mais difícil (AUROC do PoE 0,617).

## Comparação com os adendos anteriores

| Adendo | O que mostrou | O que o A8 acrescenta |
|---|---|---|
| A4 | o limiar explica parte da queda fora da fonte | ajustar só o limiar rende menos que a soma em todos os k |
| A5 | PoE melhora o AUROC fora da fonte (BERTimbau) | mesmo padrão em XLM-R e RoBERTaCrawlPT |
| A6 | 50 rótulos locais rendem mais que mitigação + limiar | repete-se (0,742 contra 0,700); com 10 rótulos a ordem se inverte |
| A7 | aprender a combinar não ajuda em k = 50; a soma simples parecia ajudar em k ≈ 20 | a soma está confirmada em k = 20 |
| A8·L | soma com detectores lineares: H10a inconclusiva (+0,020) | com detectores ajustados, H10a é suportada (+0,025) |

A diferença entre as partes L e G não foi testada. Os ICs de H10a se sobrepõem, então os dados não mostram que
o ajuste fino seja necessário para a soma. O ganho sobre o detector é maior na parte L (+0,062) porque o
detector linear sozinho é pior (0,659 contra 0,691).

## Sensibilidades e verificações

- **H10b** é suportada em todas as sensibilidades. **H10c** é refutada em todas.
- **S3** (um sorteio por réplica) e **S4** (sem quase-duplicatas) mantêm H10a e H10b. **S5:** com critério de
  0,03, H10a fica inconclusiva e H10b suportada.
- **N1:** com o escore embaralhado, a soma piora (−0,071). O ganho não vem da soma em si.
- **V1:** SHA-256 de todos os arquivos conferido; código igual ao congelado. **V2:** 75.000 valores idênticos
  aos do A7. **V3:** diferença máxima de 4,9·10⁻⁶ para o embedding do A1. **V4:** nenhum ajuste degenerado.
  **V5:** sorteios da adaptação iguais aos da análise.

## Expectativas

- **E1** (H10a e H10b suportadas, efeito de 0,020 a 0,028): decisões confirmadas; H10a dentro da faixa, H10b
  acima dela (+0,032).
- **E2** (ganho menor na parte L): vale para H10a (+0,020 contra +0,025); para H10b ocorre o contrário.
- **E3** (H10c refutada ou inconclusiva): confirmada.
- **E5** (o ganho some perto de k = 50): só em parte. Ele cai, mas ainda é positivo (+0,010).

## Limitações

- Mesmas 5 fontes e mesmos itens da descoberta: a confirmação é em **detectores** novos, não em fontes novas.
- Duas sementes por modelo; três encoders de tamanho parecido.
- PoE escolhido no A5 nestes mesmos dados.
- Rótulos supostos corretos e sorteados ao acaso.
