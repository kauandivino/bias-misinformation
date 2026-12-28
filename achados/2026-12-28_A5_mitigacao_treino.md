# Achados — Adendo A5: mitigação do atalho de proveniência durante o treino (2026-12-28)

- **Pré-registro:** [projeto/preregistro_A5.md](../projeto/preregistro_A5.md), congelado em `d8e886e`/`2229675`
  antes de qualquer treino.
- **Execução:** `a5-finetune` numa única sessão do Google Colab (1 T4, ≈11 h), bundle `22296757`
  (V1: código equivalente ao congelado). 44 das 52 tarefas; `a5-analysis` confirmatório em CPU (≈33 min).
- **Desvios (§7):** 8 réplicas extras do ERM no LODO ausentes. A referência do ERM passou a ser só a semente
  do A3, e a variância de semente foi agrupada a partir de 2 fontes (2 g.l.). As duas regras foram
  fixadas antes de ver as métricas de teste.
- **Resultados:** `results/a5/` (`report_a5.md`, tabelas, figuras, verificações).

## Decisões (Bonferroni, nível 98,75%)

| Método | H7a Δ AUROC LODO (≥ 0,02) | H7b Δ AUROC intrafonte RG (não inf. −0,02) | H7c Δ macro-F1 LODO (≥ 0,03) | Mitigação efetiva |
|---|---|---|---|---|
| rw | +0,023 [−0,005; 0,052] inconclusiva | −0,003 [−0,006; 0,000] suportada | +0,020 [−0,002; 0,042] inconclusiva | inconclusiva |
| **poe** | **+0,032 [0,000002; 0,060] suportada** | −0,002 [−0,006; 0,001] suportada | +0,021 [−0,002; 0,045] inconclusiva | **suportada (frágil)** |
| adv | −0,008 [−0,039; 0,020] inconclusiva | −0,009 [−0,013; −0,004] suportada | −0,031 [−0,055; −0,006] **refutada** | inconclusiva |
| dro | −0,009 [−0,037; 0,022] inconclusiva | −0,002 [−0,005; 0,002] suportada | +0,013 [−0,014; 0,035] inconclusiva | inconclusiva |

ERM (A3): AUROC LODO médio 0,756; macro-F1 LODO 0,576; AUROC intrafonte RG 0,867.

## Leituras

1. **O PoE é o único método que cumpre o critério, mas por uma margem desprezível.**
   - O limite inferior do IC é +0,000002, e quase toda a largura vem da variabilidade de semente.
   - Essa variabilidade foi estimada com só 2 graus de liberdade (desvio §7). As duas fontes discordam
     muito: o dp do AUROC entre sementes é 0,003 no covid19br e 0,025 no fakebr.
   - Com a variância do fakebr no lugar da média, o IC passaria a incluir 0 e o resultado ficaria
     inconclusivo.
   - **Leitura honesta:** o PoE (e o `rw`) mostra um ganho pontual de AUROC fora da fonte do tamanho do
     SESOI, +0,02 a +0,03. A evidência confirmatória, porém, está no limite, e o resultado não deve ser
     apresentado como robusto.
2. **Nenhum método custa desempenho dentro da fonte.**
   - H7b é suportada nos 4 métodos: a queda máxima é de 0,009, no `adv`.
   - Mitigar não sacrificou o desempenho intrafonte.
3. **O ganho do `rw` e do PoE vem de poucas fontes (R5).**
   - Fake.br: +0,07 de AUROC nos dois, com IC acima de 0.
   - covid19br: +0,09 de macro-F1 no PoE e +0,06 no `rw`.
   - Nas outras fontes, as diferenças são compatíveis com zero.
   - No llm4br300 o ERM já tem AUROC 0,976, então não há margem para ganho.
4. **Tirar a fonte da representação não é o mesmo que generalizar fora da fonte.**
   - O `adv` reduz muito a dependência do escore em relação à fonte no RG: η² da fonte no logito cai
     de 0,36 para 0,14. O `dro` também reduz (0,16).
   - Mesmo assim, nenhum dos dois melhora o AUROC fora da fonte.
   - O `adv` piora o macro-F1 OOD (H7c refutada), com perdas no llm4br300 (−0,09) e no Fake.br (−0,05).
   - A sonda na última camada mostra que a fonte continua quase tão decodificável quanto no ERM:
     macro-F1 da sonda src6 de 0,602 no ERM e 0,587 no `adv`. A informação de fonte não sai da
     representação; o adversário só a desacopla do escore.
5. **Os métodos melhoram o pior grupo dentro da fonte, mas pouco fora dela.**
   - RG: pior grupo de 0,44 no ERM para 0,52–0,62.
   - LODO: de 0,105 para 0,12–0,14, ainda muito baixo.
   - Fora da fonte continua havendo grupos (fonte × rótulo) quase inteiramente errados.
6. **Decomposição do A4 (R3).**
   - O `rw` e o PoE reduzem a queda RG→LODO, principalmente na parte de ranqueamento: −0,012 e −0,020.
   - O `adv` aumenta a queda (+0,022), toda na parte de limiar.
   - Os métodos não resolvem o problema de limiar identificado no A4.
7. **A seleção da época pelo pior grupo na validação (R7, exploratória) não muda o quadro.** Com ela, o
   PoE chega a +0,037 de AUROC e +0,032 de macro-F1, mas isso é pós-hoc.

## Verificações

- **V1:** o bundle é equivalente ao congelado.
- **V4:** o ERM do A5 reproduz o do A3, com |ΔAUROC| ≤ 0,007 e correlação de Pearson ≥ 0,95. Não é bit a
  bit, porque o hardware e a versão diferem entre Colab e Kaggle; em `RG_0`, a época escolhida mudou de 3
  para 2.
- **V5:** o motor do A4 reproduz o A4 com diferença 0.
- Nenhum reinício e nenhuma tarefa degenerada.

## Limitações

- **Semente:** cada método tem 1 semente por fold, e a variância do ERM foi estimada com 2 g.l. (§7).
- **Hiperparâmetros:** usados os valores padrão da literatura, sem busca. Um resultado nulo significa
  "não mitigou com valores padrão".
- **Pior grupo:** a medida é sensível a grupos pequenos.

## Síntese para o texto

Mitigações padrão aplicadas durante o treino (reponderação, PoE, adversário de fonte, Group DRO) não
reduzem o atalho de proveniência de forma robusta. O PoE e a reponderação dão um ganho fora da fonte
pequeno e consistente, +0,02 a +0,03 de AUROC, concentrado no Fake.br, sem custo dentro da fonte. Esse
ganho só cumpre o critério pré-registrado no PoE, e por margem nula. Os métodos que removem a fonte do
escore (adversário, DRO) não melhoram a generalização, o que indica que a dependência de fonte não é,
sozinha, a causa da queda fora da fonte.
