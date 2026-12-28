# Achados — Adendo A5: mitigação do atalho de proveniência durante o treino (2026-12-28)

- **Pré-registro:** [projeto/preregistro_A5.md](../projeto/preregistro_A5.md), congelado em `d8e886e`/`2229675`
  antes de qualquer treino.
- **Execução:** `a5-finetune` com o notebook do A5 no Google Colab (1 T4; §7), bundle `22296757` (V1: código
  equivalente ao congelado). As 52 tarefas foram concluídas. `a5-analysis` confirmatório em CPU (≈30 min),
  com o código e os parâmetros congelados, sem alteração.
- **Resultados:** `results/a5/` (`report_a5.md`, tabelas, figuras, verificações).

## Decisões (Bonferroni, nível 98,75%)

ERM: AUROC LODO médio 0,753 (média de 3 sementes); macro-F1 LODO 0,586; AUROC intrafonte RG 0,867.

| Método | H7a Δ AUROC LODO (≥ 0,02) | H7b Δ AUROC intrafonte RG (não inf. −0,02) | H7c Δ macro-F1 LODO (≥ 0,03) | Mitigação efetiva |
|---|---|---|---|---|
| **rw** | **+0,026 [0,007; 0,044] suportada** | −0,003 [−0,006; 0,000] suportada | +0,010 [−0,014; 0,033] inconclusiva | **suportada** |
| **poe** | **+0,035 [0,014; 0,052] suportada** | −0,002 [−0,006; 0,001] suportada | +0,011 [−0,014; 0,034] inconclusiva | **suportada** |
| adv | −0,006 [−0,026; 0,013] **refutada** | −0,009 [−0,013; −0,004] suportada | −0,042 [−0,068; −0,015] **refutada** | **refutada** |
| dro | −0,006 [−0,025; 0,014] **refutada** | −0,002 [−0,005; 0,002] suportada | +0,002 [−0,025; 0,025] **refutada** | **refutada** |

A sensibilidade S1 usa como referência só o ERM rodado no ambiente do A5 (r1 e r2) e confirma todas as
decisões. Nela, o `rw` fica em +0,027 [0,007; 0,047] e o PoE em +0,036 [0,017; 0,056]. A diferença de
ambiente entre as sessões, portanto, não explica o resultado.

## O que funcionou

1. **A reponderação (`rw`) e o PoE são mitigações efetivas pelo critério pré-registrado.**
   - O AUROC fora da fonte melhora +0,026 no `rw` e +0,035 no PoE. Nos dois, o IC fica inteiro acima
     de 0, e a estimativa pontual passa do SESOI (0,02).
   - O desempenho dentro da fonte fica igual (no máximo −0,003).
   - As duas são as mitigações mais simples: só mudam a perda, sem módulo extra.
2. **No PoE, o ganho aparece em várias fontes (R5).**
   - Melhora o AUROC em 4 das 5 fontes: covid19br +0,035, Fake.br +0,080, fakewhatsapp_br +0,036 e
     selau_pfn +0,026.
   - Em nenhuma fonte o AUROC piora.
   - O `rw` ganha no Fake.br (+0,082) e no selau_pfn (+0,036).
3. **Nenhum método prejudica o desempenho dentro da fonte (H7b suportada nos 4).**

## O que não funcionou

1. **Os métodos que removem a fonte do escore não generalizam melhor.**
   - O `adv` reduz muito a dependência do escore em relação à fonte no RG: o η² da fonte no logito cai
     de 0,36 para 0,14. O `dro` também reduz (0,16).
   - Mesmo assim, os dois foram **refutados**.
   - O `adv` piora o macro-F1 fora da fonte (−0,042). As perdas aparecem no llm4br300 (AUROC −0,042,
     macro-F1 −0,091), no fakewhatsapp_br (AUROC −0,050) e no Fake.br (macro-F1 −0,061).
   - O `dro` piora o selau_pfn (AUROC −0,038).
   - **Tirar a fonte do escore não é o que gera a generalização fora da fonte.**
2. **O ganho de ranqueamento não vira acerto com o limiar fixo (H7c inconclusiva no `rw` e no PoE).**
   - O macro-F1 com limiar 0,5 melhora só +0,01, porque o problema de limiar descrito no A4 continua.
   - No selau_pfn, todos os métodos *pioram* o macro-F1 (de −0,01 a −0,06), mesmo quando o AUROC sobe.
   - A decomposição do A4 (R3) mostra o mesmo: `rw` e PoE reduzem a parte da queda devida ao
     ranqueamento (−0,012 e −0,020), mas não a parte devida ao limiar.
3. **A informação de fonte continua na representação (R1).**
   - A sonda na última camada decodifica a fonte quase tão bem quanto no ERM: macro-F1 de 0,602 no ERM
     e de 0,587 a 0,596 nos métodos.
   - Nenhum método "apaga" a proveniência. No máximo, o modelo passa a usá-la menos no escore.
4. **A melhora do pior grupo fora da fonte some quando se considera a semente.**
   - No LODO, o pior grupo vai de 0,105 no ERM r0 para 0,12–0,14 nos métodos.
   - Mas as outras sementes do próprio ERM dão 0,172 e 0,150.
   - A diferença está dentro da variação entre sementes, e o pior grupo continua muito baixo em todos.
   - (No RG, a melhora do pior grupo é grande: de 0,44 para 0,52–0,62.)
5. **Há bastante variabilidade entre sementes em algumas fontes.**
   - O dp do AUROC do ERM entre 3 sementes é 0,023 no Fake.br e 0,015 no llm4br300, contra 0,003 a
     0,005 em covid19br e selau_pfn.
   - Com uma semente só, as diferenças por fonte nessas fontes devem ser lidas com cautela.

## Leituras para o texto

- **A seleção da época pelo pior grupo na validação (R7, exploratória) reforça a mesma ordem.** O PoE
  chega a +0,040 de AUROC; o `dro` continua negativo.
- **Verificações:**
  - V1: o bundle é equivalente ao congelado.
  - V4: o ERM do A5 reproduz o do A3, com |ΔAUROC| ≤ 0,007 e correlação de Pearson ≥ 0,95. Não é bit a
    bit, porque o hardware difere entre Colab e Kaggle.
  - V5: o motor do A4 reproduz o A4 com diferença 0.
  - Nenhum reinício e nenhuma tarefa degenerada.
- **Limitações:**
  - Cada método tem 1 semente por fold.
  - Os hiperparâmetros são os valores padrão da literatura, sem busca. A refutação de `adv` e `dro` vale
    "com valores padrão".
  - Só há um modelo base (BERTimbau).

## Síntese

Duas mitigações simples aplicadas durante o treino, a reponderação por fonte × rótulo e o *product of
experts* com o prior P(y | fonte), reduzem de forma confirmatória o atalho de proveniência. Elas melhoram
o AUROC fora da fonte em +0,026 e +0,035, sem custo dentro da fonte. Os métodos que removem a fonte do
escore (adversário de fonte, Group DRO) reduzem a dependência da fonte, mas não melhoram, e em parte
pioram, a generalização. O ganho é de ranqueamento: com limiar fixo, o macro-F1 quase não muda. Por isso,
mitigar no treino é complementar a ajustar o limiar (A4), e não substitui esse ajuste.
