# Adendo A10, parte G — os mesmos artefatos no BERTimbau ajustado

> **Status:** ver [`preregistro_A10G.yaml`](preregistro_A10G.yaml). O desenho e os critérios foram congelados no
> [A10](preregistro_A10.md) §4.2, antes de qualquer resultado. Este documento fixa a **implementação**, antes de rodar.
> O portão é `provbias.e3g.common.require_frozen_e3g`. Mudanças posteriores são **desvios** (§7).

## 0. O que já se sabe

- **Parte L, inteira:** H4a a H4d refutadas nos detectores lineares
  ([achados](../achados/2026-12-31_A10L_artefatos_detectores_lineares.md)). Nada do desenho mudou por causa dela.
- **BERTimbau ajustado no texto original:** desempenho dentro e fora da fonte (A3) e variação entre sementes (A3 e A5).
- **BERTimbau ajustado em texto sem um artefato:** nada.
- **RoBERTaCrawlPT no FakeTrue.Br, texto original:** ordena ao contrário nas 3 sementes (AUROC de 0,24 a 0,32 com o
  treino comum, A9).

A análise foi exercitada com dados sintéticos e, em escala real, com as predições do A3 mais ruído.

## 1. O que é herdado sem mudança

Textos, artefatos, placebos, fontes, critérios (i) a (v), bootstrap e nível de 99,375% (A10 §2 e §3); arquitetura,
receita e sementes do A3. Treino e validação usam a mesma condição de texto. Item que a condição não tocou usa exatamente
o texto original.

## 2. Tarefas

| Fase | Ajustes | O que é |
|---|---|---|
| `principal` | 50 | original e sem cada artefato; 5 folds com a fonte no treino (RG) e 5 fontes deixadas de fora (LODO) |
| `placebo` | 10 por artefato | só para artefato com queda pontual ≥ 0,03 na fase principal; o código aplica a regra e grava `plano_placebo.json` |
| `inversao` | 5 | exploratória: RoBERTaCrawlPT treinado nas fontes antigas, sem cada artefato, testado nas 4 fontes novas do A9 (1 semente) |

O detector do texto original é aplicado também aos textos sem cada artefato e aos placebos (trocas). O placebo usa o
sorteio 0. O notebook só mostra o macro-F1 de validação. Nenhum resultado de teste é impresso durante a rodada.

## 3. Ruído de semente e alcance

Cada detector ajustado é um sorteio. O desvio entre sementes vem de 3 sementes no texto original (A3 no RG, A3 e A5 no
LODO) e entra em cada réplica do bootstrap como ruído t de Student (10 graus de liberdade), por protocolo, fonte e
condição de treino. Some quando os dois lados usam o mesmo detector.

| | Desvio por fonte (macro-F1) | Meia-largura do IC no ensaio |
|---|---|---|
| Queda dentro da fonte (i) | 0,004 | ≈ 0,010 |
| Redução da distância (ii) | 0,018 fora da fonte | ≈ 0,040 |

**Consequência, declarada antes:** o critério (i) é medido com boa precisão. O (ii) e o (v) só se demonstram com
reduções acima de ≈ 0,04, e a do comprimento na parte L foi 0,039. Um efeito desse tamanho pode terminar
**inconclusivo**. A refutação por queda menor que 0,03 não é afetada.

As trocas (iii) usam um só detector por fold. A variação delas entre sementes não é conhecida e não entra no IC.

## 4. Análise

- **Decisões:** H4a a H4d·G e H4·G, com as regras do A10 §3.1. Placebo não treinado consta como "não calculado".
- **Leituras (IC de 95%):** R2 (células, efeitos e trocas), R4 (por fonte) e R5 (AUROC), como na parte L. R8 mede quanto da
  fonte uma sonda linear lê na representação interna, com e sem cada artefato.
- **Sensibilidades:** S1 (sem uma fonte por vez), S3 (trocas em todos os itens) e S4 (sem o ruído de semente).
- **Inversão:** exploratória, sem decisão. A faixa das 3 sementes do A9 serve de escala.

## 5. Verificações

- **V1.** Na GPU, o conteúdo do corpus, das divisões e dos textos reconstruídos é igual ao congelado. Na análise, o código
  que rodou é igual ao congelado e os SHA-256 das saídas conferem.
- **V2.** No texto original, a média de macro-F1 difere da do A3 em até 0,02 (RG) e 0,03 (LODO; ≈ 2,7 desvios da diferença
  entre duas sementes). A GPU pode ser outra, então não se exige igualdade. Se falhar, as decisões ficam **suspensas** até
  a causa ser encontrada.
- **V3.** Treinos degenerados seguem a regra de reinício do A3 e são relatados.

## 6. Pesos salvos

Os pesos da melhor época de cada detector são guardados à parte das saídas, para análises futuras. A análise deste adendo
não os usa. O padrão é meia precisão, e cada arquivo é relido na hora para medir a diferença nos escores. Eles vieram de
textos que não podem ser redistribuídos: ficam em repositório **privado** ([ADR 0007](decisoes/0007-licencas-e-redistribuicao.md)).
Se faltar espaço ou o envio falhar, a tarefa continua e a perda é registrada.

Análises feitas depois com esses pesos são **exploratórias**, salvo novo pré-registro.

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| — | nenhum até o congelamento | | |

## 8. Congelamento

Congelado pelo assistente de pesquisa (Claude), por delegação do discente (Kauan Divino Pouso Mariano) em 31/12/2026. A
revisão formal da orientadora está pendente. O commit e os hashes ficam em `preregistro_A10G.yaml`.
