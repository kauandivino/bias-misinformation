# Achados — Adendo A4: calibração e limiar de decisão fora da fonte (2026-12-27)

- **Pré-registro:** [projeto/preregistro_A4.md](../projeto/preregistro_A4.md), congelado em `3ee66a6`/`cef7aa4`
  antes de qualquer cálculo nos dados reais.
- **Execução:** `a4-calibration` confirmatório, árvore limpa, 312 s em CPU.
- **Resultados:** `results/a4/` (`report_a4.md`, tabelas, figuras, verificações).
- **Dados:** predições por item já congeladas do TF-IDF (E2), do BERTimbau congelado (A1) e do ajustado
  (A3), RG × LODO, 5 fontes elegíveis. Nenhum modelo foi retreinado.

## Decisões (critérios congelados)

| Hipótese | TF-IDF | Congelado | **Ajustado (primário)** |
|---|---|---|---|
| **H6a** — fração da queda RG→LODO devida ao limiar ≥ 0,50 | 0,395 [0,346; 0,455] inconclusiva | 0,168 [0,083; 0,240] **refutada** | 0,442 [0,401; 0,479] inconclusiva |
| **H6b** — EM sem rótulos (U2) fecha ≥ 25% da lacuna | −1,24 **refutada** | −2,45 **refutada** | −0,26 **refutada** |
| **H6c** — 50 rótulos (K1) fecham ≥ 50% da lacuna | 0,80 [0,48; 1,04] **suportada** | 0,55 [−0,17; 1,10] inconclusiva | 0,89 [0,66; 1,04] **suportada** |

## Leituras

1. **O limiar explica uma parte grande, mas minoritária, da queda fora da fonte.**
   - No ajustado, 44% da queda de macro-F1 RG→LODO (0,240) é limiar e 56% é ranqueamento.
   - No TF-IDF, 40% é limiar; no congelado, só 17%.
   - **Isso corrige em parte a leitura do A3** ("o principal custo fora da fonte é de limiar"). O
     limiar pesa muito, mas a maior parte da perda continua sendo de ranqueamento.
2. **Há dois tipos de deslocamento, conforme a fonte** (frações por fonte são descritivas e instáveis
   quando a queda é pequena).
   - **De limiar:** covid19br e fakewhatsapp_br. No ajustado, o macro-F1 OOD sai de 0,42 com limiar
     fixo para 0,68 e 0,64 com o limiar ótimo, perto do ID (0,73 e 0,74). Cerca de 70–80% da queda é
     limiar. O modelo prevê 90% e 94% dos itens como fake, quando a prevalência real é 38% e 48%.
   - **De ranqueamento:** fakebr e selau_pfn. No ajustado, o Fake.br cai de 0,986 (ID) para 0,686
     mesmo com o limiar ótimo, e o Selau de 0,676 para 0,503. Corrigir o limiar quase não ajuda.
3. **Corrigir sem rótulos piora (H6b refutada nos três modelos, a expectativa E2 se confirmou).**
   - O EM de Saerens supõe que só a prevalência mudou e que as probabilidades estão calibradas. Entre
     fontes, quem muda é o próprio escore, então o EM "acredita" no modelo e amplifica o erro.
   - Exemplo, covid19br no ajustado: priori estimada de 0,96 contra 0,38 real.
   - U1 e U2 baixam o macro-F1 OOD em todos os modelos.
   - **Recomendação prática:** não usar correção de prevalência por EM para levar um detector a uma
     fonte nova.
4. **Poucos rótulos resolvem quase toda a parte de limiar (H6c suportada no TF-IDF e no ajustado).**
   - Com 50 itens rotulados da fonte nova, o limiar ótimo nos k (K1) fecha 80% (TF-IDF) e 89%
     (ajustado) da lacuna.
   - O método mais simples foi o melhor em todos os k: usar a **prevalência dos k** para fixar a
     fração prevista como fake (K2). Ele fecha 94% da lacuna no ajustado com k = 50 e 79% já com
     k = 10. É uma leitura descritiva (R1), não uma decisão.
   - **Saber só a prevalência basta** (R7): o oráculo de prevalência (O1) fecha 100% da lacuna no
     TF-IDF e no ajustado. O defeito de limiar é, na essência, a taxa prevista de fake desalinhada da
     prevalência da fonte nova.
   - O Platt (K3) é pior, e frágil onde o ranqueamento fora da fonte é fraco (inclinação ≤ 0 em até
     38% dos sorteios no Selau).
5. **Corrigido o limiar, a vantagem de ranqueamento do ajustado vira vantagem de decisão** (R2).
   - Com limiar fixo, o ajustado é o pior fora da fonte: 0,576, contra 0,587 do TF-IDF e 0,606 do
     congelado.
   - Com o limiar ótimo é o melhor: 0,690, contra 0,664 do TF-IDF (+0,026, difere) e 0,643 do
     congelado (+0,047, difere).
   - Com 50 rótulos (K1): +0,050 sobre o congelado (difere) e +0,028 sobre o TF-IDF (IC
     [−0,003; 0,059], compatível com igualdade).
6. **Calibração** (R5).
   - O ajustado é o pior calibrado fora da fonte (ECE 0,333, contra 0,25 do TF-IDF e 0,22 do
     congelado).
   - Platt com 50 rótulos leva a ECE a ≈ 0,07 nos três modelos.
   - A temperatura sozinha reduz a ECE pela metade, mas não muda nenhuma decisão (V4).
   - As posteriores do EM pioram a calibração.

## Verificações

- **V2 ok:** o FIX reproduz o H3a exatamente nos três modelos (|Δ| = 0).
- **V4 ok.**
- **V3 falhou em 2 de 54 checagens:** TF-IDF, posteriores do EM em covid19br e mumin_pt, |Δ AUROC| ≤ 7,7e-6.
  - Causa: o EM fica na borda (π ≈ 1) e o arredondamento junta escores.
  - As decisões não são afetadas (0 divergências).
  - Registrado no §7.
- **V5:** 22 combinações com recuo > 5%, quase todas do K3 ou do MuMiN-PT. O K1 com k = 50 recua em ≤ 0,3% nas fontes elegíveis (§7).

## Limitações

- Só LODO e só o detector.
- O oráculo com ajuste cruzado é conservador.
- As frações são razões e ficam instáveis quando a lacuna é pequena: no congelado a lacuna é de
  0,037, daí o IC largo do H6c.
- Os métodos com k supõem uma amostra aleatória rotulada da fonte nova.
- Uma semente por fold nos modelos, herdado dos estudos anteriores.

## Contribuição para o projeto

- **Quantifica pela primeira vez** quanto da falha fora da fonte é decisão (limiar) e quanto é
  conhecimento (ranqueamento): no modelo ajustado, cerca de 44% contra 56%.
- **Mostra que a correção sem rótulos mais usada na literatura de mudança de priori falha aqui** e
  explica por quê.
- **Dá uma receita barata e eficaz:** rotular cerca de 50 itens da fonte nova e alinhar a taxa prevista
  à prevalência deles.
- **Reposiciona o modelo ajustado:** ele é o pior fora da fonte com limiar fixo e o melhor quando o
  limiar é corrigido.
- **Não muda o diagnóstico central do projeto:** mais da metade da perda fora da fonte é de
  ranqueamento, ou seja, aprendizado que não se transfere.

## Atualização (2026-12-29, adendo A6)

A receita "rotular cerca de 50 itens e alinhar a taxa prevista" foi comparada, no
[A6](2026-12-29_A6_mitigacao_mais_rotulos.md), com treinar um classificador **só** nesses 50 rótulos. Com
50 rótulos, treinar neles rende mais (macro-F1 médio de 0,749, contra 0,682 do ERM com limiar ajustado). O
H6c continua válido: os rótulos fecham a lacuna de *limiar*. A recomendação prática passa a valer sobretudo
para orçamentos menores (≈10–20 rótulos).
