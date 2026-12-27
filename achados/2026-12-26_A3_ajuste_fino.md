# Achados — Adendo A3: ajuste fino do BERTimbau-base (2026-12-26)

Pré-registro: [projeto/preregistro_A3.md](../projeto/preregistro_A3.md) (congelado em `2040def`/`e6b9366`).
Resultados: `results/encoders/bertimbau_base_ft/` (`finetune/`, `e2/main/`, `a2/`, `report/report_a3.md`).
Execução: Kaggle, 1× Tesla T4, 18 tarefas, 0 reinícios, 0 degeneradas; código da GPU conferido contra o congelado.

## Decisões (critérios congelados)

| Hipótese | Estimativa | IC 95% | Decisão |
|---|---|---|---|
| **H2·F** — PSR(B4, AUROC) no RG ≥ 0,50 | 0,553 | [0,544; 0,562] | **suportada** |
| H3a·F — queda média RG→LODO (macro-F1) ≥ 0,15 | 0,240 | por fonte | **suportada** |
| H5a·F — seletividade máx. da sonda de fonte ≥ 0,30 | 0,513 (camada 11) | [0,508; 0,518] | **suportada** |
| H5b·F — LEACE condicional: queda ID − queda OOD ≥ 0,02 | 0,008 | [0,003; 0,014] | **refutada** |
| H5·F — conjunção | — | — | **refutada** |

## Leituras

1. **O H2 do pré-projeto se confirma para o encoder ajustado.** Um modelo que só aprende proveniência (B4)
   recupera 55% do ganho do detector sobre o trivial. O atalho de proveniência explica mais da metade
   do desempenho mesmo no modelo mais forte testado.
2. **O ajuste fino melhora o detector de verdade, inclusive dentro das fontes.** AUROC agrupado
   0,851 → 0,910; AUROC intrafonte 0,781 → 0,858 (+0,076, o maior ganho). O PSR(B4) cai um pouco
   em relação ao congelado (0,583 → 0,553, Δ −0,029 [−0,039; −0,019]), mas fica acima do TF-IDF (0,521).
   B1 (fonte declarada) explica menos: PSR 0,729 → 0,626.
3. **R1: o ajuste para veracidade aumenta a fonte codificada.** Sonda src6 na última camada
   +0,018 [0,013; 0,023]; prov5 +0,030; gênero +0,023. O ganho cresce com a profundidade (camadas
   0–2 quase iguais). O modelo aprende veracidade e, junto, mais proveniência; os dois sinais não
   se separam linearmente.
4. **Generalização fora da fonte: o ranqueamento melhora, a decisão não.** No LODO (5 folds
   elegíveis) o AUROC sobe (0,689 → 0,756; +0,032 sobre o TF-IDF), mas o macro-F1 cai (0,606 → 0,576).
   Em covid19br e fakewhatsapp_br o macro-F1 OOD fica em ~0,42 (quase trivial). O limiar aprendido
   nas outras fontes não transfere: viés de calibração/prior por fonte. Por isso a queda do H3a aumenta
   com o ajuste fino (0,315 e 0,314 nessas duas fontes, contra 0,116 e 0,098 no congelado).
5. **H5b·F refutada: apagar a fonte quase não muda nada no modelo ajustado.** O efeito do LEACE
   condicional cai de 0,028 (congelado, A2) para 0,008, perto do controle aleatório (0,003). A fonte
   está mais misturada ao sinal de veracidade: removê-la linearmente não troca desempenho ID por OOD.
   O apagamento marginal ainda melhora o AUROC OOD em covid19br e fakewhatsapp_br, mas por fonte e
   sem padrão estável.
6. **Variabilidade entre sementes é pequena.** RG fold 0, 3 sementes: DP do AUROC 0,002 e do
   macro-F1 0,004. As diferenças acima são muito maiores. Os IC por bootstrap não incluem essa
   variabilidade.

## Limitações

- Uma semente por fold (+2 réplicas num fold); B2, WP e R fora do escopo, então H3b·F e H3c·F não foram avaliadas.
- A sonda e o apagamento usam a representação do encoder ajustado com sondas lineares, não a cabeça do detector.
- Atenção não determinística no backward: reexecuções não são bit a bit idênticas (§7).
- A primeira execução no Kaggle se perdeu ao fim da sessão interativa e não entrou na análise (§7).

## Contribuição para o projeto

Fecha o H2 do pré-projeto no cenário em que ele foi formulado (encoder ajustado) e mostra um padrão
coerente nos três níveis de modelo (TF-IDF, congelado, ajustado): o detector melhora, mas o atalho de
proveniência continua explicando mais da metade do ganho. O ajuste fino aumenta a fonte codificada,
e ela deixa de ser removível por apagamento linear. O principal custo fora da fonte é de limiar, não de ranqueamento.

## Atualização (2026-12-27, adendo A4)

A leitura 4 e a frase final ("o principal custo fora da fonte é de limiar, não de ranqueamento") foram
**testadas no A4** e ficam corrigidas em parte. No modelo ajustado, cerca de 44% da queda RG→LODO é
de limiar e 56% de ranqueamento. O limiar domina em covid19br e fakewhatsapp_br; o ranqueamento domina
em fakebr e selau_pfn. Ver [achados do A4](2026-12-27_A4_calibracao_limiar.md).
