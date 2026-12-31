# Panorama geral: o que o projeto já responde (E0 a A10 parte L, 2026-12-31)

Síntese dos achados em `achados/`. As decisões vêm dos pré-registros; nada aqui é um resultado novo. As perguntas são
as do [pré-projeto](../projeto/pre-projeto.md), §3.

## Pergunta central

| Parte | Situação | Resposta até aqui |
|---|---|---|
| **Quanto** do desempenho é proveniência? | respondida em três tipos de modelo | cerca de metade do ganho sobre o trivial (PSR 0,52 a 0,58) |
| **Por onde** entra? | parcial | a fonte está codificada nas representações; nos detectores lineares, nenhum dos quatro artefatos testados a explica sozinho (A10) |
| **Dá para reduzir?** | parcial | sim, um pouco, no treino; o ganho não se confirma em toda fonte nova. Rótulos locais rendem mais |

## Subperguntas

| | Pergunta | Situação | Evidência |
|---|---|---|---|
| SP1 | Identificabilidade | respondida | fonte recuperável do texto (macro-F1 0,79 no TF-IDF e 0,70 no congelado, em L4; acaso 0,20) |
| SP2 | Dependência | respondida | PSR 0,52, 0,58 e 0,55; queda fora da fonte de 0,18, 0,14 e 0,24 de macro-F1 (TF-IDF, congelado, ajustado) |
| SP3 | Mecanismos | respondida nos lineares; **aberta** no ajustado | quatro artefatos removidos, com placebo: dependência difusa (A10, parte L) |
| SP4 | Representações | respondida em boa parte | fonte linearmente recuperável; apagá-la ajuda o congelado, não o ajustado |
| SP5 | Famílias de modelos | parcial | lineares, congelado e três encoders ajustados; **faltam LLMs** |
| SP6 | Mitigação | respondida em boa parte | A5 a A9 |

## Hipóteses

| Hipótese | Decisão | Estudo |
|---|---|---|
| H1a, H1b, H1e — fonte identificável em L4, por rótulo e sem comprimento | inconclusivas | E1, A1 |
| H1c — distinguir os dois corpora de WhatsApp | **suportada** | E1, A1 |
| H2 — PSR ≥ 0,50 | **suportada** nos três modelos | E2, A1, A3 |
| H3a — queda fora da fonte ≥ 0,15 | **suportada** (TF-IDF e ajustado); inconclusiva no congelado | E2, A1, A3 |
| H3b — alguma transferência abaixo do acaso | não suportada nas fontes antigas; o A9 mostra um caso, sem ser teste dela | E2, A1, A9 |
| H4a a H4d — comprimento, metatexto, plataforma, entidades | **refutadas** nos lineares; ajustado por testar | A10 |
| H5a — fonte linearmente codificada | **suportada** | A2, A3 |
| H5b — apagar a fonte afeta mais o ID | **suportada** no congelado; **refutada** no ajustado | A2, A3 |
| H6 do pré-projeto — LLMs | não testada | E5 |
| H6a — o limiar explica ≥ 50% da queda | inconclusiva (TF-IDF, ajustado); refutada (congelado) | A4 |
| H6b — corrigir o limiar sem rótulos | **refutada** | A4 |
| H6c — 50 rótulos fecham metade da lacuna de limiar | **suportada** (TF-IDF, ajustado); inconclusiva (congelado) | A4 |
| H7a, H7b — mitigação melhora fora sem custo dentro | **suportada** (reponderação, PoE); **refutada** (adversário, Group DRO) | A5 |
| H7c — ganho em macro-F1 com limiar fixo | inconclusiva (reponderação, PoE); refutada (adversário, Group DRO) | A5 |
| H8a — mitigação acrescenta aos 50 rótulos | inconclusiva, positiva | A6 |
| H8b — detector supera só os 50 rótulos | **refutada** | A6 |
| H9a, H9c — detector ou mitigação acrescentam ao treino nos 50 rótulos | **refutadas** | A7 |
| H9b — treinar sobre os dois supera só ajustar o limiar | **suportada** | A7 |
| H10a — soma supera só os rótulos (20), fontes antigas | **suportada** (ajustados); inconclusiva (lineares) | A8 |
| H10b — soma supera o detector, fontes antigas | **suportada** | A8 |
| H10c, H11 — mitigação na soma; representação interna | **refutadas** | A8 |
| H12a — soma supera só os rótulos, fontes novas | **refutada** (lineares e ajustados) | A9 |
| H12b — soma supera o detector, fontes novas | **suportada** (lineares e ajustados) | A9 |
| H12c — PoE melhora o AUROC, fontes novas | suportada nos lineares, dependente do BRACE.br; inconclusiva nos ajustados | A9 |

A H7 do pré-projeto pedia redução de 25% da queda fora da fonte e PSR acima de 0,1. O A5 a reformulou; o critério
original não foi avaliado.

## A história que os dados contam

1. Detectores multifonte em português aprendem, em boa parte, de onde o texto veio.
2. Nos detectores lineares, essa dependência é difusa: comprimento, metatexto, marcas de plataforma e entidades não a
   explicam sozinhos, e tirar as marcas de plataforma até piora fora da fonte.
3. Isso aparece como queda forte fora da fonte. Entre 17% e 44% dela é limiar; o resto é ordenação pior.
4. Mitigar no treino melhora a ordenação, mas pouco, e em fontes novas o ganho depende do modelo e da fonte.
5. Com 50 rótulos da fonte nova, treinar só neles rende mais, em média, que o detector mitigado (A6 a A9). Com 20,
   isso vale nas fontes novas; nas antigas, os dois empatam.
6. Reaproveitar o detector junto com os rótulos só compensa quando ele é bom naquela fonte. O A8 parecia dar uma
   receita geral; o A9 mostrou o limite dela.

## O que falta

- **E3 no BERTimbau ajustado (A10, parte G):** desenho congelado; faltam código, notebooks e GPU. A exigência do
  pré-projeto (efeito de pelo menos três artefatos) já está cumprida nos lineares.
- **E5 (LLMs):** falta a família inteira.
- **Causa da inversão no FakeTrue.Br:** aberta; entra como exploratório na parte G do A10.
- **Revisão da orientação** dos pré-registros: pendente.
