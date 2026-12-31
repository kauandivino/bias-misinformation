# ADR 0011 — Neutralizar artefatos por remoção, com placebo pareado em dose

- **Data:** 2026-12-31 · **Status:** aceita (adendo A10, Estudo 3)

## Contexto
O pré-projeto (§9.6) mede o efeito de cada artefato treinando e testando com e sem ele. Tirar texto, porém, sempre tira
informação. Num ensaio com ruído puro, sem artefato, os três critérios da H4 foram cumpridos.

## Decisão
1. Neutralizar por **remoção**, com uma regra única que não vê fonte nem rótulo.
2. Comparar cada artefato com um **placebo** que remove a mesma quantidade de palavras sem mirar o artefato, e exigir que
   o efeito o supere.
3. No comprimento, o placebo remove o mesmo total por fonte e **mantém a ordem de tamanho**: a diferença entre os dois é o
   sinal de tamanho.
4. Léxicos próprios em `provbias.e3.texts`, sem alterar `provbias.text.lexicons`, do qual dependem estágios congelados.

## Alternativas
- **Máscara no lugar de remoção** (`[ENT]`): rejeitada, porque a máscara ainda conta quantas entidades havia.
- **Reescrita por LLM:** preservaria o conteúdo, mas exige validação humana. Fica para o E5.
- **Reconhecedor de entidades treinado:** rejeitado por ora; traria dependência nova ao ambiente congelado.
- **Placebo de corte proporcional ao tamanho:** rejeitado; deixaria textos medianos com 2 ou 3 palavras.

## Consequências
O critério fica mais duro que o do pré-projeto. A quantidade removida é controlada, mas não a importância das palavras.
