# Diagnóstico da falha da verificação V3 (B2) — adendo A2, brecha G1

**Sintoma.** Na grade de C estendida (`a2-cgrid`), os folds em que o C escolhido pertence à grade do A1
deveriam reproduzir o A1 exatamente (pré-registro A2, §5, V3). Isso vale para o E1 (diferença 0,0) e
para F1 e B4 do E2 (≤ 10⁻¹⁵), mas **não para o B2**: com o mesmo C, os escores diferem em 0,004–0,047, e
em um fold (LODO/Fake.br) o C escolhido muda por quase-empate na validação (0,01 → 1,0; diferença 0,37).

**Hipótese.** O B2 é o único modelo multiclasse com regressão logística `lbfgs`, cujo resultado depende da
ordem das somas em ponto flutuante feitas pelo OpenBLAS. O A1 rodou num único processo com 4 threads de
BLAS; o `a2-cgrid` roda em 4 processos paralelos (joblib/loky), cada um limitado a 1 thread. F1 e B4
(binários, `liblinear`) não usam BLAS e reproduzem o A1 exatamente.

**Teste** (`v3_b2_threads.py`, commit `64ebc66`). O script refaz o B2 do A1 no RG, fold 0, com a grade
do A1, duas vezes: com o número padrão de threads e com 1 thread.

```
BLAS: [('openblas', 4), ('openmp', 4), ('openblas', 4)]
threads padrão: C=0.1  max|Δ| vs A1 = 0.000e+00
1 thread: C=0.1  max|Δ| vs A1 = 8.028e-03
```

Com 4 threads o A1 é reproduzido **exatamente**. Com 1 thread aparece a mesma diferença observada no
`a2-cgrid` para esse fold (8,028 × 10⁻³). A causa está confirmada.

**Consequências.**
- O B2 não entra nas decisões reaplicadas em G1: o H2 usa o B4 e o H3a usa o F1. As decisões de G1
  continuam interpretáveis.
- O B2 da grade estendida (C escolhido e PSR com B2) **não é interpretado**.
- Lição de reprodutibilidade: modelos `lbfgs` multinomiais (o B2 do A1 e o B2 do E2 com TF-IDF) só se
  reproduzem bit a bit com o mesmo número de threads de BLAS, que os manifestos ainda não registram.
