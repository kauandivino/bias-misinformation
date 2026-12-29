# Adendo A7 ao pré-registro — detector mitigado e rótulos locais juntos

> **Status:** ver [`preregistro_A7.yaml`](preregistro_A7.yaml). Enquanto `status: frozen`, este texto,
> `params.yaml` (seções `a7`, `a6`, `a4` e `seed`), o código em `src/provbias/a7` (e o que ele importa) e
> os arquivos com os hashes registrados definem a análise do adendo. Mudanças posteriores são **desvios**
> (§7). O portão `provbias.a7.common.require_frozen_a7` impede rodar `a7-joint` em modo confirmatório se o
> estado não estiver congelado ou se algum arquivo de entrada tiver mudado.

Base: [pré-registro original](preregistro.md) (`78794f1`) · [A4](preregistro_A4.md) (`3ee66a6`) ·
[A5](preregistro_A5.md) (`d8e886e`) · [A6](preregistro_A6.md) (`c62f653`) · achados do
[A6](../achados/2026-12-29_A6_mitigacao_mais_rotulos.md).

## 0. Motivação, perguntas e o que já se sabia

O A6 mostrou que, com 50 rótulos de uma fonte nova, um classificador simples treinado **só** neles
(macro-F1 0,749) supera o detector transferido com o limiar ajustado (0,709 com PoE). Mas ali os dois
sinais competiam: o detector usava os rótulos só para mover o limiar, e o classificador local ignorava o
detector. Falta a pergunta prática e conceitual: **usados juntos, eles superam cada um separado?** Se o
detector acrescenta algo a quem já tem rótulos locais, ele aprendeu algo que se transfere. Se não
acrescenta, o que ele sabe é redundante diante de 50 exemplos.

**Perguntas.**
1. O detector mitigado acrescenta desempenho a quem já treina nos rótulos locais? (H9a, principal)
2. Treinar sobre os dois rende mais que usar os rótulos só no limiar do detector? (H9b)
3. No uso conjunto, a **mitigação** no treino ainda importa, ou o detector comum serve igual? (H9c)

### 0.1 Conhecimento prévio dos dados (declaração)

| Quantidade | O que já se conhecia ao congelar |
|---|---|
| Só os rótulos, e detectores com limiar ajustado (todos os k e fontes) | tudo (A6) |
| **Qualquer valor do classificador conjunto** (H9a, H9b, H9c) | **nada**: nunca foi calculado em dados reais |
| Soma simples de escores (S2) e conjunto com TF-IDF (S4) | nada |

- As três hipóteses são **cegas quanto ao termo novo**, mas os termos de comparação são conhecidos. Em
  H9b, a comparação é com o sinal mais fraco dos dois (0,709 contra 0,749), então o suporte é provável.
  Quem carrega a pergunta é a **H9a**.
- `rw` e `poe` foram escolhidos no A5 nestes mesmos dados. A correção de Bonferroni segue sendo a dos 4
  métodos (98,75%), como no A6.
- O tamanho de interesse é o mesmo do A5 (H7c) e do A6: 0,03 de macro-F1.
- O código foi exercitado só com dados sintéticos (`tests/test_a7.py`) e, para o tempo de execução, com
  escores aleatórios.

**Escopo.** Só CPU; nenhum detector é treinado. Só o LODO, nas 5 fontes elegíveis.

## 1. Dados e artefatos congelados

| Artefato | Uso |
|---|---|
| `data/processed/corpus.parquet` | rótulos, textos e quase-duplicatas |
| `data/processed/a5/predictions.parquet` | P(falsa) dos detectores no LODO |
| `data/processed/embeddings/bertimbau_base/L0.npy` e índice | embedding do BERTimbau congelado (A1) |
| `data/processed/a6/draws.parquet` | só a verificação V2 |
| `data/processed/a6/base.parquet` | limiar 0,5 e desempenho dentro da fonte (R5) |

**Limitação de dados:** o A5 gravou, fora da fonte, só o **escore** dos detectores, não a representação
interna. O detector entra, portanto, como **um** número por item. Treinar sobre a representação ajustada
exigiria GPU e é outro estudo.

## 2. Desenho

### 2.1 Fontes, sorteios e avaliação

Idênticos aos do A6 (§2.1): 5 fontes, k ∈ {10, 20, 50, 100}, **k = 50** nas decisões, sorteio aleatório
simples, avaliação nos itens não sorteados. As sementes, os sorteios e as reamostras são os mesmos, de
modo que todas as receitas são comparadas nos mesmos itens.

### 2.2 Classificador conjunto

- **Atributos de cada item:** o embedding do BERTimbau congelado (padronizado com os textos sem rótulo da
  fonte, norma ≈ 1) e o logito do detector (padronizado com os escores sem rótulo da fonte).
- **Modelo:** o ridge do controle do A6 (alvos ±1, classes balanceadas, intercepto livre), com núcleo
  ⟨x_i, x_j⟩ + ρ z_i z_j, em que z é o logito e **ρ o peso do detector**.
- **Escolha de (α, ρ):** validação deixa-um-fora em forma fechada, **só dentro dos k rótulos**. α em 13
  valores de 10⁻³ a 10³ (= A6); ρ ∈ {0; 0,01; 0,1; 1; 10; 100; 1000}. Empate: maior α, depois menor ρ.
- **Os dois extremos estão contidos no modelo.** ρ = 0 é exatamente o controle "só os rótulos" do A6
  (testado); α e ρ grandes deixam só o detector. O dado decide a mistura.
- **Limiar:** regra K2 do A4/A6 (quantil com a prevalência suavizada dos k), igual em todas as receitas.
- **Uma classe só nos k:** não há o que aprender; usa-se o escore do detector.

### 2.3 Receitas comparadas

| Receita | Embedding | Detector | Rótulos |
|---|---|---|---|
| só os rótulos (A6) | sim | — | treinam e fixam o limiar |
| detector com limiar ajustado (A6) | — | sim | fixam o limiar |
| **conjunto** | sim | sim | treinam e fixam o limiar |
| conjunto com escore embaralhado (N1) | sim | ruído | treinam e fixam o limiar |

### 2.4 Estatística e incerteza

Idênticas às do A6 (§2.4), com o mesmo código:
- média, sobre as 5 fontes, do macro-F1 na fonte nova; pontual = média de 1.000 sorteios;
- 2.000 réplicas de bootstrap, com um sorteio por réplica;
- ruído de semente somado às réplicas, com a variância estimada nas 3 sementes do ERM **na mesma
  estatística** (por exemplo, o macro-F1 do conjunto com cada semente do ERM);
- ERM = média das 3 sementes;
- IC de 98,75% por hipótese.

## 3. Hipóteses, critérios e leituras

### 3.1 Com decisão (m ∈ {`rw`, `poe`}; k = 50)

| ID | Estatística | Suportada se | Refutada se |
|---|---|---|---|
| **H9a·m** (principal) | conjunto(m) − só os rótulos | Δ ≥ 0,03 **e** IC inf > 0 | IC sup < 0,03 |
| **H9b·m** | conjunto(m) − detector m com limiar ajustado | Δ ≥ 0,03 **e** IC inf > 0 | IC sup < 0,03 |
| **H9c·m** | conjunto(m) − conjunto(ERM) | Δ ≥ 0,03 **e** IC inf > 0 | IC sup < 0,03 |
| **Uso conjunto justificado·m** | conjunção | H9a·m e H9b·m suportadas | alguma refutada |

Nos demais casos, **inconclusiva**. A **direção** (positivo, negativo ou compatível com igualdade, pelo
IC de 98,75%) é sempre relatada ao lado da decisão. "Refutada" com direção positiva quer dizer: o ganho
existe, mas é menor que o tamanho de interesse.

### 3.2 Expectativas (registradas para transparência; não decidem nada)

- **E1.** H9a: direção positiva, com magnitude incerta em torno de 0,02 a 0,03. O detector deve ajudar
  mais onde ordena bem (covid19br, fakewhatsapp_br) e pouco no Fake.br e no selau_pfn.
- **E2.** H9b suportada.
- **E3.** H9c refutada, com diferença positiva e pequena: parte do ganho da mitigação já é suprida pelos
  rótulos.
- **E4.** O peso do detector cai com k (R2).

### 3.3 Leituras pré-registradas (descritivas, IC 95%)

- **R1 — orçamento:** níveis e os três contrastes em cada k. "O conjunto não perde para nenhum dos dois"
  em um k só se nenhum dos dois contrastes for negativo.
- **R2 — mistura:** frequência com que ρ = 0 é escolhido e fração da variância do escore que vem do
  detector, por fonte e k.
- **R3 — por fonte:** os três contrastes.
- **R4 — ranqueamento:** os mesmos níveis e contrastes em AUROC.
- **R5 — queda recuperada:** fração da queda dentro → fora da fonte recuperada por cada receita.
- **R6 — risco de um sorteio:** frequência com que o conjunto perde para cada sinal separado.
- **R7 — `adv` e `dro`** nos mesmos contrastes.

### 3.4 Controle negativo e sensibilidades

- **N1 — escore embaralhado.** O mesmo classificador conjunto, com o escore do PoE permutado entre os
  itens da fonte. O contraste com "só os rótulos" (macro-F1 e AUROC, IC 95%, sem ruído de semente) **não
  pode ser positivo**. Se for, um ganho em H9a pode vir da flexibilidade extra, e a leitura de H9a fica
  suspensa até a causa ser explicada.
- **S1.** H9c com o ERM só de r1 e r2.
- **S2.** Soma simples dos dois escores padronizados, sem aprender a mistura. Mostra se o resultado
  depende do classificador escolhido.
- **S3.** Retirada de uma fonte por vez. Se alguma mudar a decisão ou a direção, a conclusão é relatada
  como **dependente da fonte**.
- **S4.** TF-IDF no lugar do embedding, nos dois lados.
- **S5.** Avaliação sem as quase-duplicatas dos rotulados.

## 4. Execução

Comando `python -m provbias a7-joint` (estágio `a7_joint` no DVC), uma vez, com manifesto. **Relato
completo:** todas as fontes, métodos e k.

## 5. Verificações

- **V1.** Portão: estado congelado e hashes iguais.
- **V2.** Detectores com limiar ajustado e controles iguais aos gravados pelo A6, sorteio a sorteio
  (|Δ| ≤ 10⁻⁹). Se falhar, a execução **para**.
- **V3.** Testado em dados sintéticos: ρ = 0 reproduz o controle do A6; as perdas deixa-um-fora são as do
  ridge do A6 com o atributo acrescentado; rótulos não sorteados não afetam o escore; o resultado não
  depende da divisão em blocos.

## 6. Limitações conhecidas antes

- O detector entra só pelo escore (§1). Um nulo em H9a diz "o **escore** não acrescenta", não "o modelo
  ajustado não tem nada a acrescentar".
- Uma semente por método, 5 fontes tratadas como fixas e só o BERTimbau (como no A6).
- `rw` e `poe` escolhidos nestes dados: H9a e H9c podem ser otimistas.
- Rótulos supostos corretos e sorteados ao acaso.
- O classificador local vê a própria fonte e pode usar atalhos internos a ela. O A7 mede desempenho na
  fonte nova, não "compreensão de veracidade".

**Regras de parada:** nenhuma exclusão por desempenho; nenhum método, grade ou regra trocado depois dos
resultados.

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| — | Nenhum desvio. | — | — |

**Análises acrescentadas depois dos resultados (exploratórias, não decidem nada):** controle positivo com
escore sintético e soma simples em todos os k e em AUROC (`provbias.exploratory.a7_ceiling`,
`results/a7_exploratory/`). O controle positivo mostrou que o critério de 0,03 da H9a não era alcançável
pela mistura aprendida nem no caso favorável.

## 8. Congelamento

Congelado pelo assistente de pesquisa (Claude) por delegação do discente (Kauan Divino Pouso Mariano,
mensagem de 29/12/2026: "agora vamos testar o detector mitigado e os rótulos locais juntos, treinando
sobre os dois. Roda em CPU e segue o mesmo processo: congelar e depois rodar"). O congelamento usa
commits locais. A revisão formal da orientadora está pendente. O commit e os hashes ficam em
`preregistro_A7.yaml`.
