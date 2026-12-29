# Adendo A6 ao pré-registro — mitigação no treino + poucos rótulos no limiar

> **Status:** ver [`preregistro_A6.yaml`](preregistro_A6.yaml). Enquanto `status: frozen`, este texto,
> `params.yaml` (seções `a6`, `a4` e `seed`), o código em `src/provbias/a6` e os arquivos com os hashes
> registrados definem a análise do adendo. Mudanças posteriores são **desvios** (§7). O portão
> `provbias.a6.common.require_frozen_a6` impede rodar `a6-combine` em modo confirmatório se o estado não
> estiver congelado ou se algum arquivo de entrada tiver mudado.

Base: [pré-registro original](preregistro.md) (`78794f1`) · [A4](preregistro_A4.md) (`3ee66a6`) ·
[A5](preregistro_A5.md) (`d8e886e`) · achados do [A4](../achados/2026-12-27_A4_calibracao_limiar.md) e do
[A5](../achados/2026-12-28_A5_mitigacao_treino.md).

## 0. Motivação, perguntas e o que já se sabia

A queda fora da fonte tem duas partes (A4): **limiar** (~44% no modelo ajustado) e **ranqueamento**
(~56%). O A4 mostrou que 50 rótulos da fonte nova corrigem quase toda a primeira. O A5 mostrou que duas
mitigações no treino, a reponderação (`rw`) e o produto de especialistas (`poe`), melhoram a segunda,
mas o ganho não chega à decisão com limiar 0,5. A receita natural é **juntar as duas**: treinar para
ordenar melhor e usar poucos rótulos para acertar o limiar.

**Perguntas.**
1. Com os mesmos 50 rótulos, a mitigação no treino ainda acrescenta desempenho de decisão, ou os
   rótulos sozinhos bastam? (H8a)
2. Dados 50 rótulos da fonte nova, vale a pena ter um detector treinado em **outras** fontes, ou é
   melhor treinar só nesses 50? (H8b)
3. Quanto cada ingrediente contribui, quanto da queda é recuperado, quantos rótulos bastam e qual é o
   risco de um sorteio ruim? (R1–R6)

### 0.1 Conhecimento prévio dos dados (declaração)

**Este adendo não é cego.** Ele reanalisa predições que já existiam, e parte da resposta de H8a já foi
vista. Declarar isso é condição para interpretar o resultado (Weston et al., 2019).

| Quantidade | O que já se conhecia | Fonte |
|---|---|---|
| macro-F1 fora da fonte com K2@50, contra o **ERM r0** | ERM 0,684; `rw` 0,700 (Δ +0,016 [0,007; 0,024]); `poe` 0,709 (Δ +0,025 [0,017; 0,033]); `adv` Δ −0,009; `dro` Δ −0,001 | A5, R3 |
| o mesmo com limiar 0,5 e com limiar ótimo (O2) | todos os valores | A5, R3 |
| macro-F1 com limiar 0,5 das sementes r1 e r2 do ERM | todos, por fonte | A5, R6 |

**O que não se conhecia ao congelar:**
- qualquer valor do **controle treinado só nos rótulos** (H8b): nunca foi calculado;
- o K2@50 das sementes **r1 e r2** do ERM. A referência de H8a (média de 3 sementes) e o ruído de
  semente dessa estatística são, portanto, inéditos;
- os contrastes de `rw` e `poe` com K1, K3 e k ≠ 50, e por fonte. O motor do A4 os calculou no A5 e
  eles estão gravados em `decomposition_replicates.parquet`, mas não foram relatados nem consultados;
- o risco por sorteio (R5) e as sensibilidades S1–S5.

**Consequências para o desenho:**
- **H8a é uma confirmação parcial.** Ela testa se o ganho já visto resiste a uma referência mais justa
  (3 sementes), ao ruído de semente e à correção de multiplicidade. **H8b é um teste cego.**
- **O menor efeito de interesse não foi ajustado ao que se viu.** H8a usa 0,03, o valor que o A5 fixou
  para o macro-F1 (H7c) antes de qualquer treino. As estimativas já vistas (0,016 e 0,025) ficam
  **abaixo** dele. Reduzi-lo agora tornaria a hipótese fácil de suportar por construção.
- **`rw` e `poe` foram escolhidos entre quatro métodos, nestes mesmos dados.** Suas estimativas tendem
  a ser otimistas (maldição do vencedor). A correção de Bonferroni continua sendo a dos **4** métodos
  (98,75%), embora só 2 tenham decisão. Isso não elimina o viés de seleção; só uma replicação com
  sementes ou modelo novos o elimina (§6).

O código foi exercitado só com dados sintéticos (`tests/test_a6.py`), e o tempo de execução, com
escores aleatórios.

**Escopo.** Só CPU. Nenhum detector é treinado. Só o LODO, nas 5 fontes elegíveis.

## 1. Dados e artefatos congelados

| Artefato | Uso |
|---|---|
| `data/processed/corpus.parquet` | rótulos, textos e grupos de quase-duplicatas (`cluster_id`) |
| `data/processed/a5/predictions.parquet` | P(falsa) no LODO: ERM (r0, r1, r2), `rw`, `poe`, `adv`, `dro`; e no RG, ERM r0 |
| `data/processed/embeddings/bertimbau_base/L0.npy` e índice | representação do controle (BERTimbau congelado, A1) |
| `data/processed/a5/decomposition_replicates.parquet` | só a verificação V2 |
| `results/a5/seed_variability_lodo.csv` | só a verificação V3 |

Hashes em `preregistro_A6.yaml`.

## 2. Desenho

### 2.1 Unidade, fontes e sorteio dos rótulos

- **Fontes:** as 5 elegíveis (≥ 50 itens por classe): covid19br, fakebr, fakewhatsapp_br, llm4br300 e
  selau_pfn. Cada uma é "a fonte nova" uma vez.
- **Rótulos:** k itens em sorteio aleatório simples, sem estratificar e sem reposição. A avaliação usa
  os itens **não sorteados**. Os textos da fonte nova estão disponíveis; só os rótulos custam.
- **Grade:** k ∈ {10, 20, 50, 100}. **k = 50** é o orçamento das decisões (= A4).
- **Pareamento:** todos os modelos e controles usam os mesmos sorteios e são avaliados nos mesmos
  itens. O motor, as sementes e os sorteios são os do A4 (`a4.engine`, importado sem mudança).

### 2.2 Receitas comparadas

| Receita | Detector | Rótulos da fonte nova |
|---|---|---|
| ERM, limiar 0,5 | ajuste comum (média de 3 sementes) | — |
| método, limiar 0,5 | `rw` ou `poe` (A5) | — |
| ERM + k rótulos | ajuste comum | limiar |
| **método + k rótulos (receita completa)** | `rw` ou `poe` | limiar |
| só os k rótulos (controle) | nenhum | treinam o classificador **e** fixam o limiar |

- **Regra do limiar: K2.** O limiar é o quantil que iguala a fração prevista como falsa à prevalência
  suavizada dos k rótulos, (n_falsas + 1)/(k + 2). É a receita recomendada pelo A4 e a que o A5
  pré-registrou na R3. O K1 (limiar ótimo nos k), método de decisão do A4, entra como sensibilidade (S2).

### 2.3 Controle "só os rótulos"

É a alternativa que qualquer usuário com 50 rótulos teria: treinar direto neles. Ele foi desenhado para
ser um **adversário forte**, não um espantalho.

- **Representação:** média da última camada do BERTimbau congelado (o mesmo modelo de partida dos
  detectores), padronizada com os textos sem rótulo da própria fonte.
- **Classificador:** ridge com alvos ±1, classes balanceadas e intercepto livre. A penalidade é
  escolhida por validação deixa-um-fora **dentro** dos k rótulos, em 13 valores de 10⁻³ a 10³ (escala em
  que cada item tem norma ≈ 1). Empate: maior penalidade.
- **Limiar:** a mesma regra K2, com os mesmos rótulos. O contraste isola, assim, a **ordenação** dos
  itens, que é o que muda entre os dois lados.
- **Uma classe só nos k:** prevê sempre a classe observada.
- **O que o controle aprende:** ele vê a própria fonte, então pode usar atalhos **internos** a ela
  (por exemplo, comprimento no Fake.br). Isso o favorece. Se a receita completa perder para ele, a
  leitura é "50 rótulos locais valem mais que o detector transferido", e não "o controle entende
  veracidade".

### 2.4 Estatística e incerteza

- **Estatística:** média simples, sobre as 5 fontes, do macro-F1 na fonte nova. Pontual: média de 1.000
  sorteios por fonte e k.
- **Referência:** o ERM é a média das 3 sementes (r0, r1, r2), como no A5.
- **Bootstrap:** 2.000 réplicas, com itens reamostrados dentro de cada rótulo e **um** sorteio de k por
  réplica. Os k itens saem dos itens distintos da reamostra. As 1.000 primeiras réplicas são as do A4 e
  do A5. O IC inclui, portanto, a sorte do sorteio.
- **Ruído de semente** (regra do A5): soma-se às réplicas um ruído gaussiano com variância
  (1/S²) Σ_s [σ̂²_s(A) + σ̂²_s(B)/3]. σ̂_s é o DP entre as 3 sementes do ERM, na mesma fonte e na
  **mesma estatística** (por exemplo, K2@50); A é o termo do método (uma semente) e B o do ERM (média de
  3). O controle não tem semente de treino. Sementes `("a6", "seed_noise", rótulo)`.
- **Multiplicidade:** Bonferroni em 4 métodos, IC de 98,75% por hipótese (§0.1).

## 3. Hipóteses, critérios e leituras

### 3.1 Com decisão (m ∈ {`rw`, `poe`})

| ID | Estatística (k = 50) | Suportada se | Refutada se |
|---|---|---|---|
| **H8a·m** | [m + K2] − [ERM + K2]: o que a **mitigação** acrescenta aos rótulos | Δ ≥ 0,03 **e** IC inf > 0 | IC sup < 0,03 |
| **H8b·m** | [m + K2] − [só os rótulos]: o que o **detector** acrescenta aos rótulos | Δ ≥ 0,03 **e** IC inf > 0 | IC sup < 0,03 |
| **Receita completa·m** | conjunção | H8a·m e H8b·m suportadas | alguma refutada |

Nos demais casos, **inconclusiva**.

**Direção, sempre relatada ao lado da decisão:** "positivo" se o IC de 98,75% fica acima de 0,
"negativo" se fica abaixo, "compatível com igualdade" caso contrário. Um ganho pode ser *positivo* e, ao
mesmo tempo, ter H8a *refutada*: isso quer dizer que ele existe, mas é menor que o tamanho de interesse.
O texto não pode omitir nenhuma das duas partes.

O terceiro ingrediente, os rótulos ([m + K2] − [m com limiar 0,5]), fica como leitura (R1), porque o
valor já é praticamente conhecido (≈ +0,10 a +0,11) e um teste não informaria nada.

### 3.2 Expectativas (registradas para transparência; não decidem nada)

- **E1.** H8a: direção positiva no `poe`, com magnitude perto ou abaixo de 0,03. Suporte é improvável.
- **E2.** H8b: sem previsão firme. Espera-se que o detector ganhe onde o ranqueamento transfere
  (llm4br300, covid19br) e perca no Fake.br, em que poucos itens locais podem bastar.
- **E3.** A interação entre mitigação e rótulos (R2) é perto de zero: os ganhos se somam.

### 3.3 Leituras pré-registradas (descritivas, IC 95%)

"Positivo" ou "negativo" só se o IC excluir 0.

- **R1 — escada de ingredientes:** nível de cada receita (com o limiar ótimo como teto) e o efeito de
  cada ingrediente.
- **R2 — interação:** ganho dos rótulos no método − ganho dos rótulos no ERM.
- **R3 — orçamento:** níveis e contrastes para todo k e para K1, K2 e K3; e equivalência em rótulos,
  [m + K2@k] − [ERM + K2@50], para dizer quantos rótulos a mitigação poupa.
- **R4 — por fonte:** os contrastes de H8a, H8b e da receita completa contra o ERM com limiar 0,5.
- **R5 — risco de um sorteio:** fração dos 1.000 sorteios em que a receita fica abaixo do ERM com
  limiar 0,5, e percentis 5 e 95 do macro-F1, por fonte e k.
- **R6 — queda recuperada:** fração da queda dentro → fora da fonte (ERM, limiar 0,5) recuperada por
  cada receita (IC só dos itens, por ser uma razão).
- **R7 — `adv` e `dro`** nos mesmos contrastes, para relato completo.

### 3.4 Sensibilidades (relatadas ao lado; não substituem a decisão)

- **S1.** ERM de referência só com r1 e r2 (mesmo ambiente dos métodos).
- **S2.** K1 no lugar de K2 nos detectores.
- **S3.** Retirada de uma fonte por vez. Com só 5 fontes, uma delas pode carregar o resultado. Se alguma
  retirada mudar a direção ou a decisão, a conclusão é relatada como **dependente da fonte**.
- **S4.** Controle com TF-IDF no lugar do BERTimbau congelado.
- **S5.** Avaliação sem os itens quase duplicados (`cluster_id`) dos k rotulados. Em fakewhatsapp_br,
  47% dos itens têm alguma quase-duplicata na própria fonte, o que favorece o controle em H8b.

## 4. Execução

Comando `python -m provbias a6-combine` (estágio `a6_combine` no DVC), com manifesto. **Relato
completo:** todas as fontes, métodos, k e regras.

## 5. Verificações

- **V1.** Portão: estado congelado e hashes iguais.
- **V2.** FIX, O2, K1–K3 e o desempenho dentro da fonte iguais às réplicas gravadas pelo A5 (|Δ| ≤ 10⁻⁹),
  no pontual e nas 1.000 réplicas em comum. Se falhar, a execução **para**.
- **V3.** Limiar 0,5 dos 7 modelos igual à tabela do A5, inclusive r1 e r2. Se falhar, **para**.
- **V4.** Fração de sorteios com uma classe só, sinalizada se > 5% com k ≥ 20.
- **V5.** Embeddings e predições alinhados por `rid`; rótulos das predições iguais aos do corpus.
- **V6.** O resultado não depende da divisão em blocos paralelos (testado em dados sintéticos).

## 6. Limitações conhecidas antes

- **Conhecimento prévio e seleção** (§0.1): H8a não é cega, e `rw`/`poe` foram escolhidos nestes dados.
  A confirmação independente exige treinos novos (outro modelo ou outras sementes), fora deste adendo.
- **Uma semente por método** (herdado do A5). O ruído de semente é estimado no ERM e suposto igual nos
  métodos.
- **5 fontes, tratadas como fixas:** o IC não cobre a variação entre fontes possíveis. A S3 é a proteção
  disponível.
- **Amostra rotulada aleatória e com rótulos corretos:** na prática a rotulagem pode ter erro e viés de
  seleção.
- **O controle não é o melhor classificador possível com 50 rótulos.** Ajuste fino ou LLM com poucos
  exemplos exigiriam GPU ou API e ficam fora.

**Regras de parada:** nenhuma exclusão por desempenho, nenhum método, regra ou controle trocado depois
dos resultados.

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| — | — | — | — |

## 8. Congelamento

Congelado pelo assistente de pesquisa (Claude) por delegação do discente (Kauan Divino Pouso Mariano,
mensagem de 29/12/2026: "pode prosseguir para implementação do seguinte passo de maneira robusta e
metodologicamente científica", referindo-se à mitigação combinada com 50 rótulos). O congelamento usa
commits locais. A revisão formal da orientadora está pendente. O commit e os hashes ficam em
`preregistro_A6.yaml`.

## Referências

- Clark, C., Yatskar, M., & Zettlemoyer, L. (2019). Don't take the easy way out: ensemble based methods
  for avoiding known dataset biases. *EMNLP*.
- Kamiran, F., & Calders, T. (2012). Data preprocessing techniques for classification without
  discrimination. *Knowledge and Information Systems*, 33(1).
- Weston, S. J., Ritchie, S. J., Rohrer, J. M., & Przybylski, A. K. (2019). Recommendations for
  increasing the transparency of analysis of preexisting data sets. *Advances in Methods and Practices
  in Psychological Science*, 2(3).
