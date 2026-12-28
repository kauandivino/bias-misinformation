# Adendo A5 ao pré-registro — mitigação do atalho de proveniência durante o treino

> **Status:** ver [`preregistro_A5.yaml`](preregistro_A5.yaml). Enquanto `status: frozen`, este texto,
> `params.yaml` (seções `a5`, `a3.finetune`, `a4`, `a2.probe`, `encoders.bertimbau_base` e `seed`), o
> código em `src/provbias/a5` e os arquivos com os hashes registrados definem a análise confirmatória do
> adendo. Mudanças posteriores são **desvios** (§7). O portão `provbias.a5.common.require_frozen_a5`
> impede rodar `a5-finetune` e `a5-analysis` em modo confirmatório se o estado não estiver congelado ou
> se o corpus, os splits ou as saídas do A3 usadas como referência tiverem mudado.

Base: [pré-registro original](preregistro.md) (`78794f1`) · [A1](preregistro_A1.md) (`a244d98`) ·
[A2](preregistro_A2.md) (`87b74ac`) · [A3](preregistro_A3.md) (`2040def`) · [A4](preregistro_A4.md)
(`3ee66a6`) · achados do [A3](../achados/2026-12-26_A3_ajuste_fino.md) e do
[A4](../achados/2026-12-27_A4_calibracao_limiar.md).

## 0. Motivação, escopo e o que já se sabia

Do E2 ao A3, o projeto **mediu** o atalho de proveniência. O BERTimbau ajustado (A3) aprende a fonte
(H2·F suportada, PSR(B4, AUROC) = 0,553) e perde desempenho fora da fonte (H3a·F suportada, queda de
macro-F1 de 0,240). O A4 decompôs essa queda: ~44% vem do limiar e ~56% do ranqueamento (AUROC dentro
da fonte nova). A pergunta seguinte é: **dá para treinar de modo a depender menos da fonte e
generalizar melhor para uma fonte nunca vista?** E, se der, a que custo no desempenho dentro da fonte?

**Perguntas.**
1. Algum de quatro métodos de mitigação conhecidos melhora o **ranqueamento fora da fonte** (AUROC no
   LODO) em relação ao ajuste comum (ERM, o A3)?
2. Esse ganho, se houver, preserva a discriminação **dentro da fonte** (AUROC intrafonte no RG)?
3. O ganho chega à **decisão** com o limiar fixo de 0,5 (macro-F1 no LODO)?
4. Mecanismo: a mitigação reduz a fonte na representação e no escore?

**Métodos** (§2.2), um de cada família:
- **reponderação** (`rw`): reamostragem por importância (Kamiran & Calders, 2012), aplicada aos grupos
  fonte × rótulo;
- **produto de especialistas** (`poe`): o modelo de viés é o prior P(y | fonte) do treino (Clark et al.,
  2019; He et al., 2019);
- **adversário de fonte** (`adv`): inversão de gradiente (Ganin & Lempitsky, 2015);
- **Group DRO** (`dro`): Sagawa et al. (2020), com grupos fonte × rótulo.

**O que já se conhecia ao escrever este texto.**
- Todos os resultados do E1/E2 e dos adendos A1–A4. Em particular, para o ERM (A3, semente r0):
  - AUROC médio no LODO das 5 fontes elegíveis = 0,756; macro-F1 = 0,576;
  - AUROC intrafonte no RG agrupado = 0,858;
  - DP entre sementes no RG fold 0: 0,002 (AUROC) e 0,0036 (macro-F1).
- **Nenhum** modelo do A5 foi treinado em dados reais antes do congelamento. As réplicas r1 e r2 do
  ERM no LODO também não existiam. O código foi exercitado só com um BERT minúsculo aleatório em dados
  sintéticos (`tests/test_a5.py`).
  - Esse teste confirma que o ERM do A5 reproduz o do A3 bit a bit em CPU, com a mesma semente.

**Escopo.** Só o detector (sem B4 por método, por custo), só RG e LODO, só o BERTimbau. Nenhum
hiperparâmetro dos métodos é ajustado (§2.2): é uma comparação de métodos **com valores padrão da
literatura**, não uma busca do melhor método possível.

## 1. Dados e artefatos congelados

| Artefato | Uso |
|---|---|
| corpus e splits | mesmos hashes do pré-registro original; conferidos no Kaggle depois da reconstrução (hash do arquivo ou do conteúdo, como no A3) |
| pesos `pytorch_model.bin` da revisão `94d69c95…` | modelo de partida (mesmo SHA-256 do A1/A3) |
| `data/external/a3_kaggle/jobs/<id>/job.json` dos 12 ajustes do A3 usados (§2.4) | ERM de referência. Cada `job.json` registra o SHA-256 dos seus arquivos (predições, última camada); congelá-lo congela os arquivos |
| `data/processed/a4/replicates.parquet` | só a verificação V5 (o motor do A4 reproduz o A4 no ERM); não decide nada |

As saídas da GPU (`jobs/<id>/`) têm o SHA-256 de cada arquivo registrado no `job.json`, gravado na
própria GPU. A análise confere esses hashes (V3).

## 2. Desenho (fixado antes de qualquer treino em dados reais)

### 2.1 Receita de treino

**Idêntica à do A3** (`params.yaml → a3.finetune`, sem nenhuma mudança):
- encoder → média da última camada → dropout 0,1 → linear;
- textos L0 truncados em 512 tokens;
- AdamW a 2 × 10⁻⁵ com decaimento de pesos 0,01; 10% de aquecimento e decaimento linear;
- 3 épocas, lotes de 16 ordenados por comprimento dentro de megalotes, recorte de gradiente em 1,0;
- fp16;
- regra de instabilidade (até 2 reinícios);
- seleção da **época** pelo macro-F1 na validação ID do fold.

Só o objetivo de treino muda (§2.2).

**Seleção de modelo.** É a mesma para todos os métodos: validação ID, nunca a fonte retida. Num cenário
real a fonte nova não está disponível para validação. Selecionar com dados dela seria vazamento
(Gulrajani & Lopez-Paz, 2021). O pior grupo na validação é registrado a cada época, e a seleção por ele
é uma análise **exploratória** (R7).

**Números aleatórios comuns.** Todos os métodos usam, em cada fold, a **semente do ajuste do A3** no
mesmo fold: `derive_seed(seed, "a3", protocolo, fold, "F1", réplica, tentativa)`. Assim, a inicialização
da cabeça e a ordem dos lotes são as mesmas, e a diferença entre método e ERM não inclui a sorte de uma
semente diferente nesses dois pontos. O adversário é criado **depois** do detector, para não alterar a
inicialização da cabeça.

### 2.2 Métodos (`params.yaml → a5.methods`)

Notação: s = fonte, y = rótulo; n_s e n_{s,y} são contagens no **treino** do fold. Validação e teste
nunca entram nos pesos nem no prior.

| Método | Objetivo de treino | Valores (fixados a priori) |
|---|---|---|
| `erm` | entropia cruzada com pesos de classe balanceados (= A3) | — |
| `rw` | entropia cruzada ponderada por item, w = n_s / (2 n_{s,y}): em cada fonte, as duas classes pesam igual e a massa da fonte fica igual; perda do lote Σ wℓ / Σ w; sem pesos de classe | sem hiperparâmetro |
| `poe` | entropia cruzada de log_softmax(principal) + log P(y \| s), com P(y \| s) = (n_{s,y} + 1) / (n_s + 2); prior fixo; sem pesos de classe; **no teste, só o principal** | Laplace a = 1 |
| `adv` | objetivo do ERM + entropia cruzada de um adversário de fonte (MLP 768→256→K, ReLU, dropout 0,1; pesos de fonte balanceados) que lê a representação do detector (média da última camada, antes do dropout da cabeça) através de uma inversão de gradiente com coeficiente λ_p = λ_max (2 / (1 + e^{−γp}) − 1), p = passo / total; o adversário usa taxa de aprendizado 10× a base, com o mesmo cronograma | λ_max = 1, γ = 10 (Ganin & Lempitsky, 2015); lr do adversário = 2 × 10⁻⁴ |
| `dro` | Group DRO online com grupos (fonte, rótulo) do treino: perda média por grupo no lote (0 se ausente), q_g ← q_g e^{η ℓ_g} normalizado, perda = Σ q_g ℓ_g (código de referência de Sagawa et al., 2020); sem pesos de classe e sem ajuste de grupo | η = 0,01 |

**Justificativas dos valores.**
- `adv`: a taxa 10× compensa um adversário que parte do zero contra um encoder pré-treinado.
- `dro`: η é o valor padrão do artigo.
- Não há busca de hiperparâmetros: ela multiplicaria o custo de GPU e reintroduziria a escolha pelo
  resultado.
- **Limitação declarada:** valores padrão podem ser subótimos para este corpus. Um resultado nulo diz
  "este método, com valores padrão, não mitigou", não "o método não funciona".

**Fontes com uma só classe no treino:** o `rw` dá peso 1 aos itens dela (não há o que balancear), e o
caso é registrado no `job.json`. Pelas contagens do corpus, isso não deve ocorrer.

### 2.3 Saídas gravadas por tarefa

- `preds.parquet`: P(falsa) no teste, na época escolhida.
- `preds_epochs.parquet`: P(falsa) no teste em **todas** as épocas. Usado só na R7 (exploratória).
- Nos folds do RG: `last.npy` (média da última camada, float32, todos os itens) e `rids.parquet`, para a
  sonda de fonte (R1).
- `job.json`, por último: curva de validação por época, com macro-F1, AUROC e pior grupo. No `adv`,
  também a acurácia balanceada do adversário na validação e λ; no `dro`, também os pesos q dos grupos.
  Registra ainda pesos/prior do método, sementes, tempos, ambiente e os hashes dos arquivos.

### 2.4 Matriz e referência (ERM)

| Prioridade | Tarefas | Para quê |
|---|---|---|
| 1 | `erm` no RG fold 0 e no LODO covid19br, com a semente do A3 | V4: o ambiente do Kaggle reproduz o A3 |
| 2 | `rw`, `poe`, `adv`, `dro` × (RG, 5 folds, com última camada + LODO, 5 fontes elegíveis) | H7a–H7c, R1–R5 |
| 3 | `erm` no LODO, réplicas de semente r1 e r2, 5 fontes | variabilidade entre sementes fora da fonte (IC das decisões, R6) |

- São 52 ajustes, ~15 min cada numa T4: ≈ 13 GPU-h, **~7 h com duas T4 em paralelo** (um processo por
  GPU, com reserva atômica de tarefas).
- O fold LODO `mumin_pt` fica de fora: a fonte é inelegível pela regra do H3a (49 verdadeiras < 50),
  fato conhecido do E2.
- **ERM de referência** (do A3, já congelado): `RG_<k>_F1_r0` (5 folds), `LODO_<s>_F1_r0` (5 fontes) e
  `RG_0_F1_r1`, `RG_0_F1_r2` (sementes do RG fold 0, para a variância de semente do H7b). No LODO, a
  referência é a **média das 3 sementes** (r0 do A3 + r1, r2 do A5).

**Fora da matriz,** por custo e declarado:
- B4 por método (PSR por método);
- WP, R, LOPO;
- mais de uma semente por método;
- busca de hiperparâmetros;
- outros encoders.

### 2.5 Unidade e pareamento

- **LODO:** cada fonte elegível retida é uma unidade. Todos os modelos são avaliados nos **mesmos
  itens** da fonte retida.
- **RG:** cada item de teste tem escore de todos os modelos, cada um do modelo do seu fold.
- As reamostras de bootstrap são **compartilhadas** entre modelos (pares exatos).

### 2.6 Estatísticas

- **LODO** (H7a, H7c): média, sobre as 5 fontes elegíveis, do AUROC (H7a) e do macro-F1 com limiar
  0,5 (H7c) do modelo na fonte retida.
- **RG** (H7b): média, sobre os 5 folds, do AUROC intrafonte do fold. É o AUROC só dos pares (falsa,
  verdadeira) da **mesma fonte**, com pesos n₁n₀ por fonte (`provbias.e4.boot.AucDecomposition`).
  - **Por que intrafonte, e não o AUROC agrupado:** o agrupado premia ordenar fontes inteiras, ou seja,
    o próprio atalho. Uma mitigação bem-sucedida pode reduzi-lo legitimamente.
- **Δ = método − ERM.** No LODO, o ERM é a média das 3 sementes; no RG, a semente r0 (A3).
- **Bootstrap:** 2.000 reamostras estratificadas, com sementes por nome:
  - LODO: estratos por rótulo, semente `("a5", "boot", "LODO", fonte)`;
  - RG: estratos fold × fonte × rótulo, semente `("a5", "boot", "RG")`.
- **Variabilidade entre sementes nos IC.** O bootstrap só mede a amostragem dos itens. Ajuste fino tem
  variância de semente relevante, sobretudo fora da distribuição (McCoy et al., 2020; Bouthillier et
  al., 2021). Por isso o IC de cada decisão soma, por convolução, um ruído gaussiano de semente
  (sementes `("a5", "seed_noise", hipótese, método)`) às réplicas do bootstrap:
  - **LODO:** Var = (1/S²) Σ_s σ̂²_s (1 + 1/3). σ̂²_s é a variância (ddof 1) entre as 3 sementes do ERM
    na fonte s, com S = 5. Os folds são treinos independentes. O fator 1 é a semente única do método;
    o fator 1/3, a média de 3 sementes do ERM.
  - **RG:** Var = 2 σ̂²₀ / 5. σ̂²₀ é a variância do AUROC intrafonte entre as 3 sementes do A3 no fold 0,
    suposta igual nos 5 folds; o fator 2 vem de método e ERM com uma semente cada.
  - Com números aleatórios comuns, a covariância positiva entre método e ERM torna essas variâncias
    **conservadoras**.
- **Multiplicidade:** IC de Bonferroni nos 4 métodos, de nível 1 − 0,05/4 = 98,75% (percentil), em
  cada família de hipóteses.

## 3. Hipóteses, critérios e regras de leitura

### 3.1 Com decisão (para cada método m ∈ {rw, poe, adv, dro}; sufixo ·m)

| ID | Estatística | Suportada se | Refutada se |
|---|---|---|---|
| **H7a·m** (principal) | Δ AUROC fora da fonte (média de 5 fontes) | Δ ≥ 0,02 **e** IC inf > 0 | IC sup < 0,02 |
| H7b·m | Δ AUROC intrafonte no RG (média de 5 folds): não inferioridade | IC inf ≥ −0,02 | IC sup < −0,02 |
| H7c·m | Δ macro-F1 fora da fonte, limiar 0,5 (média de 5 fontes) | Δ ≥ 0,03 **e** IC inf > 0 | IC sup < 0,03 |
| **Mitigação efetiva·m** | conjunção | H7a·m **e** H7b·m suportadas | H7a·m ou H7b·m refutada |

Nos demais casos, a decisão é **inconclusiva**.

**Menores efeitos de interesse:**
- AUROC, 0,02: cerca de 1/3 do ganho do ajuste fino sobre o congelado no LODO (0,067) e 10× o DP de
  semente no RG;
- macro-F1, 0,03: mais ruidoso, por depender do limiar.

"Refutada" quer dizer que o IC exclui um efeito do tamanho de interesse. Isso inclui um efeito
pequeno, mas estatisticamente diferente de zero. A magnitude é sempre reportada.

### 3.2 Expectativas (registradas para transparência; não decidem nada)

- **E1.** `rw` e `poe` agem sobretudo sobre o **intercepto por fonte**. Espera-se:
  - efeito maior no macro-F1 com limiar 0,5 (H7c) que no AUROC (H7a);
  - queda do AUROC **entre** fontes no RG (R2).
- **E2.** `adv` reduz a decodificação da fonte na última camada (R1), mas **não até o acaso**. A
  remoção adversarial costuma ser incompleta (Elazar & Goldberg, 2018).
- **E3.** `dro` melhora o pior grupo (R4), possivelmente com custo no desempenho médio dentro da fonte.
- **E4.** A variabilidade entre sementes do ERM fora da fonte (R6) é maior que no RG.

### 3.3 Leituras pré-registradas (descritivas; regra do A1)

**Regra geral:** "difere", "melhora" ou "piora" só quando o IC 95% (não ajustado) exclui 0; caso
contrário, "compatível com igualdade". A magnitude é sempre reportada.

- **R1 — fonte na representação.** Sonda ridge de fonte (src6) e de controle na última camada, nos 5
  folds do RG, com o mesmo procedimento do A2/A3 (`a3.analysis.probe_fold`). Reporta macro-F1 e
  seletividade (src6 − controle), método − ERM. O ERM usa a última camada do A3.
- **R2 — fonte no escore** (RG agrupado):
  - AUROC total, dentro e entre fontes, e peso dos pares intrafonte;
  - η² da fonte no logito do escore **dentro de cada rótulo** (fração da variância explicada pela
    fonte);
  - macro-F1 (0,5).
- **R3 — decomposição do A4,** com o mesmo motor, parâmetros e sementes do A4: queda RG → LODO,
  componentes de ranqueamento e de limiar, OOD com limiar ótimo (O2) e com 50 rótulos (K2@50).
  Método − ERM.
- **R4 — pior grupo:** menor acurácia (0,5) entre os grupos (fonte, rótulo) com ≥ 50 itens, no RG
  agrupado e no LODO (fontes retidas).
- **R5 — heterogeneidade por fonte:** Δ AUROC e Δ macro-F1 por fonte retida. O IC inclui o ruído de
  semente da fonte.
- **R6 — variabilidade entre sementes:** AUROC e macro-F1 das 3 sementes do ERM em cada fonte retida e
  o DP, comparados ao DP do RG fold 0.
- **R7 — regra de seleção (exploratória):** a mesma comparação, escolhendo a época pelo pior grupo na
  validação (as predições de todas as épocas estão gravadas).
- **S1 — sensibilidade da referência:** H7a e H7c com o ERM formado **só** pelas réplicas rodadas no
  ambiente do A5 (r1, r2). Protege contra diferenças de ambiente entre as sessões do Kaggle (ver V4).

## 4. Plano de análise

- Comando `a5-analysis --src data/external/a5_kaggle`, com manifesto e estágio `a5_analysis` no DVC.
- Fontes elegíveis no LODO pela regra do H3a (≥ 50 por classe), recalculada na análise.
- **Relato completo:** todas as tarefas, métodos, folds, épocas, reinícios e as quatro decisões por
  hipótese, sem selecionar o "melhor" método a posteriori.

## 5. Verificações

- **V1.** O corpus e os splits reconstruídos no Kaggle têm os hashes congelados (arquivo ou conteúdo
  canônico, como no A3). Os pesos de partida têm o SHA-256 congelado. O commit do pacote (`bundle.json`)
  não difere do congelado em `src`, `params.yaml`, neste texto e no notebook (`a5.common.check_bundle`).
- **V2.** Na análise:
  - cada item de teste do RG e de cada fonte retida aparece uma vez por modelo;
  - as probabilidades são finitas e estão em [0, 1];
  - a última camada segue a ordem do corpus e é finita.
- **V3.** O SHA-256 de cada arquivo confere com o `job.json`, tanto no A5 quanto nos 12 ajustes do A3.
- **V4 (sanidade do ambiente).** O ERM refeito no Kaggle com a semente do A3 reproduz o A3 no mesmo
  teste: |Δ AUROC| ≤ 0,01 e |Δ macro-F1| ≤ 0,02, em RG fold 0 e em LODO covid19br.
  - O A3 já registrou que a atenção do PyTorch não é determinística no backward (§7 do A3). Por isso a
    tolerância não é zero.
  - **Se falhar:** registra-se o desvio, as decisões são reportadas com a sensibilidade S1 lado a lado,
    e a leitura passa a ser condicional à diferença de ambiente.
- **V5.** O motor do A4 aplicado ao ERM reproduz as réplicas do modelo ajustado do A4 (|Δ| ≤ 10⁻⁹).
- **V6.** Treino: reinícios, tarefas degeneradas, macro-F1 de validação e acurácia balanceada do
  adversário (comparada ao acaso 1/K) são reportados.

## 6. Exclusões, execução e regras de parada

- **Nenhuma exclusão por desempenho.** Uma tarefa que falha por motivo técnico (queda da sessão, falta
  de memória) é refeita com a mesma semente. A retomada é automática, e as reservas de tarefas
  interrompidas são liberadas.
- **Ordem:**
  1. no Kaggle: reconstrução do corpus, depois `a5-finetune` em dois processos;
  2. download do dataset privado do Hugging Face para `data/external/a5_kaggle`;
  3. nesta máquina: `a5-analysis`, com manifesto e DVC.
- **Matriz incompleta:** a análise confirmatória só roda com as 52 tarefas. O que faltar fica
  pendente, nunca analisado parcialmente como confirmatório.

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| 2026-12-28 | Execução numa única sessão do Google Colab (1 GPU T4), não nas 2 T4 do Kaggle; o código é o congelado (bundle `22296757`, V1 aprovado). | Indisponibilidade do Kaggle; a sessão de 2 GPUs foi perdida. | Nenhum no código ou na receita; V4 (ERM do A5 reproduz o A3) aprovado nas 2 tarefas. |
| 2026-12-28 | 8 das 52 tarefas não rodaram (orçamento de 11 h esgotado): `erm_LODO_{fakewhatsapp_br,llm4br300,selau_pfn}_r1` e `erm_LODO_*_r2`. Não há como repetir (≈15 h). | Tempo de GPU. | Decidido ANTES de ver qualquer métrica de teste: (i) referência do ERM no LODO = só o ERM do A3 (r0), igual em todas as fontes; (ii) variância entre sementes do LODO = média das variâncias amostrais das 2 fontes com 2 sementes (covid19br, fakebr; 2 g.l.), aplicada às 5 fontes, com var. da diferença = 2σ²/S (método e referência com 1 semente cada); (iii) S1 indisponível. Implementado em `a5.deviations.missing_jobs` (params) e `seed_variance_pooled` (análise). A variância de semente fica mal estimada (2 g.l.): decisões perto do limite são frágeis (ver achado A5). |

## 8. Congelamento

Congelado pelo assistente de pesquisa (Claude) por delegação do discente (Kauan Divino Pouso Mariano,
mensagem de 26/12/2026: "já vamos para a implementação da Frente 2 (mitigação durante o treino, no
Kaggle)", em seguida ao plano que descrevia esta frente). O congelamento usa commits locais, sem
envio ao GitHub, como o discente pediu. A revisão formal do texto pela orientadora está pendente. O
commit e os hashes ficam em `preregistro_A5.yaml`.

## Referências

- Bouthillier, X. et al. (2021). Accounting for variance in machine learning benchmarks. *MLSys*.
- Clark, C., Yatskar, M., & Zettlemoyer, L. (2019). Don't take the easy way out: ensemble based methods
  for avoiding known dataset biases. *EMNLP*.
- Elazar, Y., & Goldberg, Y. (2018). Adversarial removal of demographic attributes from text data.
  *EMNLP*.
- Ganin, Y., & Lempitsky, V. (2015). Unsupervised domain adaptation by backpropagation. *ICML*.
- Gulrajani, I., & Lopez-Paz, D. (2021). In search of lost domain generalization. *ICLR*.
- He, H., Zha, S., & Wang, H. (2019). Unlearn dataset bias in natural language inference by fitting the
  residual. *DeepLo workshop, EMNLP*.
- Kamiran, F., & Calders, T. (2012). Data preprocessing techniques for classification without
  discrimination. *Knowledge and Information Systems*, 33(1).
- McCoy, R. T., Min, J., & Linzen, T. (2020). BERTs of a feather do not generalize together: large
  variability in generalization across models with similar test set performance. *BlackboxNLP*.
- Mosbach, M., Andriushchenko, M., & Klakow, D. (2021). On the stability of fine-tuning BERT. *ICLR*.
- Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). Distributionally robust neural networks
  for group shifts. *ICLR*.
