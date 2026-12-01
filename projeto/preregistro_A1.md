# Adendo A1 ao pré-registro — detector linear sobre representações pré-treinadas congeladas

> **Status:** ver [`preregistro_A1.yaml`](preregistro_A1.yaml) (`status`, data, commit e hashes do
> corpus, dos splits, dos pesos do modelo e dos embeddings). Enquanto `status: frozen`, este texto,
> `params.yaml` (seções `encoders.bertimbau_base`, `a1` e `hypotheses`) e os arquivos com os hashes
> registrados definem a análise confirmatória do adendo. Mudanças posteriores são **desvios** (§7).
> O portão `provbias.encoders.common.require_frozen_addendum` impede rodar `a1-e1`, `a1-e2` e
> `a1-compare` em modo confirmatório se o estado não estiver congelado, se os dados tiverem mudado
> ou se os embeddings não forem os congelados.

Base: [pré-registro original](preregistro.md) (congelado no commit `78794f1`) ·
[primeiros resultados de E1/E2](../achados/2026-11-30_E1_E2_primeiros_resultados.md) ·
[pré-projeto](pre-projeto.md) §3 (SP5) e §9.

## 0. Motivação, escopo e o que já se sabia

O E1/E2 confirmatório usou apenas representações TF-IDF. Este adendo pergunta se as conclusões
dependem dessa representação, ou seja, se um detector linear sobre a representação de um **modelo de
linguagem pré-treinado em português** também (i) identifica a fonte pelo texto e (ii) apoia ~metade
do seu desempenho na proveniência.

- **O que muda:** somente a representação de entrada. Os textos viram embeddings **congelados** do
  BERTimbau-base. O detector continua linear (família F1 do pré-projeto: "linear sobre uma
  representação"). O ajuste fino do encoder (família F2) exige GPU e fica para um adendo futuro.
- **O que não muda:** corpus, splits, protocolos, folds, sementes, reamostras de bootstrap,
  permutação do B4, métricas, critérios de decisão e o código que aplica as decisões
  (`provbias.experiments.hypotheses`, reutilizado **sem alteração**).
- **Transparência:** os resultados do TF-IDF já eram conhecidos quando este adendo foi escrito. Por
  isso, o adendo **não cria critérios novos** para as hipóteses: reaplica os mesmos critérios
  congelados (§3). A comparação entre representações (R1) é **descritiva** e tem regra de leitura
  fixada aqui.
- **Restrição computacional:** 4 CPUs (i5-3570, sem AVX2) e nenhuma GPU. A inferência roda a cerca de
  370 tokens/s (medido; §1).

## 1. Dados, modelo e representação congelados

| Artefato | Identificação |
|---|---|
| Corpus auditado, splits | mesmos hashes do pré-registro original (`preregistro_A1.yaml`) |
| Modelo | `neuralmind/bert-base-portuguese-cased`, revisão `94d69c95f98f7d5b2a8700c420230ae10def0baa`, arquivo `pytorch_model.bin` (SHA-256 em `preregistro_A1.yaml`) |
| Embeddings | `data/processed/embeddings/bertimbau_base/{L0,L4,L5,L6}.npy` + índices (SHA-256 de cada arquivo em `preregistro_A1.yaml`) |

**Representação.** Cada texto vira a média dos estados ocultos da **última camada** sobre as posições
não-pad, incluindo `[CLS]` e `[SEP]` (a média do sentence-transformers). Usa-se o tokenizador do
próprio modelo (sensível a maiúsculas) e truncamento em **512 tokens**, o contexto máximo do modelo,
mantendo o início do texto. Os textos de cada nível são **exatamente** os do E1: mesma função
`apply_level` e mesma semente por nível. Assim, a janela aleatória de L5/L6 é a mesma vista pelo
TF-IDF, e cada item é pareado entre as representações.

**Operações feitas antes do congelamento.** Nenhuma delas usa rótulos ou produz métrica de modelo:

1. medição de tempo de inferência (tokens/s) com entradas aleatórias;
2. distribuição do comprimento em tokens por fonte, que é uma propriedade dos dados: 96,4% dos textos
   L0 cabem inteiros em 512 tokens;
3. verificação de que os pesos de um ramo de conversão automática (`refs/pr/5`, safetensors) são
   idênticos aos da revisão fixada (diferença máxima de 0,0). Mesmo assim, o carregamento usa o
   arquivo da revisão fixada (`use_safetensors: false`);
4. extração dos embeddings (estágio DVC `embed_bertimbau`), que não lê rótulos;
5. testes do código só com dados sintéticos (`tests/test_encoders_*.py`);
6. verificação pós-extração (`provbias embed-verify`), também sem rótulos. Ela confere a
   integridade (rids, formas, valores finitos) e o alinhamento rid → linha. Para isso, recodifica
   sozinhos 30 itens por nível (25 sorteados e os 5 mais longos) e compara com a linha armazenada:
   a diferença relativa máxima foi de 5 × 10⁻⁷, contra cerca de 1 numa linha trocada. Resultado em
   `results/encoders/bertimbau_base/embed_verify/`.

Nenhum classificador foi treinado com rótulos reais sobre a nova representação antes do congelamento.

## 2. Decisões de desenho (fixadas antes de qualquer resultado da nova representação)

1. **Estimadores e grades.**
   - E1: LinearSVC (`class_weight=balanced`).
   - E2 (detector, B2 e B4): regressão logística (`class_weight=balanced`).
   - Ambos com `C ∈ {0,01; 0,1; 1}`, escolhido por macro-F1 na validação de cada fold.
   - A grade difere da do TF-IDF porque a escala das variáveis é outra (embeddings densos
     padronizados, contra TF-IDF esparso com norma L2). Ela foi fixada a priori, não ajustada.
   - A padronização (média 0, variância 1) é ajustada **só no treino** do fold. No E1, é ajustada uma
     vez por (nível, fold) e reutilizada por todas as tarefas, como o TF-IDF.
2. **Mesmo desenho do original.** Mesmos protocolos (R, RG, LODO, LOPO, WP, IF, T), folds,
   sementes derivadas por nome, reamostras de bootstrap e permutação intrafonte do B4. Isso permite
   comparações **pareadas** item a item. B0, B1 e B3 não dependem da representação e saem idênticos
   aos do E2 original, o que funciona como verificação de consistência.
3. **Níveis do E1:** L0, L4, L5 e L6. L1–L3 eram só descritivos no original e custariam ~3 h de CPU
   cada. As tarefas e variantes são as do E1, restritas a esses níveis.
4. **Truncamento em 512 tokens** afeta 3,6% dos textos L0, sobretudo posts longos de WhatsApp e do
   LLM4BR-300 e parte do Fake.br. Para esses textos, parte do sinal de comprimento fica fora da
   representação. Isso é uma nota de interpretação, não uma exclusão.
5. **L4 num modelo sensível a maiúsculas.** L4 tem minúsculas e não tem acentos, o que fica fora da
   distribuição de pré-treino do BERTimbau. Assim, a queda L0 → L4 nos embeddings mistura "remoção
   de marcas superficiais" com "mudança de domínio da entrada". As comparações dentro de um mesmo
   nível (TF-IDF × embeddings) não têm esse problema.
6. **Sensibilidade:** S1–S4 (B0, B1, B4 e F1; RG e LODO), como no original. **S5 fica excluído.**
   Os textos completos do Fake.br têm mediana de 499 tokens e 49,6% passam de 512. O truncamento
   desfaria parcialmente a manipulação do S5 (texto completo × normalizado), além de custar ~2 h de
   CPU.
7. **Nomes nas saídas.** Nas tabelas da família, `F1` designa o detector linear da família. É a
   convenção do avaliador congelado, reutilizado sem alteração. A representação vem identificada no
   diretório (`results/encoders/bertimbau_base/`) e nos manifestos.
8. **Subproduto.** As médias de todas as camadas (float16, `*_layers.npy`) são guardadas para o
   Estudo 4 (sondagem por camada) e **não** são usadas neste adendo.
9. **Convergência.** Os avisos de não convergência dos estimadores são contados e reportados por
   fold. Não são critério de exclusão.

## 3. Hipóteses e critérios de decisão

Os critérios são os **mesmos** do pré-registro original (§3), lidos de `params.yaml → hypotheses`
sem mudança e aplicados pelo **mesmo** código às saídas desta família. As hipóteses recebem o sufixo
**·B** (BERTimbau congelado):

| ID | Tarefa / estatística | Suportada se | Refutada se |
|---|---|---|---|
| H1a·B | prov5 / todos / L4 | macro-F1 ≥ 0,80 | < 0,50 |
| H1b·B | prov5 / só falsas e só verdadeiras / L4 | ambas ≥ 0,80 | alguma < 0,50 |
| H1c·B | par COVID19.BR × FakeWhatsApp.BR / L4 | ≥ 0,75 | < 0,60 |
| H1d·B | par MuMiN-PT × Selau / L4 | exploratória | — |
| H1e·B | prov5 / todos / L5 | ≥ 0,60 | < 0,40 |
| H2·B | PSR(B4, AUROC) nas predições agrupadas do RG | ≥ 0,50 **e** IC inferior ≥ 0,35 | < 0,20 |
| H3a·B | média sobre as fontes elegíveis de macro-F1(RG) − macro-F1(LODO), mesmos itens | ≥ 0,15 | < 0,05 |
| H3b·B | algum fold elegível de LODO/WP com AUROC < 0,5 (Holm, α = 0,05) | sim | "não suportada" |
| H3c·B | macro-F1(R) − macro-F1(RG), mesmos itens | descritiva | — |

**R1 — comparação pareada TF-IDF × embeddings (descritiva, sem decisão).**

- **Medidas** (`provbias.encoders.compare`), todas no formato embeddings − TF-IDF, com IC 95% por
  bootstrap pareado (mesmos itens e mesmas reamostras):
  - macro-F1 do E1 por tarefa, variante e nível, pareado por fold;
  - PSR(B1, B2, B4 × AUROC, macro-F1) no RG agrupado;
  - AUROC e macro-F1 do detector no RG e no LODO agrupados;
  - queda do H3a por fonte e em média.
- **Regra de leitura**, fixada aqui:
  1. "a dependência de proveniência **não é específica do TF-IDF**" só é afirmada se H2·B for
     suportada;
  2. "as representações **diferem**" numa medida só é afirmado se o IC 95% da diferença excluir 0, e
     a magnitude é sempre reportada;
  3. uma diferença sem IC excluindo 0 é descrita como "compatível com igualdade" e nunca como
     "iguais".

## 4. Plano de análise

Igual ao §4 do original: variabilidade por folds, uma semente por fold derivada por nome, IC 95%
percentil por bootstrap estratificado (fonte × rótulo, 1.000 reamostras) e seleção de modelo
exclusivamente na validação ID. Todos os folds e todas as métricas são reportados, inclusive os não
elegíveis.

## 5. Análises de sensibilidade pré-especificadas

S1 (sem pt-PT), S2 (sem LLM4BR-300), S3 (`label_alt`) e S4 (sem duplicatas entre fontes), com B0,
B1, B4 e F1 nos protocolos RG e LODO. Elas reportam as estatísticas de H2·B e H3a·B sem alterar as
decisões. S5 fica excluído (§2.6).

## 6. Exclusões e regras de parada

Iguais às do original. Nenhum fold é descartado por desempenho. Falhas técnicas são registradas e o
fold é reexecutado com a mesma semente.

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| 2026-12-01 | Adição, depois do congelamento, da verificação de consistência prevista em §2.2 como código versionado: comando `provbias a1-consistency`, pacote `provbias.checks` e estágio DVC `a1_consistency`. Ela confere chaves pareadas, B0/B1/B3 idênticos e os mesmos IC por fold em todos os cenários, e resume os avisos de convergência e o C escolhido. | Tornar a verificação rastreável (manifesto) em vez de feita à mão. O pacote fica fora de `provbias.encoders` para não alterar as dependências dos estágios congelados. | Nenhum sobre dados, modelos, métricas ou decisões: só lê as saídas já produzidas. |

## 8. Congelamento

O adendo é congelado pelo assistente de pesquisa (Claude) por delegação explícita do discente (Kauan
Divino Pouso Mariano, mensagem de 01/12/2026: "pode fazer a rodada local, mantenha o padrão e rigor
metodológico e científico"). A **revisão da orientação está pendente**, e alterações decorrentes dela
serão registradas na §7 como desvios. O commit e os hashes ficam em `preregistro_A1.yaml`.
