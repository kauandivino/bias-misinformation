# Adendo A3 ao pré-registro — ajuste fino do BERTimbau-base (família F2)

> **Status:** ver [`preregistro_A3.yaml`](preregistro_A3.yaml). Enquanto `status: frozen`, este texto,
> `params.yaml` (seções `a3`, `a2`, `encoders.bertimbau_base` e `hypotheses`) e os arquivos com os
> hashes registrados definem a análise confirmatória do adendo. Mudanças posteriores são **desvios**
> (§7). O portão `provbias.a3.common.require_frozen_a3` impede rodar `a3-finetune`, `a3-integrate` e
> `a3-analysis` em modo confirmatório se o estado não estiver congelado ou se o corpus, os splits ou
> os artefatos locais tiverem mudado.

Base: [pré-registro original](preregistro.md) (`78794f1`) · [A1](preregistro_A1.md) (`a244d98`) ·
[A2](preregistro_A2.md) (`87b74ac`) · [pré-projeto](pre-projeto.md) §3.3 (H2, H5), §9.7 e §9.8 ·
[ADR 0009](decisoes/0009-representacoes-congeladas.md).

## 0. Motivação, escopo e o que já se sabia

O pré-projeto formula o H2 para **encoders ajustados**: "PSR ≥ 0,5 para encoders ajustados no split
aleatório". O H5 também fala das representações de encoders ajustados. Até aqui, o projeto testou
apenas modelos lineares, sobre TF-IDF (E1/E2) e sobre o BERTimbau **congelado** (A1, A2). A objeção
óbvia a todos os resultados é: "e com o modelo ajustado?". Este adendo responde a ela.

- **O que muda:** o encoder é ajustado (todas as camadas) junto com uma cabeça linear sobre a média da
  última camada, a mesma representação que o detector do A1 lia.
- **O que não muda:**
  - corpus, splits, folds e sementes do B4;
  - métricas, critérios de H2 e H3a, e o avaliador congelado (`provbias.experiments.hypotheses`);
  - as funções congeladas do A2 (`provbias.e4`), reaplicadas à representação ajustada;
  - o modelo de partida: BERTimbau-base, mesma revisão e mesmos pesos do A1.
- **Restrição computacional:** sem GPU local nem institucional. O ajuste roda na GPU gratuita do
  Kaggle (ou do Colab), numa **matriz reduzida** (§2.4). O corpus é **reconstruído** no Kaggle a
  partir das fontes originais pelo próprio pipeline e conferido pelos hashes congelados. Nenhum texto
  sai desta máquina (ADR 0007).
- **O que já se sabia:** todos os resultados do E1/E2, do A1 e do A2, por exemplo:
  - PSR(B4, AUROC) de 0,521 (TF-IDF) e 0,583 (congelado);
  - H5·C suportada;
  - no LODO, o congelado ordena pior por fold que o TF-IDF.

  Nenhum modelo foi ajustado em dados reais antes do congelamento. As operações prévias foram:
  - testes com um BERT minúsculo aleatório em dados sintéticos (`tests/test_a3.py`);
  - uma fumaça de uma época em 96 itens de treino com o modelo real em CPU, só para conferir o
    caminho do código. Nenhuma métrica desses itens foi analisada.

## 1. Dados e artefatos congelados

| Artefato | Uso |
|---|---|
| corpus e splits | mesmos hashes do pré-registro original; conferidos no Kaggle depois da reconstrução |
| pesos `pytorch_model.bin` da revisão `94d69c95…` | modelo de partida (mesmo SHA-256 do A1) |
| `predictions/e2.parquet` (TF-IDF) e `encoders/bertimbau_base/predictions/e2.parquet` (A1) | B0 e B1, que não dependem da representação, e as comparações pareadas |
| `encoders/bertimbau_base/a2/probe/probe_predictions.parquet` e `…/a2/erasure/erasure_predictions.parquet` | comparação ajustado × congelado nas análises do A2 |

As saídas da GPU (`jobs/<id>/`) têm o SHA-256 de cada arquivo registrado no `job.json` gravado na
própria GPU. A importação confere esses hashes (V4).

## 2. Desenho (fixado antes de qualquer ajuste em dados reais)

### 2.1 Modelo e treino (`params.yaml → a3.finetune`)

- **Arquitetura:** encoder → média da última camada nas posições não-pad → dropout 0,1 → linear
  (2 classes). É a mesma representação do A1, agora ajustada.
- **Entrada:** textos L0 idênticos aos do A1 (`level_texts`), truncados em 512 tokens.
- **Otimização:**
  - AdamW, taxa de aprendizado 2 × 10⁻⁵, decaimento de pesos 0,01 (sem decaimento em viés e
    LayerNorm);
  - 10% de aquecimento linear, depois decaimento linear até 0;
  - 3 épocas, lotes de 16, recorte de gradiente em 1,0;
  - precisão mista (fp16) em GPU.
- **Perda:** entropia cruzada com pesos de classe balanceados, como o `class_weight=balanced` dos
  modelos lineares.
- **Ordem dos lotes:** aleatória por época, com ordenação por comprimento dentro de megalotes de 50
  lotes. Isso reduz o padding e não muda a distribuição dos lotes.
- **Seleção de modelo:** a **época** com maior macro-F1 (limiar 0,5) na validação ID do fold (§9.8 do
  pré-projeto). Teste e OOD nunca são usados. Não há outros hiperparâmetros escolhidos: são valores
  usuais para BERT-base, fixados a priori.
- **Por que não há busca de hiperparâmetros:** ela multiplicaria o custo em GPU. A seleção da época na
  validação é a única adaptação, e o risco de subajuste é avaliado pelo macro-F1 de validação
  (reportado).
- **Regra de instabilidade** (ajuste fino de BERT pode divergir; Mosbach et al., 2021): se o modelo
  prevê uma só classe na validação em **todas** as épocas, a tarefa é refeita com a semente de
  reinício seguinte, até 2 vezes. Os reinícios são reportados. Persistindo, a tarefa fica registrada
  como degenerada e entra na análise como está.
- **Sementes:** `derive_seed(seed, "a3", protocolo, fold, modelo, réplica, tentativa)`. Os algoritmos
  determinísticos do PyTorch ficam ativados quando disponíveis. Em GPU, a reprodução bit a bit **não é
  garantida**; GPU, versões e CUDA vão para o registro de cada tarefa.

### 2.2 Modelos

- **F1 (detector):** rótulo verdadeiro.
- **B4 (proveniência por permutação):** o mesmo procedimento, com rótulos de treino e validação
  permutados dentro da fonte pela **mesma** sequência do B4 do A1 (semente do fold do E2 principal).
  A seleção da época usa a validação permutada, como no A1.
- **B0, B1, B3:** não dependem da representação. B0 e B1 vêm do A1 (idênticos ao E2); o B3 não é
  usado nas hipóteses.
- **B2 (fonte inferida):** **fora**, por custo (exigiria um ajuste multiclasse por fold). As medidas
  de PSR do A3 usam B1 e B4.

### 2.3 Representações gravadas

- **Modelos F1 do RG:** médias das 13 camadas (float16) e média da última camada (float32) para
  **todos** os itens. Servem para as sondas e o apagamento.
- **Modelos F1 do LODO:** média da última camada (float32) para todos os itens. Serve para o
  apagamento.

### 2.4 Matriz reduzida e ordem de execução

| Prioridade | Tarefas | Para quê |
|---|---|---|
| 1 | F1 no RG, 5 folds (com camadas) | H2·F, H3a·F, E4·F |
| 2 | B4 no RG, 5 folds | H2·F |
| 3 | F1 no LODO, 6 folds (última camada) | H3a·F, H5b·F, LODO por fold |
| 4 | F1 no RG fold 0, sementes de réplica 1 e 2 | variabilidade entre sementes |

São 18 ajustes. A estimativa é de 6–9 h de GPU T4/P100, cabendo na cota semanal gratuita do Kaggle
em uma ou duas sessões. A execução é retomável: tarefa com `job.json` é pulada.

**Fora da matriz,** por custo e declarado: protocolos R, LOPO, WP, IF e T; cenários de sensibilidade
S1–S5; B2; mais de uma semente por fold, exceto as réplicas do RG fold 0. Por isso:
- **H3b·F não é avaliada:** exige LODO e WP;
- **H3c·F não é avaliada:** exige R.

### 2.5 Análises de CPU (depois da importação)

1. **Avaliador congelado** (`evaluate_e2`) sobre as predições do ajuste fino, com B0 e B1 do A1:
   H2·F e H3a·F.
2. **Sondas por camada (E4.1·F).** Para cada fold k do RG, as médias por camada do modelo ajustado no
   fold k passam pelo **mesmo** procedimento do A2:
   - sonda ridge, grade de α, tarefas de L0, tarefa de controle, B4r com a mesma permutação;
   - métricas, IC e contrastes pela função congelada `probe_metrics`.

   O modelo do fold k foi ajustado nos itens de treino do fold k; a sonda é treinada nesses itens e
   avaliada nos de teste, que nem o modelo nem a sonda viram.
3. **Apagamento (E4.3·F, H5b·F).** Para cada fold do RG e do LODO:
   - última camada do modelo ajustado no fold, padronizada no treino;
   - LEACE condicional, marginal e controle aleatório (5 sorteios, semente
     `("a3", "erasure", "random", protocolo, fold, r)`), pelas funções congeladas do A2;
   - detector **linear** reajustado como no A2;
   - estatística D pela função congelada `erasure_metrics`.

   Note que é o leitor linear da representação ajustada, não a cabeça original do modelo.
4. **Comparação pareada TF-IDF × congelado × ajustado** (descritiva). Mesmos itens e mesmas
   reamostras (semente `("a3", "compare", "RG")`):
   - PSR(B1, B4 × AUROC, macro-F1);
   - AUROC total, dentro e entre fontes, do F1 e do B4;
   - macro-F1 do F1;
   - LODO por fold (AUROC intrafonte e macro-F1, média dos folds elegíveis);
   - quedas do H3a por fonte;
   - perfil das sondas por camada, ajustado − congelado, com as mesmas reamostras do A2.

## 3. Hipóteses, critérios e regras de leitura

### 3.1 Com decisão (critérios iguais aos congelados; sufixo ·F)

| ID | Estatística | Suportada se | Refutada se | Aplicação |
|---|---|---|---|---|
| **H2·F** (o H2 do pré-projeto) | PSR(B4, AUROC), RG agrupado | ≥ 0,50 **e** IC inf ≥ 0,35 | < 0,20 | `evaluate_e2` congelado |
| H3a·F | média por fonte de macro-F1(RG) − macro-F1(LODO), mesmos itens | ≥ 0,15 | < 0,05 | `evaluate_e2` congelado |
| H5a·F | seletividade máxima (src6 − controle) entre as 13 camadas | ≥ 0,30 | < 0,05 | `provbias.e4.report.h5a`, validade do controle ≤ 0,25 |
| H5b·F | D do LEACE condicional (queda ID − queda OOD) | ≥ 0,02 **e** IC inf > 0 | IC sup < 0,02 | `provbias.e4.report.h5b`, validade do controle aleatório |
| H5·F | conjunção | H5a·F e H5b·F | alguma refutada | — |

### 3.2 Leituras pré-registradas (descritivas; regra do A1)

- **Regra geral:** "difere" só se o IC 95% da diferença excluir 0; caso contrário, "compatível com
  igualdade". A magnitude é sempre reportada.
- **R1 — o ajuste para veracidade aumenta a codificação da fonte?** É a pergunta do pré-projeto, §9.7.
  - Principal: Δ macro-F1(src6) ajustado − congelado na **última camada**;
  - secundário: o mesmo para prov5.
- **R2 — PSR(B4, AUROC):** ajustado − congelado e ajustado − TF-IDF.
- **R3 — LODO, AUROC por fold:** média dos folds elegíveis, ajustado − congelado e ajustado − TF-IDF.
- **R4 — variabilidade entre sementes** (RG fold 0, 3 sementes; DP do AUROC e do macro-F1 do
  detector). Uma diferença ajustado − congelado no **nível do fold** menor que 2 DP de semente é
  descrita como "dentro da variabilidade de semente". As diferenças agrupadas com IC por bootstrap não
  capturam a variabilidade de semente, e o texto deve dizer isso.

## 4. Plano de análise

- **Bootstrap:** 1.000 reamostras, estratificado (fonte × rótulo no agrupado; rótulo dentro de fonte
  ou fold); IC percentil de 95%.
- **Sementes:** derivadas por nome (§2, §2.5).
- **Seleção de modelo:** só na validação ID.
- **Relato completo:** todas as tarefas, camadas, folds e reinícios são reportados.

## 5. Verificações

- **V1.** O corpus e os splits reconstruídos no Kaggle têm os hashes congelados. O portão
  `require_frozen_a3` falha antes de qualquer ajuste se não tiverem.
  - Os bytes de um parquet incluem metadados da versão do pyarrow que o gravou. Por isso, **só no
    Kaggle**, se o hash do arquivo diferir, o portão aceita um **hash do conteúdo** igual ao
    congelado (`content_sha256`: linhas ordenadas pela chave, colunas por nome, valores em forma
    canônica; `provbias.a3.common.content_sha256`). Conteúdo diferente bloqueia o ajuste.
  - As versões das bibliotecas são fixadas no notebook (iguais às locais) para que isso raramente seja
    necessário.
  - O código vem de um pacote gerado do commit congelado (`kaggle/make_bundle.py`). O commit vai
    para as saídas (`bundle.json`) e é conferido na importação.
- **V2.** Na importação: cada item de teste do RG e do LODO aparece uma vez, com as mesmas chaves do
  A1; as probabilidades são finitas e estão em [0, 1]; as representações seguem a ordem do corpus e
  são finitas.
- **V3.** B0 e B1 das predições do A3 são idênticos aos do A1 (por construção; conferido).
- **V4.** O SHA-256 de cada arquivo da GPU confere com o `job.json`. Saída adulterada ou corrompida
  falha a importação.
- **V5.** Cada F1 tem macro-F1 de validação acima do trivial. Reinícios e tarefas degeneradas são
  reportados.
- **V6.** Após o LEACE condicional, a covariância intraclasse com a fonte fica ≤ 10⁻⁶.

## 6. Exclusões, execução e regras de parada

- **Nenhuma exclusão por desempenho.** Uma tarefa que falha por motivo técnico (queda da sessão, falta
  de memória) é refeita com a mesma semente. A retomada é automática.
- **Ordem de execução:**
  1. sessão no Kaggle: reconstrução do corpus (`acquire`, `build`, `audit`, `splits`), depois
     `a3-finetune`;
  2. download das saídas;
  3. nesta máquina: `a3-integrate` e `a3-analysis`, com manifestos e registro no DVC.
- **Se a cota acabar antes do fim:** a análise só roda com a matriz completa. O que estiver incompleto
  fica pendente, nunca é analisado parcialmente como confirmatório.

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| 2026-12-26 | Primeira execução no Kaggle (sessão interativa) concluiu as 18 tarefas, mas `/kaggle/working` foi apagado ao fim da sessão; nenhum arquivo foi recuperado nem usado. | Limitação da plataforma (sessão interativa não persiste saídas). | Nenhum nos dados analisados. Os F1 de validação dos logs perdidos diferem ≤ 0,005 dos da execução usada (atenção não determinística no backward). |
| 2026-12-26 | Só o invólucro do notebook (`kaggle/a3_kaggle.py`) mudou: treino em segundo plano e envio de cada tarefa a um dataset privado no Hugging Face + `.zip` local. | "Save & Run All" não funcionou para o usuário; era preciso persistir as saídas rodando célula por célula. | Nenhum: o código do ajuste fino veio do mesmo pacote (commit `e6b9366`, conferido na importação) e o comando `a3-finetune` é o mesmo. |
| 2026-12-26 | A atenção "memory efficient" do PyTorch não é determinística no backward (aviso do torch com `warn_only=True`). | Limitação da biblioteca, não prevista no texto. | Reexecuções não são bit a bit idênticas; a variação fica dentro da variabilidade entre sementes (R4). |

## 8. Congelamento

O adendo é congelado pelo assistente de pesquisa (Claude) por delegação explícita do discente (Kauan
Divino Pouso Mariano, mensagem de 24/12/2026: "pode prosseguir com o próximo passo ideal", em
seguida ao parecer que apontava o ajuste fino como próximo passo). A orientadora havia dado o aval
para prosseguir com o projeto. A revisão formal deste texto está pendente. O commit e os hashes ficam
em `preregistro_A3.yaml`.
