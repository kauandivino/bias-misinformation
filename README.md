# bias-misinformation — viés de proveniência em detectores de fake news (PT-BR)

Repositório da dissertação de mestrado (PPGCC/INF-UFG · AKCIT) que investiga se detectores de fake
news aprendem **veracidade** ou apenas a **proveniência** dos dados (fonte, plataforma, pipeline de
coleta). O repositório é um **pipeline de pesquisa reprodutível**: cada número de um resultado pode
ser rastreado até o commit do código, os parâmetros e os hashes das fontes que o produziram.

| Documento | Para quê |
|---|---|
| [projeto/pre-projeto.md](projeto/pre-projeto.md) | Pergunta de pesquisa, lacunas, hipóteses, metodologia (o "porquê") |
| [projeto/preregistro.md](projeto/preregistro.md) | Hipóteses, limiares e análises congeladas **antes** dos estudos confirmatórios |
| [projeto/decisoes/](projeto/decisoes/) | Registro de decisões metodológicas (ADRs) |
| [achados/](achados/) | Caderno de achados datado — base para a redação de artigos |
| [reports/](reports/) · [research_notes/](research_notes/) | Revisão de literatura e notas de pesquisa |
| [results/](results/) | Saídas versionadas (tabelas CSV/MD, figuras) com manifesto `_run.json` |

## Estado atual (01/12/2026)

- [x] Estrutura do pipeline (aquisição verificada por hash → build → auditoria → splits), DVC + manifestos
- [x] **Estudo 0 (auditoria) executado** — ver [achados/2026-11-30_E0_auditoria.md](achados/2026-11-30_E0_auditoria.md)
- [x] Protocolos de avaliação gerados e verificados (R, RG, LODO, LOPO, WP, IF, T)
- [x] Biblioteca de avaliação (PSR, AUROC intrafonte, bootstrap estratificado, permutação intrafonte) validada em dados sintéticos com verdade conhecida
- [x] Pré-registro de E1/E2 congelado (revisão da orientação pendente)
- [x] **E1 e E2 executados (confirmatórios)** — ver [achados/2026-11-30_E1_E2_primeiros_resultados.md](achados/2026-11-30_E1_E2_primeiros_resultados.md)
- [x] **Adendo A1: E1/E2 com embeddings congelados do BERTimbau-base (confirmatório, CPU)** — [projeto/preregistro_A1.md](projeto/preregistro_A1.md) · ver [achados/2026-12-01_A1_embeddings_congelados.md](achados/2026-12-01_A1_embeddings_congelados.md)
- [x] **Adendo A2: Estudo 4 com o encoder congelado (sondas por camada, apagamento LEACE) + brechas do A1 (confirmatório, CPU)** — [projeto/preregistro_A2.md](projeto/preregistro_A2.md) · ver [achados/2026-12-01_A2_E4_camadas_apagamento.md](achados/2026-12-01_A2_E4_camadas_apagamento.md)
- [x] **Adendo A3: ajuste fino do BERTimbau-base** — pré-registro [projeto/preregistro_A3.md](projeto/preregistro_A3.md); rodado no Kaggle (T4); H2·F, H3a·F e H5a·F suportadas, H5b·F refutada ([achados](achados/2026-12-26_A3_ajuste_fino.md))
- [x] **Adendo A4: calibração e limiar fora da fonte** — pré-registro [projeto/preregistro_A4.md](projeto/preregistro_A4.md); só CPU; H6c (50 rótulos fecham a lacuna de limiar) suportada no TF-IDF e no ajustado, H6b (EM sem rótulos) refutada, H6a inconclusiva/refutada ([achados](achados/2026-12-27_A4_calibracao_limiar.md))
- [x] **Adendo A5: mitigação do atalho durante o treino** — pré-registro [projeto/preregistro_A5.md](projeto/preregistro_A5.md); GPU ([kaggle/README.md](kaggle/README.md)); reponderação e PoE são mitigações efetivas (H7a e H7b suportadas), adversário de fonte e Group DRO refutados ([achados](achados/2026-12-28_A5_mitigacao_treino.md))
- [x] **Adendo A6: mitigação no treino + poucos rótulos no limiar** — pré-registro [projeto/preregistro_A6.md](projeto/preregistro_A6.md); só CPU; H8a (a mitigação acrescenta aos rótulos) inconclusiva, com direção positiva; H8b (o detector acrescenta aos rótulos) refutada: com 50 rótulos, treinar só neles rende mais ([achados](achados/2026-12-29_A6_mitigacao_mais_rotulos.md))
- [x] **Adendo A7: detector mitigado e rótulos locais juntos** — pré-registro [projeto/preregistro_A7.md](projeto/preregistro_A7.md); só CPU; com 50 rótulos, o escore do detector não acrescenta a quem treina neles (H9a refutada) e a mitigação deixa de importar (H9c refutada); treinar sobre os dois supera só ajustar o limiar (H9b suportada) ([achados](achados/2026-12-29_A7_mitigado_e_rotulos_juntos.md))
- [x] **Adendo A8: a soma de escores em detectores novos** — pré-registro [projeto/preregistro_A8.md](projeto/preregistro_A8.md); parte L (lineares, CPU) e parte G (sementes novas do BERTimbau, XLM-R e RoBERTaCrawlPT; GPU no Kaggle ou no Colab, ver [kaggle/README.md](kaggle/README.md)); com 20 rótulos, a soma supera só os rótulos e o detector nos três modelos ajustados (soma confirmada; o ganho sobre só os rótulos depende da fonte), e fica inconclusiva nos lineares; H10c e H11 refutadas ([achados L](achados/2026-12-29_A8L_soma_detectores_lineares.md), [achados G](achados/2026-12-30_A8G_soma_detectores_ajustados.md))
- [x] **Adendo A9: a soma de escores em fontes nunca usadas** — pré-registro [projeto/preregistro_A9.md](projeto/preregistro_A9.md); 4 fontes novas (WhaVax, FakeTweet.Br, FakeTrue.Br e BRACE.br; [ADR 0010](projeto/decisoes/0010-fontes-novas-a9.md)); parte L (lineares, CPU) e parte G (ajuste fino, GPU, ver [kaggle/README.md](kaggle/README.md)); com 20 rótulos, a soma supera o detector (H12b suportada), mas perde para só os rótulos (H12a refutada) nas duas partes; ganho do PoE suportado nos lineares, dependente do BRACE.br, e inconclusivo nos ajustados ([achados L](achados/2026-12-30_A9L_soma_fontes_novas_lineares.md), [achados G](achados/2026-12-31_A9G_soma_fontes_novas_ajustados.md), [panorama geral](achados/2026-12-31_panorama_geral.md))
- [x] **Adendo A10, parte L: Estudo 3, efeito de cada artefato (CPU)** — pré-registro [projeto/preregistro_A10.md](projeto/preregistro_A10.md); remoção de comprimento, metatexto de checagem, marcas de plataforma e entidades, com placebo de mesma dose ([ADR 0011](projeto/decisoes/0011-neutralizacao-e-placebo.md)); as quatro hipóteses (H4a–H4d) refutadas nos detectores lineares ([achados](achados/2026-12-31_A10L_artefatos_detectores_lineares.md))
- [ ] **Adendo A10, parte G: os mesmos artefatos no BERTimbau ajustado (GPU)** — [projeto/preregistro_A10G.md](projeto/preregistro_A10G.md); código e notebooks prontos, a rodar (ver [kaggle/README.md](kaggle/README.md))
- [ ] E5, E6 (e E4 com o encoder ajustado)

## Como reproduzir

Requisitos: Python ≥ 3.11, git. Nenhuma credencial é necessária (todas as fontes são públicas).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,pipeline]"

dvc repro          # roda o pipeline inteiro (≈20 min em CPU; o estágio de splits é o mais lento)
pytest             # testes (inclui validação da metodologia em dados sintéticos)
```

Sem DVC, os estágios podem ser rodados na ordem, um a um:

```bash
python -m provbias acquire   # baixa as fontes fixadas e verifica contra configs/sources.lock.json
python -m provbias build     # integra no esquema canônico -> data/interim/corpus_raw.parquet
python -m provbias audit     # Estudo 0 -> data/processed/corpus.parquet + results/e0/audit/
python -m provbias splits    # protocolos -> data/processed/splits.parquet + results/e0/splits/
python -m provbias e1        # exige pré-registro congelado (ou --exploratory)
python -m provbias e2        # idem

# Adendo A1 (embeddings congelados; pip install -e ".[encoders]", torch CPU)
python -m provbias embed --rep bertimbau_base   # ≈6,5 h em 4 núcleos; não usa rótulos
python -m provbias embed-verify                 # integridade e alinhamento item → linha
python -m provbias a1-e1 && python -m provbias a1-e2   # exigem preregistro_A1.yaml congelado
python -m provbias a1-compare && python -m provbias a1-consistency

# Adendo A2 (Estudo 4 com o encoder congelado + brechas do A1; exige preregistro_A2.yaml congelado)
python -m provbias a2-probe     # sondas ridge por camada (13 camadas; L0 e L4)
python -m provbias a2-tension   # tensão E1×E2 (T1, T2) + LODO por fold (G2) + truncamento (G3)
python -m provbias a2-erasure   # LEACE condicional/marginal/aleatório na representação do detector
python -m provbias a2-cgrid     # A1 refeito com a grade de C estendida (G1)
python -m provbias a2-report    # decisões H5a·C, H5b·C, H5·C e leituras P1–P3

# Adendo A3 (ajuste fino; a parte de GPU roda no Kaggle — ver kaggle/README.md)
python kaggle/make_bundle.py                                   # pacote de código para o Kaggle
python -m provbias a3-finetune --out /kaggle/working/a3        # (no Kaggle) retomável
python -m provbias a3-integrate --src data/external/a3_kaggle  # verifica e aplica o avaliador congelado
python -m provbias a3-analysis --src data/external/a3_kaggle   # sondas, LEACE, comparação, H5·F

# Adendo A4 (calibração e limiar fora da fonte; CPU)
python -m provbias a4-calibration                              # H6a–H6c, leituras R1–R7

# Adendo A5 (mitigação durante o treino): GPU no Kaggle (kaggle/a5_kaggle.py), depois CPU
python -m provbias a5-analysis --src data/external/a5_kaggle   # H7a–H7c, leituras R1–R7, S1

# Adendo A6 (mitigação no treino + poucos rótulos no limiar; CPU, ≈10 min)
python -m provbias a6-combine                                  # H8a, H8b, leituras R1–R7, S1–S5

# Adendo A7 (detector mitigado e rótulos locais juntos; CPU, ≈27 min)
python -m provbias a7-joint                                    # H9a–H9c, leituras R1–R7, S1–S5, N1
python -m provbias.exploratory.a7_ceiling                      # exploratório: controle positivo e soma simples

# Adendo A8 (soma de escores em detectores novos)
python -m provbias.exploratory.a8_reach                        # alcance do desenho, calculado antes do congelamento
python -m provbias a8-linear                                   # parte L (CPU): H10a–H10c em detectores lineares
python kaggle/make_notebooks.py                                # notebooks da parte G -> dist/a8_{kaggle,colab}.ipynb
python -m provbias a8-analysis --src data/external/a8_gpu      # parte G: H10a–H10c, H11, leituras R1–R8

# Adendo A9 (soma de escores em fontes nunca usadas)
python -m provbias.exploratory.a9_reach                        # alcance do desenho, só com dados já conhecidos
python -m provbias a9-data                                     # baixa e audita as fontes novas e monta a divisão (≈2 min)
python -m provbias a9-embed                                    # BERTimbau congelado nas fontes novas (CPU; retomável)
python -m provbias a9-linear                                   # parte L: H12a–H12c em detectores lineares
python kaggle/make_notebooks_a9.py                             # notebooks da parte G -> dist/a9_{colab,kaggle}.ipynb
python -m provbias a9-analysis --src data/external/a9_gpu      # parte G: H12a–H12c, leituras R1–R8
python -m provbias.exploratory.a9_length                       # exploratório: papel do tamanho do texto

# Adendo A10 (Estudo 3: efeito de cada artefato), parte L
python -m provbias e3-texts                                    # textos sem cada artefato e placebos
OPENBLAS_NUM_THREADS=4 python -m provbias e3-tfidf             # TF-IDF (≈30 min; 4 threads para reproduzir o E2)
python -m provbias e3-bert                                     # BERTimbau congelado (CPU, ≈7 h; retomável)
python -m provbias e3-analysis                                 # H4a–H4d, leituras R2–R9, controles
python -m provbias.exploratory.a10_checks                      # conferências feitas depois dos resultados
python kaggle/make_notebooks_a10.py                            # notebooks da parte G -> dist/a10_{colab,kaggle}.ipynb
python -m provbias e3g-analysis --src data/external/a10_gpu    # parte G: H4a–H4d no BERTimbau ajustado
```

Com DVC, rode um estágio isolado com `dvc repro -s <estágio>`. **Não** use `dvc repro -f <estágio>`
sem `-s`: o `-f` força toda a cadeia a montante (inclusive a extração de embeddings).

Reprodução bit a bit de modelos com `lbfgs` multinomial (o B2) exige o mesmo número de threads de BLAS
da execução original: o A1 rodou com 4 threads; `a2-erasure`/`a2-cgrid` rodam em 4 processos com 1
thread cada (ver o desvio do adendo A2). O TF-IDF com `liblinear` também muda, na quarta casa do escore (desvio do
adendo A10).

```mermaid
graph LR
  S[configs/sources.yaml<br/>+ sources.lock.json] --> A[acquire]
  A --> B[build]
  B --> C[audit · E0]
  C --> D[splits]
  D --> G{pré-registro<br/>congelado?}
  G -- sim --> E1[E1 identificabilidade]
  G -- sim --> E2[E2 dependência]
  P[params.yaml] -.-> B & C & D & E1 & E2
```

## Princípios de reprodutibilidade e rigor

1. **Fontes fixadas e verificadas.** Toda fonte aponta para uma versão imutável (commit, revisão do
   Hugging Face, versão do Kaggle). O primeiro download grava o SHA-256 em
   `configs/sources.lock.json`; downloads posteriores que divergirem **falham**.
2. **Parâmetros em um só lugar.** `params.yaml` é a fonte única; cada estágio do `dvc.yaml` declara
   as chaves de que depende.
3. **Manifesto de execução.** Cada estágio grava `results/<estudo>/<estágio>/_run.json` com commit
   (e se a árvore estava suja), ambiente, parâmetros e hashes de entradas e saídas.
4. **Sementes derivadas por nome** (`provbias.utils.seeds.derive_seed`): cada procedimento aleatório
   é reprodutível isoladamente.
5. **Políticas reversíveis.** A auditoria não apaga linhas: marca `keep`/`drop_reason`; o arquivo
   guarda tudo, e qualquer política pode ser revista.
6. **Splits com invariantes verificados** (sem vazamento por quase-duplicatas; checados a cada execução).
7. **Pré-registro com portão.** E1+ não rodam em modo confirmatório sem `projeto/preregistro.yaml`
   congelado e com os hashes de corpus/splits batendo.
8. **Seleção de modelo só na validação ID.** Nunca no teste ou no OOD.

## Estrutura

```
configs/            fontes (URLs fixadas) e lock de hashes
params.yaml         parâmetros de todos os estágios
dvc.yaml            DAG do pipeline
src/provbias/
  data/             aquisição verificada e carregadores por fonte -> esquema canônico
  text/             normalizações, atributos superficiais, léxicos de marcadores
  audit/            Estudo 0: duplicatas, reconciliação com o FakenewsBR, inventário de artefatos
  splits/           protocolos de avaliação e seus invariantes
  eval/             métricas (PSR, AUROC intrafonte, ECE), bootstrap, testes, permutação
  models/           baselines de proveniência (B0–B4) e TF-IDF+LR
  exploratory/      análises feitas depois dos resultados; não decidem hipóteses
  experiments/      E1, E2, escada de normalização, portão do pré-registro
tests/              testes unitários + validação metodológica sintética
results/            saídas pequenas, versionadas (CSV/MD/PNG + _run.json)
data/               (fora do git) raw/ interim/ processed/ — reconstruível com `dvc repro`
achados/            caderno de achados (datado)
projeto/            pré-projeto, pré-registro, decisões
notebooks/          exploração livre (nunca fonte de resultado)
```

## Dados e licenças

Os textos **não são redistribuídos** aqui: as licenças das fontes são heterogêneas (Selau: "Unknown";
Fake.br e LLM4BR-300: não declaradas; FakeWhatsApp.BR: GPL-3.0; HF Portuguese Fact-Checking: MIT).
O pipeline baixa cada fonte do local original. Resultados publicados contêm apenas estatísticas
agregadas e identificadores. Arquivos de revisão manual com textos ficam em `data/processed/review/`
(fora do git).
