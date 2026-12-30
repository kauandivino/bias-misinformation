# Adendo A9 ao pré-registro — a soma de escores em fontes nunca usadas

> **Status:** ver [`preregistro_A9.yaml`](preregistro_A9.yaml). Enquanto `status: frozen`, este texto,
> `params.yaml` (seções `a9`, `a8.encoders`, `a6.control`, `a5.methods`, `a3.finetune`, `audit`, `splits` e
> `seed`), o código em `src/provbias/a9` (e o que ele importa), `configs/sources_a9.*` e os arquivos com os
> hashes registrados definem a análise do adendo. Mudanças posteriores são **desvios** (§7). O portão
> `provbias.a9.common.require_frozen_a9` impede rodar em modo confirmatório se o estado não estiver congelado
> ou se algum arquivo de entrada tiver mudado.

Base: [pré-registro original](preregistro.md) (`78794f1`) · [A5](preregistro_A5.md) (`d8e886e`) ·
[A6](preregistro_A6.md) (`c62f653`) · [A8](preregistro_A8.md) (`f405583`) · achados do
[A8, parte G](../achados/2026-12-30_A8G_soma_detectores_ajustados.md) · escolha das fontes:
[ADR 0010](decisoes/0010-fontes-novas-a9.md).

## 0. Motivação, perguntas e o que já se sabia

O A8 confirmou que, com 20 rótulos de uma fonte nova, somar o escore do detector mitigado ao de um
classificador treinado nesses rótulos supera cada um deles. A confirmação usou detectores novos, mas as
**mesmas 5 fontes** da descoberta, e o ganho sobre só os rótulos dependia da fonte. O A9 aplica a mesma receita,
sem nenhum ajuste, a **4 fontes que nunca entraram no projeto**.

**Perguntas.**
1. Com 20 rótulos, a soma supera os dois sinais separados em fontes nunca usadas? (H12a e H12b, principais)
2. A mitigação no treino (PoE), escolhida no A5, melhora o detector também nessas fontes? (H12c)

| Parte | Detectores | Onde roda |
|---|---|---|
| **L** (lineares) | TF-IDF e BERTimbau congelado, com e sem PoE | CPU |
| **G** (ajuste fino) | BERTimbau, XLM-R e RoBERTaCrawlPT, com e sem PoE, 3 sementes | GPU (Colab ou Kaggle) |

### 0.1 Conhecimento prévio dos dados (declaração)

| Quantidade | O que já se conhecia ao congelar |
|---|---|
| Nas 5 fontes antigas: soma, só os rótulos e detectores | tudo (A5 a A8) |
| Nas 4 fontes novas: contagens, rótulos, tamanhos, datas, sobreposição com o treino, alguns textos | tudo (auditoria, ADR 0010) |
| Nas 4 fontes novas: desempenho de qualquer modelo, em qualquer receita | **nada** |

- As fontes foram escolhidas por critérios escritos antes e sem rodar modelo.
- O código foi exercitado com dados sintéticos (`tests/test_a9.py`). O ajuste linear foi conferido num fold já
  conhecido do A8. O treino de GPU foi testado com os encoders reais em 18 textos por parte, só para ver se
  carrega e grava. As saídas desse teste não foram examinadas.

### 0.2 Alcance do desenho (calculado antes, em dados já conhecidos)

As fontes antigas foram reduzidas ao tamanho e à proporção de falsas das novas, com o PoE r1 e o ERM r1 do
BERTimbau (`provbias.exploratory.a9_reach`, `results/a9_exploratory/reach.md`; 400 réplicas).

| | Meia-largura do IC de 98,75% | Poder se o efeito for 0,025 | se for 0,03 | se for 0,04 |
|---|---|---|---|---|
| H12a | 0,015 | 0,79 | 0,95 | >0,99 |
| H12b | 0,016 | 0,78 | 0,94 | >0,99 |
| H12c | 0,014 | 0,82 | 0,97 | >0,99 |

- Se o efeito for nulo, a chance de refutar fica entre 0,71 e 0,88.
- Se o efeito for exatamente 0,02, o poder é 0,50: é o próprio critério.
- A conta usa um modelo só e não inclui o ruído de semente. A média de 3 modelos deve estreitar o IC, e o ruído
  de semente deve alargá-lo.
- A fonte menor (FakeTweet.Br, 296 itens) tem erro ≈0,018 sozinha. As leituras por fonte serão imprecisas nela.

## 1. Dados e artefatos congelados

| Artefato | Uso |
|---|---|
| `data/processed/a9/corpus.parquet`, `splits.parquet` | fontes antigas e novas, grupos de quase-duplicatas e divisão |
| `data/processed/corpus.parquet`, `splits.parquet` | base do corpus do A9 e verificação V2 |
| `data/processed/embeddings/bertimbau_base/L0.npy` e índice | BERTimbau congelado nas fontes antigas (A1) |
| `data/processed/a8/l/predictions.parquet` | só a verificação V2 |
| Encoders do Hugging Face | revisão e SHA-256 dos pesos em `params.a8.encoders` |

| Fonte nova | Tipo | Itens | Falsas |
|---|---|---|---|
| WhaVax | mesma origem para os dois rótulos (WhatsApp) | 810 | 266 |
| FakeTweet.Br | mesma origem para os dois rótulos (Twitter) | 296 | 198 |
| FakeTrue.Br | origem diferente por rótulo (Boatos.org × jornais) | 3.126 | 1.728 |
| BRACE.br, 08/2024 em diante | origem diferente por rótulo (Boatos.org × Agência Brasil) | 4.931 | 2.415 |

## 2. Desenho

### 2.1 Divisão

- **Treino e validação:** as 6 fontes antigas inteiras, sem os 535 itens parecidos com itens novos. São 35.452
  itens de treino e 3.940 de validação, com o mesmo procedimento da auditoria (10%, por grupo).
- **Teste:** os 9.163 itens novos. Um só detector, por modelo e semente, atende as 4 fontes.
- Nenhum rótulo novo entra no treino do detector, na escolha da época ou na escolha de hiperparâmetros.

### 2.2 Sorteios e receitas (= A8)

Sorteio aleatório simples de k itens da fonte nova; avaliação nos demais; k ∈ {10, 20, 50}, com **k = 20** nas
decisões; 1.000 sorteios.

| Receita | O que os k rótulos fazem |
|---|---|
| só os rótulos | treinam o ridge do A6 sobre o encoder congelado e fixam o limiar |
| detector com limiar ajustado | fixam o limiar |
| **soma** | treinam o ridge e fixam o limiar de: logito padronizado do detector + escore padronizado do ridge |
| soma com escore embaralhado (N1) | como a soma, com o escore do detector permutado entre os itens |

Pesos 1:1, limiar pela regra K2 do A4, encoder local igual ao do detector na parte G e BERTimbau congelado na
parte L, tratamento de sorteio com uma classe só: tudo como no A8.

### 2.3 Parte L

ERM e PoE lineares do E2, do A1 e do A8: mesmas representações, mesmas grades de C, mesma escolha pela
validação. São determinísticos. A mitigação aqui é o PoE linear.

### 2.4 Parte G

- **Treino:** o do A5, sem mudança (`a5.train.train_one`): mesma receita, hiperparâmetros e regra de reinício.
- **Matriz:** 3 encoders × {PoE, ERM} × sementes r1, r2 e r3 = 18 ajustes, mais o embedding congelado das
  fontes novas em cada encoder. Ordem: embeddings; r1 (PoE, ERM); r2; r3.
- **Três sementes** em vez de duas, porque o mesmo detector atende todas as fontes e o erro de uma semente não
  se dilui entre elas.

### 2.5 Estatística e incerteza

- **Estatística:** diferença pareada, nos mesmos sorteios; média de fontes, modelos e sementes, pesos iguais.
- **H12a e H12b:** macro-F1. **H12c:** AUROC do detector sem rótulos, nos itens de avaliação.
- **Bootstrap:** 2.000 réplicas dos itens, estratificadas por rótulo dentro de cada fonte, com 10 sorteios por
  réplica.
- **Ruído de semente (G):** variância entre as 3 sementes da diferença **já promediada nas fontes**, por modelo,
  somada às réplicas. O A8 somava fonte a fonte porque lá cada fonte tinha o seu detector.
- **Nível:** IC de **98,75%**, Bonferroni para 4 conclusões (soma e mitigação, em L e em G).

## 3. Hipóteses, critérios e leituras

### 3.1 Com decisão (k = 20)

| ID | Estatística | Suportada se | Refutada se |
|---|---|---|---|
| **H12a** | soma(PoE) − só os rótulos, macro-F1 | Δ ≥ 0,02 **e** IC inf > 0 | IC sup < 0,02 |
| **H12b** | soma(PoE) − detector PoE com limiar ajustado, macro-F1 | Δ ≥ 0,02 **e** IC inf > 0 | IC sup < 0,02 |
| **Soma confirmada em fontes novas** | conjunção | H12a **e** H12b suportadas | alguma refutada |
| **H12c** | detector PoE − detector ERM, AUROC, sem rótulos | Δ ≥ 0,02 **e** IC inf > 0 | IC sup < 0,02 |

Nos demais casos, **inconclusiva**. A direção pelo IC é sempre relatada. Os critérios são os mesmos do A8 (H10a,
H10b) e do A5 (H7a). A **parte G responde à pergunta principal**; a L diz se vale para detectores simples.

**Alcance da conclusão.** "Vale em fontes novas" só é escrito sem ressalva se a soma for confirmada **e** nenhuma
retirada de fonte (S1) mudar a decisão. Se mudar, a conclusão é "depende da fonte", com o nome dela. "Vale quando
os dois rótulos têm a mesma origem" exige direção positiva de H12a e H12b nesse grupo (R4).

### 3.2 Expectativas (registradas para transparência; não decidem nada)

- **E1.** H12b suportada: os rótulos locais devem ajudar um detector transferido, como no A8 (+0,032).
- **E2.** H12a é a dúvida real. No A8 o ganho vinha de duas fontes. Nas fontes de origem diferente por rótulo, 20
  rótulos já podem separar bem os dois estilos, e o detector pode acrescentar pouco.
- **E3.** No WhaVax (vacinas, tema presente no treino) a soma deve ajudar; no FakeTweet.Br não há previsão.
- **E4.** H12c com direção positiva, mas menor que no A5 (+0,035), onde o método foi escolhido.
- **E5.** O detector sem rótulos deve ir pior no BRACE.br, posterior a todo o treino.

### 3.3 Leituras pré-registradas (descritivas, IC 95%)

- **R1 — orçamento:** níveis e contrastes em cada k.
- **R2 — por modelo.**
- **R3 — por fonte.**
- **R4 — por tipo de fonte:** mesma origem para os dois rótulos × origem diferente por rótulo.
- **R5 — ranqueamento (AUROC)** por fonte.
- **R6 — risco de um sorteio:** com que frequência a soma perde para cada sinal, e para os dois.
- **R7 — sem nenhum rótulo:** AUROC e macro-F1 com limiar 0,5 de cada detector, por fonte.
- **R8 — apoio:** soma(PoE) − soma(ERM), e a soma contra cada sinal em AUROC.

### 3.4 Controle negativo e sensibilidades

- **N1 — escore embaralhado.** Soma com o escore do PoE permutado − só os rótulos. **Não pode ser positiva.** Se
  for, a leitura da H12a fica suspensa até a causa ser explicada.
- **S1.** Sem uma fonte por vez. **S2.** Sem um modelo por vez.
- **S3.** Um sorteio por réplica. **S4.** Sem as quase-duplicatas dos rotulados. (Só H12a e H12b.)
- **S5.** Critério de 0,03.
- **S6.** WhaVax sem as mensagens em que os 4 médicos empataram (2 a 2), que a regra dos autores trata como não
  falsas.

## 4. Execução

1. **Dados:** `python -m provbias a9-data` (antes do congelamento; não envolve modelo).
2. **Parte L:** `a9-embed` e depois `a9-linear`, uma vez, nesta máquina.
3. **Parte G, GPU:** notebooks gerados por `kaggle/make_notebooks_a9.py` no commit congelado. Eles reconstroem os
   dados, conferem o conteúdo com o congelado e rodam `a9-gpu`, que é retomável.
4. **Parte G, análise:** `python -m provbias a9-analysis --src data/external/a9_gpu`, uma vez, **só com as 21
   tarefas completas**.

O resultado da parte L pode ser visto antes de a GPU terminar. Ele não muda a parte G, congelada no mesmo ato.

## 5. Verificações

- **V1.** Portão: estado congelado e hashes iguais; o código usado na GPU é o congelado; os arquivos de cada
  tarefa conferem com o SHA-256 registrado.
- **V2.** O ajuste linear do A9, aplicado ao fold llm4br300 do LODO, reproduz as predições gravadas no A8
  (|Δ| ≤ 10⁻⁶). Se falhar, a execução **para**.
- **V3.** O embedding do BERTimbau nas fontes novas feito na GPU difere do feito nesta CPU em no máximo 10⁻². Se
  falhar, a análise **para**.
- **V4.** Ajustes degenerados são listados e **permanecem** na análise.
- **V5.** Nenhum texto, grupo de quase-duplicatas ou fonte aparece no treino e no teste (`a9.data.check`, a cada
  construção).

## 6. Limitações conhecidas antes

- São 4 fontes, tratadas como fixas. O IC não cobre a escolha das fontes.
- **Atalho dentro da fonte nova.** No FakeTrue.Br e no BRACE.br, o rótulo coincide com a origem e com o tamanho
  do texto (medianas de 109 e 367 tokens no FakeTrue.Br; 74 e 34 no BRACE.br). Um acerto ali pode vir do estilo,
  e não da veracidade. Por isso a R4.
- Os dois corpora desse tipo tiram as falsas do Boatos.org. Não são independentes entre si, e o Selau também
  contém checagens dos mesmos boatos.
- 14% dos itens do FakeTrue.Br tinham parente próximo no corpus antigo. Os parentes saíram do treino, mas
  paráfrases do mesmo boato podem ter ficado.
- O FakeTweet.Br é pequeno e tem 98 verdadeiras.
- Três sementes por modelo ainda dão uma estimativa imprecisa do ruído de semente.
- Rótulos supostos corretos e sorteados ao acaso.
- O A9 mede desempenho na fonte nova, não "compreensão de veracidade".

**Regras de parada:** nenhuma exclusão por desempenho; nenhuma fonte, modelo, peso ou regra trocados depois dos
resultados. Uma tarefa da GPU que falhe por erro técnico é repetida com a mesma semente.

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| — | Nenhum desvio. | — | — |

## 8. Congelamento

Congelado pelo assistente de pesquisa (Claude) por delegação do discente (Kauan Divino Pouso Mariano, mensagem de
30/12/2026: "pode prosseguir para a implementação desse proximo passo"). O congelamento usa commits locais. A
revisão formal da orientadora está pendente. O commit e os hashes ficam em `preregistro_A9.yaml`.
