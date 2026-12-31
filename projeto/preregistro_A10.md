# Adendo A10 ao pré-registro — Estudo 3: que artefatos carregam a proveniência

> **Status:** ver [`preregistro_A10.yaml`](preregistro_A10.yaml). Enquanto `status: frozen`, este texto,
> `params.yaml` (seções `e3`, `encoders.bertimbau_base` e `seed`), o código em `src/provbias/e3` (e o que ele
> importa) e os arquivos com os hashes registrados definem a análise. Mudanças posteriores são **desvios** (§7).
> O portão `provbias.e3.common.require_frozen_e3` impede rodar sem o congelamento.

Base: [pré-projeto](pre-projeto.md) §3 (SP3, H4) e §9.6 · [pré-registro original](preregistro.md) (`78794f1`) ·
[A1](preregistro_A1.md) · [A9](preregistro_A9.md) (`c5077d0`) · [ADR 0011](decisoes/0011-neutralizacao-e-placebo.md).

## 0. Motivação, pergunta e o que já se sabia

O projeto já mediu **quanto** do desempenho vem da proveniência: cerca de metade do ganho de AUROC (E2), com queda
de 0,18 de macro-F1 fora da fonte. Falta saber **por quê**.

**Pergunta (SP3).** Quais traços do texto carregam a proveniência, e quanto cada um pesa nas decisões do detector?

| Parte | Detectores | Onde roda |
|---|---|---|
| **L** (lineares) | TF-IDF (E2) e BERTimbau congelado (A1) | CPU, congelada aqui |
| **G** (ajuste fino) | BERTimbau | GPU; desenho e critérios fixados aqui, código congelado em commit próprio antes de rodar (§4.2) |

### 0.1 Conhecimento prévio (declaração)

| Quantidade | O que já se conhecia ao congelar |
|---|---|
| Desempenho dos detectores com o texto **original**, dentro e fora da fonte | tudo (E2, A1) |
| Quanto da **fonte** se reconhece sem pontuação, sem tamanho e sem entidades | tudo (E1, escada L0–L6) |
| Quantos itens e palavras cada artefato toca, por fonte e rótulo | tudo (`results/e3/texts/coverage.md`) |
| AUROC dos detectores originais só entre itens de tamanho parecido (R7b) | **visto** no ensaio da análise |
| Desempenho de qualquer detector treinado ou testado em texto neutralizado | **nada** |

- Sobre a R7b: fora da fonte, comparar só itens de tamanho parecido *aumenta* o AUROC no COVID19.BR e no
  FakeWhatsApp.BR (+0,04 a +0,06). Ela é relatada como leitura já conhecida e não decide nada.
- O código foi exercitado com dados sintéticos (`tests/test_e3.py`) e com predições **falsas** (escores conhecidos
  do E2 e do A1 mais ruído). O tempo de um ajuste em texto neutralizado foi medido sem calcular métrica.

### 0.2 Por que o placebo entra na decisão

O pré-projeto suporta a H4 se neutralizar o artefato (i) derruba o desempenho dentro da fonte em pelo menos 3 pontos,
(ii) reduz a distância entre dentro e fora e (iii) troca pelo menos 10% das predições. No ensaio, **ruído puro**
somado aos escores, sem artefato nenhum, cumpriu os três: queda de 0,032, distância menor em 0,021 e 13% de trocas.
O motivo é que apagar informação derruba mais quem tinha mais a perder.

Por isso cada artefato tem um **placebo**: a mesma quantidade de palavras removida sem mirar o artefato. A H4 passa a
exigir que os efeitos (i) e (ii) **superem os do placebo**. É uma regra mais dura que a do pré-projeto, adotada antes
de qualquer resultado.

### 0.3 Alcance do desenho

No mesmo ensaio, com cerca de 13% das predições trocadas, as meias-larguras do IC de 99,375% foram 0,007 (queda),
0,010 (redução da distância) e 0,009 a 0,012 (efeitos sobre o placebo). Se as trocas forem muito mais frequentes, os IC
alargam. Efeitos específicos abaixo de ≈0,01 tendem a ficar inconclusivos.

## 1. Dados congelados

| Artefato | Uso |
|---|---|
| `data/processed/{corpus,splits}.parquet` | itens, rótulos e folds (RG e LODO) |
| `data/processed/a9/{corpus,splits}.parquet` | as 4 fontes novas (leitura R5) |
| `data/processed/e3/texts.parquet`, `coverage.parquet` | os textos em cada condição e o que cada uma tocou |
| `data/processed/embeddings/bertimbau_base/L0.npy` e índice | BERTimbau congelado no texto original |
| predições do E2 e do A1 | só a verificação V2 |

**Fontes das médias:** COVID19.BR, Fake.br, FakeWhatsApp.BR, LLM4BR-300 e Selau (as elegíveis da H3a). O MuMiN-PT
participa do treino.

## 2. Desenho

### 2.1 Artefatos e neutralização

Todos são neutralizados por **remoção**, com a mesma regra para qualquer item. A regra não vê fonte nem rótulo.

| Artefato | O que sai |
|---|---|
| **Comprimento** (`comp`) | tudo depois das 12 primeiras palavras (a janela do E1) |
| **Metatexto de checagem** (`meta`) | veredito ("é falso que", "boato"), nomes de checadores, moldura ("circula nas redes"), "(...)", texto entre colchetes e "?" no fim |
| **Marcas de plataforma e veículo** (`marc`) | links, emojis, @menções, "#", negrito do WhatsApp, "compartilhe", "urgente", "veja", nomes de veículos, "leia mais", "fonte:" |
| **Entidades e datas** (`ent`) | nomes próprios (vocabulário aprendido pelas maiúsculas do corpus, sem rótulo) e expressões de tempo |

- `meta`, `marc` e `ent` não se sobrepõem. Nas combinações, o corte de tamanho vem por último.
- **Por que 12 palavras.** É a janela do E1 e a dose que mais iguala os tamanhos: a distância média entre o AUROC do
  tamanho e 0,5 cai de 0,16 para 0,05. O Fake.br já vem com o tamanho igualado pelos autores.

### 2.2 Placebos

| Placebo | Construção |
|---|---|
| de `meta`, `marc` e `ent` | em cada item, apaga ao acaso tantas palavras quantas o artefato apagou, sem tocar no artefato; 3 sorteios no TF-IDF, 1 no BERTimbau |
| de `comp` | em cada fonte, mantém o mesmo total de palavras que o corte em 12, mas proporcional à raiz do tamanho: o texto maior continua maior |

### 2.3 As quatro células

| | Teste original | Teste neutralizado |
|---|---|---|
| **Treino original** | referência | o detector depende do traço? (trocas) |
| **Treino neutralizado** | transferência inversa | desempenho sem o traço disponível |

Dentro da fonte = RG (5 folds). Fora da fonte = LODO (5 folds), **nos mesmos itens**. Neutralizar a validação
acompanha o treino, inclusive na escolha do C.

### 2.4 Detectores e matriz

- **TF-IDF:** o detector do E2, com as mesmas sementes e a mesma grade de C. Treinado em 31 condições: original, as 15
  combinações dos 4 artefatos, 10 placebos, 2 doses mais brandas do corte (24 e 48 palavras) com placebo, e o controle
  positivo.
- **BERTimbau congelado:** o detector do A1. Condições: original, os 4 artefatos e os 4 juntos.
- **Placebo do BERTimbau:** só para o artefato cuja queda média dos dois detectores atinja 0,03. Abaixo disso a H4 não
  pode ser suportada, e cada placebo custa até 2,5 h de CPU. Sem o placebo, os critérios (iv) e (v) constam como não
  calculados.

### 2.5 Estatística

- **Medida:** macro-F1 por fonte, limiar 0,5 (= H3a); média das 5 fontes; média dos 2 detectores.
- **Trocas:** parte das predições dentro da fonte que mudam quando só o teste é neutralizado, entre os itens que a
  neutralização tocou. Fonte com menos de 30 itens tocados fica fora dessa média.
- **Bootstrap:** 4.000 réplicas dos itens, por rótulo dentro da fonte, iguais para todas as condições.
- **Nível:** IC de **99,375%** (Bonferroni: 4 artefatos × 2 partes).

## 3. Hipóteses, critérios e leituras

### 3.1 Com decisão

**H4a** comprimento · **H4b** metatexto de checagem · **H4c** marcas de plataforma e veículo · **H4d** entidades e
datas (secundária no pré-projeto; decidida com a mesma regra).

| Critério | Exigência para suportar | Exclui a hipótese se |
|---|---|---|
| (i) queda dentro da fonte | ≥ 0,03 e IC inf > 0 | IC sup < 0,03 |
| (ii) redução da distância dentro − fora | IC inf > 0 | IC sup ≤ 0 |
| (iii) trocas | ≥ 10% | IC sup < 10% |
| (iv) queda − queda do placebo | IC inf > 0 | IC sup ≤ 0 |
| (v) redução da distância − a do placebo | IC inf > 0 | IC sup ≤ 0 |

- **Suportada:** os cinco. **Refutada:** algum excluído. **Inconclusiva:** o resto. O critério que faltou é sempre
  relatado.
- **H4 (geral), por parte:** suportada se algum artefato for suportado; refutada se os quatro forem refutados.
- O pré-projeto refutava a H4 só com "nenhum efeito significativo após correção". Esse teste também é relatado
  (p da queda, com Holm). "Refutada" aqui quer dizer que o efeito não chega ao tamanho exigido ou não passa do placebo,
  **não** que o efeito seja nulo.

| Resultado | O que se pode escrever |
|---|---|
| (i) a (v) cumpridos | o artefato explica parte mensurável da dependência da proveniência |
| (i) a (iii), sem (iv) ou (v) | tirar o traço custa desempenho, mas não mais que tirar texto ao acaso |
| (i) excluído | o artefato, sozinho, pesa menos de 3 pontos |
| os quatro refutados | a proveniência é difusa: não está concentrada nestes traços |

### 3.2 Expectativas (para transparência; não decidem nada)

- **X1.** O corte de tamanho derruba bem mais de 0,03. A dúvida é se supera o placebo: esperado sim no COVID19.BR, no
  FakeWhatsApp.BR e no LLM4BR-300, e perto de zero no Fake.br e no Selau.
- **X2.** H4b e H4c refutadas na parte L. O TF-IDF não vê pontuação nem emoji, e o metatexto toca menos de 20% dos
  itens em quase todas as fontes.
- **X3.** Entidades: queda entre 0,01 e 0,03, perto da do placebo.
- **X4.** A soma dos efeitos isolados fica longe de explicar a distância entre dentro e fora.

### 3.3 Leituras pré-registradas (descritivas, IC 95%)

- **R1 — cobertura** de cada artefato por fonte e rótulo (já conhecida).
- **R2 — as quatro células**, os efeitos médios e a parte da distância que cada artefato explica.
- **R3 — por detector. R4 — por fonte.**
- **R5 — em AUROC**, e se remover o artefato ajuda nas 4 fontes novas do A9 (só TF-IDF, com o placebo ao lado).
- **R6 — fatorial (TF-IDF):** contribuição média de cada artefato em todas as ordens de remoção (Shapley), interação, e
  a sequência cumulativa em ordem de efeito.
- **R7 — comprimento:** dose do corte (12, 24, 48 palavras) e AUROC entre itens de tamanho parecido, sem mexer no texto.
- **R8 — o artefato carrega a fonte?** Queda na identificação da fonte (5 classes, como no E1) sem o artefato.
- **R9 — peso no escore (TF-IDF):** parte do peso absoluto do escore que está nas palavras do artefato, comparada à parte
  das palavras. No modelo linear a atribuição é exata e dispensa validar um método aproximado.

### 3.4 Controles e sensibilidades

- **Controle positivo.** Uma palavra artificial em 60% das falsas e 5% das verdadeiras de todas as fontes, ausente na
  fonte deixada de fora. Precisa cumprir (i), (ii) e (iii). Se não cumprir, as refutações ficam suspensas.
- **Controle negativo.** A diferença entre sorteios do mesmo placebo não pode excluir o zero.
- **S1.** Sem uma fonte por vez. **S2.** Um detector por vez. **S3.** Trocas em todos os itens.

## 4. Execução

### 4.1 Parte L (CPU, uma vez, nesta máquina)

1. `e3-texts`: antes do congelamento; não envolve modelo.
2. `e3-tfidf`, depois `e3-bert` (retomável; várias horas) e `e3-analysis`.

As saídas do TF-IDF não são analisadas antes de o BERTimbau terminar. A única conta feita entre os dois é a regra do
placebo (§2.4), aplicada pelo código.

### 4.2 Parte G (GPU, depois)

- **Modelo e treino:** BERTimbau, com a receita do A3 sem mudança e a semente do A3 em cada fold.
- **Matriz:** treino original e com cada um dos 4 artefatos, em RG (5 folds) e LODO (5 folds): 50 ajustes. O placebo roda
  só para os artefatos com queda pontual ≥ 0,03 na própria parte G.
- **Critérios:** os da §3.1. O IC soma o ruído de semente, estimado nas réplicas do ERM do A3 e do A5.
- O resultado da parte L **não muda** artefatos, textos, matriz ou critérios da parte G.
- **Exploratório, separado da H4:** a inversão do RoBERTaCrawlPT no FakeTrue.Br (A9), retreinando esse modelo sem cada
  artefato.

## 5. Verificações

- **V1.** Portão: estado congelado e hashes iguais.
- **V2.** No texto original, as predições reproduzem as do E2 e do A1 (|Δ| ≤ 10⁻⁶). Se falhar, a análise **para**.
- **V3 e V4.** Controles positivo e negativo (§3.4).
- **V5.** Os testes sintéticos: o método acha um artefato plantado e não suporta os ausentes; ruído puro não passa.

## 6. Limitações conhecidas antes

- **Remover não é o mesmo que reescrever.** Cortar em 12 palavras tira conteúdo. O placebo controla a quantidade, mas
  não quais palavras: o corte mantém o começo do texto, e o placebo do corte também.
- **Os dois placebos do tamanho não são iguais em dose item a item**, só no total de cada fonte. No LLM4BR-300 as falsas
  perdem mais no placebo (86% contra 59%).
- **Os léxicos têm alcance limitado.** Efeito pequeno pode ser léxico incompleto. Entidades são achadas por maiúsculas,
  sem um reconhecedor treinado.
- **Caixa alta e pontuação interna** não são neutralizadas. O TF-IDF não as vê; o BERTimbau vê.
- **Tema** não é tratado como artefato (pré-projeto §7.3). Entidades e tema se misturam, e parte do efeito de `ent` pode
  ser legítima.
- São 5 fontes fixas e modelos deterministas: o IC não cobre a escolha das fontes nem do conjunto de treino.
- Mede dependência do detector, não a intenção de quem escreveu.

**Regras de parada:** nenhuma exclusão por desempenho; nenhum léxico, dose ou critério trocado depois dos resultados.

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| 31/12/2026 | O TF-IDF da parte L foi rodado de novo, com `OPENBLAS_NUM_THREADS=4`. Vale a segunda rodada. Registrado antes de ver qualquer efeito. | A V2 falhou na primeira rodada e a análise parou, como previsto: no BERTimbau a diferença máxima foi 8×10⁻¹⁶, mas no TF-IDF foi 1,2×10⁻⁴. A causa é arredondamento. O E2 rodou com 4 threads de BLAS, e cada processo paralelo do A10 ficou com 1. Em três folds refeitos, 4 threads reproduzem o E2 e 1 thread reproduz a primeira rodada, ambos com diferença 0. | Nenhuma mudança de código, texto, tolerância ou critério. O BERTimbau é reajustado (1 thread, como antes) porque lê a saída do TF-IDF; os embeddings são os mesmos. A primeira rodada fica guardada, e as decisões das duas serão comparadas e relatadas. |

## 8. Congelamento

Congelado pelo assistente de pesquisa (Claude) por delegação do discente (Kauan Divino Pouso Mariano, mensagem de
31/12/2026: "pode escrever o pré-registro, congelando com commits locais e rodando a parte em CPU"). A revisão formal da
orientadora está pendente. O commit e os hashes ficam em `preregistro_A10.yaml`.
