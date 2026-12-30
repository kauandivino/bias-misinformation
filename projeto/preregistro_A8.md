# Adendo A8 ao pré-registro — a soma de escores em detectores novos

> **Status:** ver [`preregistro_A8.yaml`](preregistro_A8.yaml). Enquanto `status: frozen`, este texto,
> `params.yaml` (seções `a8`, `a6`, `a4`, `a5`, `a3.finetune` e `seed`), o código em `src/provbias/a8` (e o
> que ele importa) e os arquivos com os hashes registrados definem a análise do adendo. Mudanças
> posteriores são **desvios** (§7). O portão `provbias.a8.common.require_frozen_a8` impede rodar qualquer
> parte em modo confirmatório se o estado não estiver congelado ou se algum arquivo de entrada tiver mudado.

Base: [pré-registro original](preregistro.md) (`78794f1`) · [A4](preregistro_A4.md) (`3ee66a6`) ·
[A5](preregistro_A5.md) (`d8e886e`) · [A6](preregistro_A6.md) (`c62f653`) · [A7](preregistro_A7.md)
(`1d8b57c`) · achados do [A7](../achados/2026-12-29_A7_mitigado_e_rotulos_juntos.md).

## 0. Motivação, perguntas e o que já se sabia

O A7 mostrou que, com 50 rótulos de uma fonte nova, o detector transferido não acrescenta nada a quem
treina nesses rótulos. Uma análise **exploratória** do mesmo adendo sugeriu que, com cerca de 20 rótulos, a
**soma simples** dos dois escores supera cada um deles (0,728 contra 0,701 e 0,700). Esse resultado foi
encontrado depois de ver os dados, com uma semente de um só modelo. O A8 testa se ele se repete em
**detectores que ainda não foram avaliados dessa forma**.

**Perguntas.**
1. Com 20 rótulos, a soma supera os dois sinais separados em detectores novos? (H10a e H10b, principais)
2. Na soma, a **mitigação** no treino (PoE) ainda importa? (H10c)
3. A **representação interna** do detector mitigado serve melhor que o encoder congelado para treinar nos
   poucos rótulos? (H11) O A5 não guardou essa representação, e o A7 declarou isso como limitação.

O estudo tem duas partes, com as mesmas hipóteses e o mesmo código de análise:

| Parte | Detectores | Onde roda |
|---|---|---|
| **L** (lineares) | TF-IDF e BERTimbau congelado, com e sem PoE | CPU |
| **G** (ajuste fino) | BERTimbau com sementes novas, XLM-R e RoBERTaCrawlPT, com e sem PoE | GPU (Kaggle ou Colab) |

### 0.1 Conhecimento prévio dos dados (declaração)

| Quantidade | O que já se conhecia ao congelar |
|---|---|
| Só os rótulos, com BERTimbau congelado (todos os k e fontes) | tudo (A6, A7) |
| Soma com PoE r0, `rw` r0 e ERM r0–r2 do BERTimbau | tudo (A7, exploratório) |
| Desempenho fora da fonte dos detectores ERM lineares | tudo (E2, A1) |
| Somas com detectores lineares; PoE linear | **nada** |
| PoE r1 e r2 do BERTimbau; XLM-R e RoBERTaCrawlPT, em qualquer forma | **nada** |
| Treino em poucos rótulos sobre a representação de um detector, fora da fonte | **nada** |

- Na parte G, a soma com o ERM do BERTimbau (r1 e r2) já entrou na média do ERM no A7. Ela é um dos três
  termos de comparação da H10c·G. Os outros dois são novos.
- **As fontes e os itens são os mesmos da descoberta.** O A8 é uma replicação em **detectores** novos, não
  em fontes novas.
- O código foi exercitado só com dados sintéticos (`tests/test_a8.py`) e, com os encoders reais, em amostras
  de 24 textos, para verificar se carregam e treinam. Nenhum resultado do A8 foi calculado.

### 0.2 Alcance do desenho (calculado antes, em dados já conhecidos)

No A7, o critério de 0,03 não era alcançável nem no caso favorável, e isso só foi percebido depois. Aqui o
alcance foi medido **antes** (`provbias.exploratory.a8_reach`, `results/a8_exploratory/reach.md`), com o
PoE r0 já conhecido e com um escore sintético de mesmo AUROC e independente do texto dado o rótulo (o caso
favorável).

- **k = 20:** o teto do ganho é ≈0,047 sobre só os rótulos e ≈0,046 sobre o detector. O PoE r0 observou
  ≈0,027 e ≈0,028. Há espaço para detectar o efeito contra os **dois** sinais.
- **k = 10:** o teto contra o detector cai para ≈0,026. Por isso as decisões usam k = 20.
- **Sorteios por réplica:** com 10 sorteios em vez de 1, o erro-padrão da média cai para cerca de um terço.
- **Poder em k = 20,** com o critério abaixo e um efeito verdadeiro de 0,025: ≈0,97 (H10a) e ≈0,91 (H10b).

## 1. Dados e artefatos congelados

| Artefato | Uso |
|---|---|
| `data/processed/corpus.parquet`, `splits.parquet` | rótulos, textos, quase-duplicatas e o LODO |
| `data/processed/a5/predictions.parquet` | ERM r1 e r2 do BERTimbau |
| `data/processed/embeddings/bertimbau_base/L0.npy` e índice | BERTimbau congelado (A1) |
| `data/processed/predictions/e2.parquet`, `.../bertimbau_base/predictions/e2.parquet` | detectores ERM lineares (E2, A1) |
| `data/processed/a7/draws.parquet` | só a verificação V2 |
| Encoders do Hugging Face | revisão e SHA-256 dos pesos fixados em `params.a8.encoders` |

## 2. Desenho

### 2.1 Fontes, sorteios e avaliação

Idênticos aos do A6 e do A7: 5 fontes (covid19br, fakebr, fakewhatsapp_br, llm4br300, selau_pfn), LODO,
sorteio aleatório simples de k itens da fonte nova, avaliação nos itens não sorteados. k ∈ {10, 20, 50},
com **k = 20** nas decisões. Os 1.000 sorteios pontuais são os mesmos do A4–A7.

### 2.2 Parte L: detectores lineares

- **ERM:** as predições já gravadas do E2 (TF-IDF, palavras 1–2) e do A1 (BERTimbau congelado). Nada é
  refeito.
- **PoE linear:** regressão logística com o viés da fonte como termo fixo,
  P(falsa | x, s) = σ(w·x + b + logit P(falsa | s)). No teste usa-se só σ(w·x + b). Mesma representação,
  mesma grade de C e mesma escolha pela validação dentro das fontes de treino.
- O ERM gravado usa pesos de classe balanceados e o PoE não, como no A5. Isso afeta sobretudo o intercepto,
  que a padronização do logito e o limiar K2 anulam.
- Os ajustes são determinísticos: não há ruído de semente.

### 2.3 Parte G: detectores ajustados na GPU

- **Treino:** o do A5, sem mudança (`a5.train.train_one`): mesma receita, mesmos hiperparâmetros, mesmos
  critérios de parada e reinício. Só mudam o encoder e a semente.
- **Encoders do núcleo:** BERTimbau-base (o dos adendos anteriores), XLM-R base (multilíngue) e
  RoBERTaCrawlPT base (português; outra arquitetura e outro corpus de pré-treino).
- **Sementes:** r1 e r2. O PoE r0 do BERTimbau, em que a soma foi descoberta, **não** entra nas decisões.
- **Matriz:** 3 embeddings congelados e 50 ajustes (PoE: 3 encoders × 5 fontes × 2 sementes; ERM: 2 × 5 × 2,
  porque o ERM r1 e r2 do BERTimbau vem do A5). Ordem: embeddings; PoE r1; ERM r1; PoE r2; ERM r2.
- **Opcionais (só leitura, R8):** Albertina 100M PT-BR (DeBERTa) e BERTimbau-large, PoE r1.
- **Saídas:** probabilidade e representação interna (média da última camada ajustada) dos itens da fonte
  deixada de fora. Nenhum rótulo dessa fonte entra no treino do detector.
- **Ajuste fino continuado (R7):** nas tarefas PoE r1 do núcleo, o detector continua treinando em k ∈ {20,
  50} rótulos da fonte nova: 60 passos, lote 8, taxa 2·10⁻⁵, sem validação; 10 sorteios (os primeiros 10
  sorteios pontuais); avaliação em até 3.000 itens fixos por fonte. Os valores são fixos, sem busca.

### 2.4 Receitas comparadas

| Receita | O que os k rótulos fazem |
|---|---|
| só os rótulos | treinam o ridge do A6 sobre o encoder **congelado** e fixam o limiar |
| detector com limiar ajustado | fixam o limiar |
| **soma** | treinam o ridge e fixam o limiar de: logito padronizado do detector + escore padronizado do ridge |
| treino sobre a representação (só G) | treinam o mesmo ridge sobre a representação **interna** do detector e fixam o limiar |
| soma com escore embaralhado (N1) | como a soma, com o escore do detector permutado entre os itens |

- **A soma tem peso 1:1 e não aprende nada além do ridge.** É a S2 do A7, sem alteração.
- **Encoder do classificador local:** na parte L, sempre o BERTimbau congelado, como no A7. Na parte G, o
  encoder congelado **do próprio modelo**: quem usa o XLM-R tem o XLM-R para os dois papéis.
- **Limiar:** regra K2 do A4 em todas (quantil com a prevalência suavizada dos k).
- **Uma classe só nos k:** o ridge não tem o que aprender. "Só os rótulos" prediz essa classe para todos; a
  soma usa só o detector.

### 2.5 Estatística e incerteza

- **Estatística:** diferença pareada de macro-F1 na fonte nova, nos mesmos sorteios; média sobre fontes,
  modelos e sementes, com pesos iguais.
- **Pontual:** média de 1.000 sorteios.
- **Bootstrap:** 2.000 réplicas dos itens (estratificadas por rótulo), com a média de **10 sorteios por
  réplica**. O alvo é o desempenho **médio** sobre sorteios. O A6 e o A7 usaram 1 sorteio por réplica, o que
  soma ao intervalo a sorte de um único sorteio; essa versão é a S3, e o risco de um sorteio é a R5.
- **Ruído de semente (parte G):** somado às réplicas, com a variância entre r1 e r2 medida na própria
  diferença, por fonte e modelo.
- **Nível:** IC de **99%**, Bonferroni para as 5 conclusões do adendo (soma em L e G, mitigação em L e G,
  representação em G).

## 3. Hipóteses, critérios e leituras

### 3.1 Com decisão (k = 20)

| ID | Estatística | Suportada se | Refutada se |
|---|---|---|---|
| **H10a** | soma(PoE) − só os rótulos | Δ ≥ 0,02 **e** IC inf > 0 | IC sup < 0,02 |
| **H10b** | soma(PoE) − detector PoE com limiar ajustado | Δ ≥ 0,02 **e** IC inf > 0 | IC sup < 0,02 |
| **H10c** | soma(PoE) − soma(ERM) | Δ ≥ 0,02 **e** IC inf > 0 | IC sup < 0,02 |
| **H11** (só G) | ridge na representação do PoE − ridge no encoder congelado | Δ ≥ 0,02 **e** IC inf > 0 | IC sup < 0,02 |
| **Soma confirmada** | conjunção | H10a **e** H10b suportadas | alguma refutada |

Nos demais casos, **inconclusiva**. A **direção** (positivo, negativo ou compatível com igualdade, pelo IC
de 99%) é sempre relatada. H10a, H10b e H10c são decididas em separado nas partes L e G. **A parte G
responde à pergunta principal**, porque é a do tipo de detector em que a soma foi descoberta. A parte L diz
se o resultado vale também para detectores simples. Um resultado não substitui o outro.

**Por que 0,02 e não 0,03.** 0,02 é o que se ganha rotulando 30 itens em vez de 20, na curva "só os rótulos"
do A7 (+0,021). É, portanto, um ganho que vale 50% mais rotulagem. O critério é menor que o do A6 e do A7, e
isso facilita o suporte; por isso a decisão com 0,03 também é relatada (S5). Pelo §0.2, com 0,03 o desenho
teria poder baixo mesmo se o efeito observado no A7 fosse verdadeiro.

### 3.2 Expectativas (registradas para transparência; não decidem nada)

- **E1.** H10a e H10b suportadas na parte G, com efeito um pouco menor que o do A7 (0,020 a 0,028): o valor
  do A7 foi escolhido por ser bom e deve encolher.
- **E2.** Na parte L, ganho menor. Os detectores lineares transferem pior; o que usa o mesmo encoder do
  classificador local acrescenta menos informação.
- **E3.** H10c refutada ou inconclusiva: no A7 a diferença entre PoE e ERM na soma foi ≈0,014.
- **E4.** H11 sem previsão de sinal. O ajuste fino pode aproximar a representação da tarefa ou prendê-la às
  fontes de treino.
- **E5.** O ganho da soma sobre só os rótulos cai com k e some perto de k = 50.

### 3.3 Leituras pré-registradas (descritivas, IC 95%)

- **R1 — orçamento:** níveis e contrastes em cada k.
- **R2 — por modelo.** "Vale em todos os modelos" só se H10a e H10b tiverem direção positiva em cada um.
- **R3 — por fonte.**
- **R4 — ranqueamento:** os mesmos contrastes em AUROC.
- **R5 — risco de um sorteio:** com que frequência a soma perde para cada sinal, e para os dois.
- **R6 — representação interna (G):** ridge na representação − soma; representação do PoE − do ERM (só XLM-R
  e RoBERTaCrawlPT, porque o A5 não guardou a do ERM do BERTimbau).
- **R7 — ajuste fino continuado (G):** contra as outras receitas, nos mesmos sorteios e itens. O IC é o t
  sobre os 10 sorteios: não cobre a amostragem de itens nem a de sementes.
- **R8 — modelos opcionais (G),** se rodados por completo.

### 3.4 Controle negativo e sensibilidades

- **N1 — escore embaralhado.** Soma com o escore do PoE permutado − só os rótulos. **Não pode ser
  positiva.** Se for, a leitura da H10a fica suspensa até a causa ser explicada.
- **S1.** Retirada de uma fonte por vez. Se alguma mudar uma decisão, a conclusão é relatada como
  **dependente da fonte**.
- **S2.** Retirada de um modelo por vez, com a mesma regra (**dependente do modelo**).
- **S3.** Um sorteio por réplica (como no A6 e no A7).
- **S4.** Avaliação sem as quase-duplicatas dos rotulados.
- **S5.** Critério de 0,03.

## 4. Execução

1. **Parte L:** `python -m provbias a8-linear` (estágio `a8_linear` no DVC), uma vez, nesta máquina.
2. **Parte G, GPU:** notebooks do Kaggle e do Colab gerados por `kaggle/make_notebooks.py` a partir do
   commit congelado. Eles reconstroem o corpus, conferem o conteúdo com o congelado e rodam `a8-gpu`, que é
   retomável. As duas plataformas podem ser combinadas: cada tarefa registra o ambiente em que rodou.
3. **Parte G, análise:** `python -m provbias a8-analysis --src data/external/a8_gpu`, uma vez, **só com o
   núcleo completo**. Não há análise parcial.

O resultado da parte L pode ser visto antes de a GPU terminar. Ele não muda a parte G, que é congelada no
mesmo ato.

## 5. Verificações

- **V1.** Portão: estado congelado e hashes iguais. O código usado na GPU é o congelado (`bundle.json`), e
  os arquivos de cada tarefa conferem com o SHA-256 registrado.
- **V2.** Os sorteios pontuais de "só os rótulos", do detector ERM e da soma com ERM do BERTimbau são iguais
  aos gravados pelo A7 (|Δ| ≤ 10⁻⁹). Se falhar, a execução **para**.
- **V3.** O embedding congelado do BERTimbau feito na GPU difere do A1 em no máximo 10⁻². Se falhar, a
  análise **para**.
- **V4.** Ajustes degenerados são listados. Eles **permanecem** na análise.
- **V5.** Os rótulos usados no ajuste fino continuado são os do sorteio correspondente da análise.

## 6. Limitações conhecidas antes

- **Mesmas 5 fontes e mesmos itens da descoberta.** Uma confirmação diz que a soma funciona com outros
  detectores nessas fontes. Não garante o mesmo em uma fonte nova.
- As fontes são tratadas como fixas: o IC não cobre a escolha das fontes.
- Duas sementes por modelo dão uma estimativa imprecisa do ruído de semente.
- Os três encoders do núcleo têm tamanho parecido (base).
- Na parte L, o classificador local é o mesmo do A7; a novidade está só no detector.
- PoE escolhido no A5 nestes mesmos dados: a H10c pode ser otimista.
- Rótulos supostos corretos e sorteados ao acaso.
- O A8 mede desempenho na fonte nova, não "compreensão de veracidade".

**Regras de parada:** nenhuma exclusão por desempenho; nenhum modelo, peso, grade ou regra trocado depois
dos resultados. Uma tarefa da GPU que falhe por erro técnico é repetida com a mesma semente. Se um encoder
do núcleo não puder ser treinado, a parte G só é analisada depois de um desvio registrado (§7).

## 7. Desvios

| Data | Desvio | Motivo | Impacto |
|---|---|---|---|
| — | Nenhum desvio. | — | — |

## 8. Congelamento

Congelado pelo assistente de pesquisa (Claude) por delegação do discente (Kauan Divino Pouso Mariano,
mensagem de 29/12/2026: "vamos prosseguir para o proximo passo ideal já deixe rodando o que for necessário
aqui em CPU, e já faça notebooks tanto para o kaggle quanto para o colab [...] seja com outros testes,
outros modelos além do bertimbau"). O congelamento usa commits locais. A revisão formal da orientadora está
pendente. O commit e os hashes ficam em `preregistro_A8.yaml`.
