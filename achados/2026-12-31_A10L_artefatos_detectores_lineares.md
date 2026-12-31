# Achados — Adendo A10 (Estudo 3), parte L: efeito de cada artefato nos detectores lineares (2026-12-31)

- **Pré-registro:** [projeto/preregistro_A10.md](../projeto/preregistro_A10.md), congelado em `0624583` antes da
  execução. Um desvio (§7, commit `f805420`), registrado antes de ver qualquer efeito.
- **Execução:** `e3-tfidf`, `e3-bert` e `e3-analysis` confirmatórios, CPU.
- **Resultados:** `results/e3/l/`. Conferências feitas depois, sem poder de decisão: `results/a10_exploratory/`.
- **Status:** parte L concluída. A parte G (BERTimbau ajustado, GPU) tem desenho e critérios congelados e ainda não rodou.

**Em uma frase:** nenhum dos quatro artefatos, sozinho, explica a dependência da proveniência nos detectores lineares.
Cortar o comprimento derruba o desempenho, mas não mais que tirar a mesma quantidade de palavras sem igualar os tamanhos.

## Decisões (IC de 99,375%; média de 5 fontes e 2 detectores)

| Hipótese | Queda dentro da fonte | Redução da distância | Trocas | Queda além do placebo | Decisão |
|---|---|---|---|---|---|
| **H4a·L** comprimento | +0,088 [0,075; 0,101] | +0,039 [0,028; 0,050] | 33% | **−0,038 [−0,049; −0,026]** | **refutada** |
| **H4b·L** metatexto de checagem | −0,002 [−0,006; 0,002] | −0,004 [−0,008; 0,001] | 6% | — | **refutada** |
| **H4c·L** plataforma e veículo | +0,002 [−0,003; 0,006] | −0,010 [−0,016; −0,005] | 8% | — | **refutada** |
| **H4d·L** entidades e datas | +0,013 [0,006; 0,020] | +0,004 [−0,003; 0,012] | 11% | — | **refutada** |
| **H4 geral, parte L** | | | | | **refutada** |

O placebo do BERTimbau só roda quando a queda chega a 0,03 (§2.4); por isso falta a coluna do placebo nas três últimas.

**O que se pode escrever** (§3.1):

- **Comprimento:** tirar o traço custa desempenho, mas não mais que tirar texto.
- **Os outros três:** cada um, sozinho, pesa menos de 3 pontos.
- **No conjunto:** nestes detectores, a proveniência é difusa; não está concentrada nestes traços.

"Refutada" não quer dizer efeito nulo. A queda de `ent` é pequena e diferente de zero (p de Holm = 0,002).

**O placebo mudou a conclusão.** Pelos três critérios do pré-projeto, sem placebo, o comprimento cumpriria a H4. O
critério foi endurecido antes do congelamento, porque ruído puro também os cumpria (§0.2; ADR 0011).

## Leituras pré-registradas (IC 95%)

### Comprimento
- **O resultado do placebo depende do LLM4BR-300 só no tamanho, não na decisão.** Nessa fonte o placebo corta mais as
  falsas (limitação declarada no §6) e perde muito mais (−0,187). Sem ela, a queda além do placebo é **−0,001
  [−0,006; 0,004]**: igualar os tamanhos custa o mesmo que tirar a mesma quantidade de texto. H4a segue refutada sem
  qualquer uma das fontes (S1) e em cada detector (S2).
- **Dose (R7, TF-IDF):** com 12, 24 e 48 palavras a queda é 0,091, 0,061 e 0,032; a do placebo, 0,119, 0,067 e 0,035.
- **Fora da fonte, o tamanho atrapalha em duas fontes.** Entre textos de tamanho parecido, o AUROC sobe 0,05 a 0,06 no
  COVID19.BR e 0,04 a 0,06 no FakeWhatsApp.BR. Essa leitura já era conhecida antes do congelamento.

### Marcas de plataforma e veículo: sinal que se transfere
- Tirá-las quase não muda o desempenho dentro da fonte e **piora** fora dela: a distância aumenta 0,010.
- A piora fora vem do FakeWhatsApp.BR (0,033 [0,026; 0,039]) e, nas fontes novas (só TF-IDF), do WhaVax
  (0,115 [0,086; 0,142]) e do FakeTweet.Br (0,108 [0,049; 0,167]). O placebo ali fica perto de zero (−0,012 e −0,001).
- **Leitura:** em mensagens e redes sociais, parte dessas marcas ajuda a separar falsas de verdadeiras em mais de uma
  fonte. Removê-las sem critério não é boa mitigação.

### Entidades e datas: carregam a fonte, pesam pouco no veredito
- Sem elas, identificar a fonte fica mais difícil: queda de 0,060 [0,051; 0,071], contra 0,015 no placebo (R8).
- O efeito no veredito é bem menor: 0,013. No TF-IDF, passa do placebo por 0,008 [0,002; 0,014].

### Os quatro juntos
- A distância dentro − fora no texto original é 0,157. Os quatro juntos tiram 0,042 dela (27%), e o placebo do corte,
  sozinho, tira 0,050 (32%). A maior parte da distância continua, e a parte que some não é específica dos artefatos.
- **Fatorial (R6, TF-IDF):** quase toda a queda é do comprimento (0,086 de 0,098). Dentro da fonte não há interação
  clara (−0,007 [−0,020; 0,005]).

## Verificações

- **V2 (reprodução do E2 e do A1):** falhou na primeira rodada, por arredondamento ligado ao número de threads de BLAS;
  passou na segunda (diferença 0 no TF-IDF e < 10⁻¹⁵ no BERTimbau). As duas rodadas dão **as mesmas quatro decisões**, e
  as estimativas diferem em menos de 10⁻⁵ (`first_run`).
- **V3 (controle positivo):** passou. O atalho plantado é detectado: queda 0,059, redução da distância 0,071, 24% de
  trocas.
- **V4 (controle negativo): não passou** em 1 de 6 comparações. Dois sorteios do placebo de plataforma diferem em 0,006
  [0,001; 0,012].
  - *Causa provável:* o IC cobre a amostra de itens, não a variação de treinar em outro sorteio do placebo. O desvio
    entre sorteios vai de 0,001 a 0,003 (`placebo_draws`).
  - *Alcance:* o pré-registro só suspende refutações pelo controle positivo. H4b, H4c e H4d caem por critérios que não
    usam placebo, e o placebo do corte é determinístico, sem sorteio. **Nenhuma decisão muda.**
  - *Cuidado:* diferenças de poucos milésimos em relação a um placebo sorteado (como os 0,008 de `ent`) não devem ser
    tratadas como firmes.
- **Recálculo independente** com o scikit-learn, sem o código da análise: mesmos efeitos (`independent`).

## Expectativas

- **X1:** a queda bem acima de 0,03, confirmada. Superar o placebo no COVID19.BR, no FakeWhatsApp.BR e no LLM4BR-300,
  **não confirmada** (+0,006, +0,005 e −0,187; os dois primeiros compatíveis com zero).
- **X2** (H4b e H4c refutadas): confirmada.
- **X3** (entidades entre 0,01 e 0,03): confirmada (0,013).
- **X4** (soma longe de explicar a distância): confirmada. Os efeitos isolados somam 19% dela.

## Limites

- Vale para TF-IDF e BERTimbau congelado. O ajustado, que codifica mais a fonte (A3), é a pergunta da parte G.
- Efeito pequeno pode ser léxico incompleto. Os léxicos não foram mudados depois dos resultados.
- Caixa alta, pontuação interna e tema não foram neutralizados. A parte difusa pode estar neles.
- São 5 fontes fixas; o IC não cobre a escolha delas nem o conjunto de treino.

## Implicações

1. **Limpar o texto não resolve** nestes detectores: tirar traços superficiais conhecidos não os torna mais robustos.
2. Isso é coerente com o A5 e o A9: mitigação e rótulos locais agem sobre o conjunto do sinal, não sobre um traço.
3. **Método:** estudos que medem artefatos por remoção precisam de um placebo de mesma dose. Sem ele, este estudo teria
   atribuído ao comprimento um efeito que não é específico dele.
