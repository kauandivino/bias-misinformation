# Pré-projeto de pesquisa — Mestrado em Ciência da Computação

## Detectores de fake news aprendem veracidade ou proveniência?
### Diagnóstico, quantificação e mitigação do viés de proveniência em detectores de desinformação para o português

| | |
|---|---|
| **Discente** | Kauan Divino Pouso Mariano |
| **Instituição** | Instituto de Informática — Universidade Federal de Goiás (UFG) / AKCIT |
| **Linha** | Processamento de Linguagem Natural · Aprendizado de Máquina Confiável |
| **Versão** | 0.1 — documento interno de trabalho (norteador) |
| **Data** | 29/11/2026 |
| **Base referencial** | [Revisão de literatura: Viés de proveniência em detectores](../reports/Viés%20de%20proveniência%20em%20detectores.md) |
| **Base empírica** | FakenewsBR (Mariano et al., DSW 2026) — <https://github.com/AKCIT-FN/fakenews-data> |

> **Como usar este documento.** Ele é o norteador do mestrado. As seções 1–6 fixam *o que* se pergunta e *por quê*; as seções 7–10 fixam *como* se responde e *como se decide* se a resposta é sim ou não; as seções 11–15 tratam de produtos, riscos e cronograma. Quando uma decisão experimental mudar, atualize a seção correspondente e registre no [Registro de decisões](#17-registro-de-decisões-e-versões). Citações seguem a convenção de verificação da revisão: **[V]** verificado na fonte primária, **[M]** citado de memória (conferir), **[NV]** detalhe não verificado, **[P]** preprint.

---

## Sumário

1. [Resumo](#1-resumo)
2. [Contextualização e problema](#2-contextualização-e-problema)
3. [Pergunta central, subperguntas e hipóteses](#3-pergunta-central-subperguntas-e-hipóteses)
4. [Lacunas científicas atacadas](#4-lacunas-científicas-atacadas)
5. [Objetivos](#5-objetivos)
6. [Justificativa e relevância](#6-justificativa-e-relevância)
7. [Fundamentação teórica e definições operacionais](#7-fundamentação-teórica-e-definições-operacionais)
8. [Delimitação do escopo](#8-delimitação-do-escopo)
9. [Metodologia](#9-metodologia)
10. [Plano de análise estatística e variabilidade dos testes](#10-plano-de-análise-estatística-e-variabilidade-dos-testes)
11. [Resultados esperados e critérios de sucesso](#11-resultados-esperados-e-critérios-de-sucesso)
12. [Contribuições e produtos](#12-contribuições-e-produtos)
13. [Ameaças à validade](#13-ameaças-à-validade)
14. [Riscos e planos de contingência](#14-riscos-e-planos-de-contingência)
15. [Aspectos éticos, legais e de reprodutibilidade](#15-aspectos-éticos-legais-e-de-reprodutibilidade)
16. [Cronograma](#16-cronograma)
17. [Registro de decisões e versões](#17-registro-de-decisões-e-versões)
18. [Referências principais](#18-referências-principais)
19. [Apêndices](#19-apêndices)

---

## 1. Resumo

Detectores automáticos de fake news costumam reportar desempenhos entre 0,90 e 0,99 de F1 em benchmarks. A literatura internacional mostra, porém, que boa parte desse desempenho é **identificação da origem dos dados**, e não avaliação da veracidade: um RoBERTa treinado no NELA-GT cai de 96,94% para 80,36% de acurácia quando treino e teste não compartilham fontes, e mantém 95,04% mesmo com o mapeamento fonte→rótulo permutado aleatoriamente (Zhou et al., EACL 2021) [V]. Em português, modelos BERTimbau com 0,98–1,00 dentro do próprio corpus chegam a 0,35 de acurácia em transferência Fake.br→FakeRecogna, abaixo do acaso (Guedes et al., PROPOR 2026) [V]. Os corpora brasileiros têm artefatos de coleta documentados pelos próprios autores — comprimento, metatexto de checagem, concentração de fontes, gênero textual por plataforma — mas **nenhum estudo trata a proveniência como confundidor a ser medido, explicado e mitigado em um corpus multifonte e multiplataforma**.

Este projeto investiga **em que medida o desempenho de detectores de fake news em português decorre de sinais de proveniência** (dataset de origem, plataforma, veículo, pipeline de coleta e artefatos associados) **em vez de sinais relacionados à veracidade**, e se essa dependência pode ser reduzida sem eliminar sinal legítimo. Usando o FakenewsBR (51.205 instâncias, seis corpora, notícias web, WhatsApp e X/Twitter, com `dataset_name` e `source_type` preservados) como base e corpora externos como teste, o trabalho (i) mede a **identificabilidade** da proveniência a partir do texto; (ii) **decompõe** o desempenho de detectores em componente explicável por proveniência e componente residual, com protocolos de avaliação fora da distribuição e um teste de permutação intrafonte; (iii) identifica os **mecanismos** (quais artefatos carregam a proveniência) com intervenções controladas, sondagem e apagamento de conceito em representações; (iv) compara **famílias de modelos**, de modelos lineares a LLMs, incluindo controle de contaminação; e (v) avalia **métodos de mitigação** sob avaliação estritamente disjunta por fonte. As contribuições esperadas são um protocolo de avaliação consciente de proveniência para o português, métricas de dependência de proveniência, evidência mecanística sobre quais traços sustentam o atalho e um benchmark de mitigação.

**Palavras-chave:** detecção de desinformação; viés de proveniência; shortcut learning; generalização fora da distribuição; robustez; PLN em português; avaliação de modelos.

---

## 2. Contextualização e problema

### 2.1 O problema prático

A detecção automática de desinformação é apresentada como ferramenta de apoio a checadores, plataformas e pesquisadores. Para cumprir esse papel, um detector precisa funcionar sobre **conteúdo novo, de fontes novas, em períodos novos** — exatamente as condições que benchmarks com divisão aleatória não testam. Quando um modelo atinge 0,99 de F1 porque reconhece o estilo de redação do G1 ou o formato de uma mensagem encaminhada no WhatsApp, ele não está detectando desinformação; está detectando *de onde o texto veio*. Em implantação, esse modelo:

- falha em fontes não vistas (sites novos, novas plataformas, novos formatos);
- penaliza sistematicamente fontes legítimas pequenas ou com estilo não-mainstream (Bozarth & Budak, ICWSM 2020, encontraram falsos positivos significativamente maiores para sites confiáveis conservadores e de pouco tráfego) [V];
- é trivialmente contornável por um adversário que imite o estilo de veículos confiáveis (reescrita por LLM derruba o F1 em até 38%; Wu, Guo & Hooi, KDD 2024) [V].

### 2.2 O problema científico

O problema é uma instância de **shortcut learning** (Geirhos et al., 2020) [V]: regras de decisão que funcionam no benchmark e falham em condições mais exigentes. Ele é viabilizado pela **subespecificação** (D'Amour et al., JMLR 2022) [V]: muitos preditores têm desempenho i.i.d. equivalente, e a validação aleatória não distingue o que usa veracidade do que usa proveniência. Em desinformação, o atributo espúrio tem nome: **proveniência**. Quando as classes "falso" e "verdadeiro" são coletadas por processos diferentes (fakes de um site ou de agências de checagem; verdadeiras de grandes portais), qualquer traço do processo de coleta separa as classes.

A literatura separa dois mecanismos (ver revisão, seção "Dois mecanismos distintos"):

1. **Rótulo por fonte** — todos os itens de um veículo recebem o rótulo da reputação do veículo (NELA-GT, FakeNewsCorpus). A pureza de rótulo por fonte é 1,0 por construção.
2. **Classe por pipeline** — as duas classes vêm de pipelines de coleta distintos, e artefatos do pipeline (comprimento, metadados, metatexto de checagem, datas, gênero textual) as separam, mesmo com rótulos por item.

O FakenewsBR e praticamente todos os corpora brasileiros pertencem ao **segundo** tipo, com um agravante: cada corpus componente tem **gênero textual próprio** (artigo de portal, mensagem de WhatsApp, tweet, descrição de postagem) e **prior de rótulo próprio** (de ≈40% a ≈95% de falsas). Isso cria uma situação que a literatura em inglês não estudou diretamente: proveniência facilmente identificável pelo gênero, *combinada* com artefatos intrafonte já documentados.

### 2.3 Por que o FakenewsBR é o objeto certo

O FakenewsBR foi construído preservando proveniência (`dataset_name`, `source_type`, `source_description`, `rid`, `date_iso`) justamente para permitir avaliação cross-source — o próprio artigo recomenda "splits conscientes da fonte" e reconhece viés temático e heterogeneidade estilística, mas **não executa modelos**. Este mestrado é o passo natural seguinte: transformar a proveniência preservada em **variável experimental**.

| Fonte no FakenewsBR | Plataforma | Falsas / Verdadeiras | % falsas |
|---|---|---|---|
| Portuguese Fake News (Selau) | Web | 20.364 / 2.717 | 88,2% |
| Fake.br | Web | 7.180 / 7.179 | 50,0% |
| FakeWhatsApp-BR | WhatsApp | 3.055 / 3.328 | 47,9% |
| COVID-19.BR | WhatsApp | 1.723 / 2.554 | 40,3% |
| MuMiN-PT | X/Twitter | 2.680 / 126 | 95,5% |
| LLM4BR-300 | Notícias políticas / postagens | 148 / 151 | 49,5% |
| **Total** | | **35.150 / 16.055** | **68,65%** |

> **Pré-condição identificada na revisão.** As contagens de Fake.br (14.359 vs. 7.200 no original), MuMiN-PT (2.806 vs. 1.404), COVID-19.BR (4.277 vs. 2.043) e FakeWhatsApp-BR (6.383 vs. 5.284) divergem dos artigos originais; Fake.br e MuMiN-PT têm o dobro exato, sugerindo ingestão de duas versões (por exemplo, `full_texts` + `size_normalized_texts`). Isso é tratado como **Estudo 0** (auditoria) e é bloqueante para conclusões quantitativas.

> **Atualização pós-E0 (30/11/2026).** A auditoria ([achados/2026-11-30_E0_auditoria.md](../achados/2026-11-30_E0_auditoria.md)) explicou as divergências (ingestão das versões *raw* e processada do Hugging Face — ver F1) e corrigiu a tabela acima em dois pontos: (i) o "Portuguese Fake News" (Selau) **não é Web**: é um corpus de alegações checadas por agências brasileiras e portuguesas; (ii) o MuMiN-PT também são alegações de checadores (não tweets) e 84% dele está no Selau. O trabalho passa a usar o **corpus auditado** (39.927 instâncias; ADRs 0002–0005), e os grupos de LOPO passam a ser por **gênero textual**.

---

## 3. Pergunta central, subperguntas e hipóteses

### 3.1 Pergunta central de pesquisa

> **PC — Em que medida o desempenho de detectores de fake news treinados em corpora multifonte em português é explicado por sinais de proveniência — dataset de origem, plataforma, veículo e artefatos do pipeline de coleta — em vez de sinais associados à veracidade do conteúdo; quais traços textuais sustentam essa dependência; e ela pode ser reduzida sem eliminar o sinal legítimo de veracidade?**

A pergunta tem três partes deliberadamente separadas: **quanto** (quantificação), **por quê / por onde** (mecanismo) e **o que fazer** (mitigação). Cada parte pode ser respondida independentemente — um resultado negativo em mitigação não invalida a quantificação.

### 3.2 Subperguntas

| ID | Subpergunta | Natureza | Estudo |
|---|---|---|---|
| **SP1** | *Identificabilidade:* Quão recuperável é a proveniência (dataset, plataforma) a partir apenas do texto, e quanto disso persiste após normalizações de superfície? | Descritiva/diagnóstica | E1 |
| **SP2** | *Dependência:* Que fração do desempenho de detectores acima do baseline trivial é alcançável usando apenas informação de proveniência, e quanto o desempenho cai sob avaliação disjunta por fonte, plataforma, tempo e corpus externo? | Quantitativa | E2 |
| **SP3** | *Mecanismos:* Quais traços (comprimento, metatexto de checagem, marcadores de plataforma, boilerplate/datelines, entidades, marcadores temporais, tema) carregam a proveniência, e qual a contribuição causal de cada um para as decisões do detector? | Explicativa | E3 |
| **SP4** | *Representações:* As representações internas dos detectores codificam a proveniência de forma linearmente recuperável, e o uso dessa informação é causalmente relevante para a classificação de veracidade? | Explicativa | E4 |
| **SP5** | *Famílias de modelos:* Como a dependência de proveniência varia entre modelos lineares, encoders ajustados, LLMs ajustados e LLMs em zero/few-shot — e quanto da aparente robustez dos LLMs se deve a contaminação ou a vieses próprios? | Comparativa | E5 |
| **SP6** | *Mitigação:* Métodos de mitigação (normalização de entrada, reponderação, treino adversarial, Group DRO/JTT, product-of-experts, apagamento de conceito, aumento por reestilização) reduzem a dependência sob avaliação estritamente disjunta por fonte, e a que custo de desempenho in-distribution? | Intervencional | E6 |

### 3.3 Hipóteses

As hipóteses são formuladas para serem **refutáveis**. Os limiares abaixo são propostas iniciais; serão **congelados em pré-registro interno** (arquivo versionado no repositório) antes da execução dos estudos correspondentes, após o Estudo 0.

| ID | Hipótese | Critério de suporte (proposto) | Critério de refutação |
|---|---|---|---|
| **H1** | A proveniência é altamente identificável a partir do texto, inclusive entre corpora da mesma plataforma. | Classificador de `dataset_name` (6 classes, acaso ≈0,17) com macro-F1 ≥ 0,80 no texto normalizado; e ≥ 0,75 distinguindo Fake.br vs. Portuguese Fake News (ambos web). | Macro-F1 < 0,50 após normalização. |
| **H2** | Uma fração substancial do desempenho dos detectores é atingível só com proveniência. | Índice de atalho de proveniência (PSR, §7.4) ≥ 0,5 para encoders ajustados no split aleatório. | PSR < 0,2. |
| **H3** | O desempenho in-distribution superestima o desempenho fora da distribuição. | Queda de macro-F1 ≥ 15 p.p. de split aleatório para leave-one-dataset-out (média sobre corpora), com pelo menos um par de transferência abaixo do acaso em AUROC. | Queda < 5 p.p. com IC 95% incluindo zero. |
| **H4** | Artefatos de pipeline específicos (comprimento e metatexto de checagem, em particular) explicam parte mensurável da dependência. | Intervenção de normalização (no treino e no teste) reduz o desempenho in-distribution em ≥ 3 p.p. **e** reduz o gap ID–OOD; flip rate sob perturbação preservadora de conteúdo ≥ 10%. | Nenhum efeito significativo após correção de múltiplas comparações. |
| **H5** | As representações de encoders ajustados codificam linearmente a proveniência, e removê-la afeta mais o desempenho ID que o OOD. | Seletividade da sonda de fonte ≥ 0,3 em alguma camada; após LEACE condicional, queda ID > queda OOD (diferença significativa). | Seletividade ≈ 0 ou apagamento sem efeito diferencial. |
| **H6** | LLMs em zero-shot têm gap ID–OOD menor que encoders ajustados, mas não nulo, e exibem vieses próprios (preferência de rótulo, sensibilidade à plataforma declarada). | Gap do LLM < gap do encoder; e flip rate ≥ 10% sob troca contrafactual da plataforma/fonte declarada no prompt. | LLM sem sensibilidade à fonte declarada e gap equivalente ao do encoder. |
| **H7** | Nenhum método de mitigação elimina a dependência; os melhores reduzem o gap OOD com custo ID. | Ao menos um método reduz o gap médio LODO em ≥ 25% relativo; nenhum leva PSR a < 0,1. | Nenhum método supera ERM bem ajustado sob seleção de modelo sem acesso ao OOD. |

> **Nota sobre H7 e o DomainBed.** A literatura mostra que um ERM cuidadosamente ajustado empata com a maioria dos métodos de generalização de domínio (Gulrajani & Lopez-Paz, ICLR 2021) [M]. Portanto, refutar H7 é um resultado plausível e publicável — e o protocolo de seleção de modelos (§9.8) é desenhado para que esse resultado seja confiável.

---

## 4. Lacunas científicas atacadas

As lacunas abaixo derivam da revisão de literatura (seção "Lacunas na literatura") e são o núcleo da originalidade do trabalho. Cada uma é mapeada para o estudo que a ataca.

| ID | Lacuna | Evidência da lacuna | Como o projeto ataca | Estudo |
|---|---|---|---|---|
| **L1** | **Nenhum estudo em português mede a identificabilidade da proveniência** ("Name That Dataset" textual) entre corpora de desinformação. | O experimento existe em visão (Torralba & Efros 2011; Liu & He 2025) e em corpora de pré-treino (Mansour & Heckel, NeurIPS 2025) [V], mas não foi localizado para desinformação em nenhuma língua. | Classificadores de `dataset_name`/`source_type` sob condições de normalização crescentes. | E1 |
| **L2** | **Nenhum estudo em português reporta baseline só de proveniência ou avaliação leave-one-source/platform-out** em corpus heterogêneo (notícia + WhatsApp + X). | Testes existentes são notícia↔notícia (Guedes et al. 2026; Silva & Bianchi 2026) ou agregado→um conjunto (Mori et al., SBBD 2026). | Protocolo completo de splits (aleatório, agrupado, LODO, LOPO, temporal, externo) + baselines de proveniência + teste de permutação intrafonte. | E0, E2 |
| **L3** | **Não há medida padronizada de dependência de proveniência**; artigos relatam quedas brutas de forma inconsistente. | Revisão, seção "Splits fora da distribuição". | Definição e validação de métricas (PSR, gap relativo, AUROC intrafonte, flip rate, massa de atribuição em marcadores de proveniência). | E2, E3 |
| **L4** | **Os artefatos brasileiros foram nomeados isoladamente, nunca quantificados conjuntamente** como componentes da proveniência. | Comprimento (Fake.br, FakeWhatsApp, COVID19.BR), metatexto de checagem (LLM4BR-300, FakeRecogna), concentração de fontes (Baracho et al. 2025) — cada um em um artigo. | Desenho fatorial de intervenções por artefato, com estatística de associação (teste z de Gardner) e efeito causal no detector. | E3 |
| **L5** | **Explicações em detectores brasileiros são anedóticas** (casos LIME/IG com "UOL", "Lupa", políticos), sem medir a fração de atribuição sobre marcadores de proveniência nem validar a fidelidade do método. | Vicentini et al. (JBCS 2026) [V]; Bastings et al. (EMNLP 2022) [V] mostram que vários métodos de saliência falham em detectar atalhos plantados. | Validação de métodos de atribuição com atalhos plantados antes de usá-los; métrica de massa de atribuição em léxico de proveniência. | E3 |
| **L6** | **Sondagem com tarefas de controle e apagamento de conceito (INLP, LEACE) nunca foram aplicados à identidade de fonte em detectores de fake news.** | Revisão, seção "Sondagem e apagamento". | Sondas por camada com seletividade/MDL; LEACE condicional (anticausal, f(X) ⊥ S \| Y) e controle de direções aleatórias. | E4 |
| **L7** | **Na era dos LLMs, o português não tem**: auditoria de contaminação de benchmarks, teste contrafactual de fonte declarada para veracidade de notícias, nem ataque de reestilização contra BERTimbau. | Revisão, seção "Os LLMs trocam o atalho...". O resultado zero-shot 0,950 (Mori et al., SBBD 2026) não controla gênero/comprimento nem contaminação. | Comparação controlada de famílias; prompts contrafactuais; sondas de memorização; reestilização com validação humana. | E5 |
| **L8** | **Nenhum método de mitigação foi avaliado sob split estritamente disjunto por fonte** — nem em inglês (para rótulo por site), nem em português (onde só há edições de entrada). | Revisão, seção "Mitigação". | Benchmark de mitigação com seleção de modelo sem acesso ao OOD, em LODO/LOPO e corpora externos. | E6 |
| **L9** | **Conjuntos de validação contrafactuais/de contraste para veracidade em português não existem.** | Revisão: não há contrast set de veracidade de artigos validado por humanos. | Construção de um conjunto de contraste pequeno (CS-Prov) a partir de pares de mesmo tema/alegação entre fontes, com validação humana. | E0, E3 |

**Declaração de originalidade.** O trabalho não propõe um novo detector de estado da arte. Sua originalidade está em **transformar a proveniência em variável experimental medida, decomposta e intervencionada**, em uma língua e em uma composição de corpus (multiplataforma) que a literatura não cobriu, com instrumentos que a literatura geral validou mas não aplicou à desinformação.

---

## 5. Objetivos

### 5.1 Objetivo geral

Quantificar, explicar e mitigar a dependência de detectores de fake news em português em relação a sinais de proveniência, estabelecendo um protocolo de avaliação que distinga o aprendizado de veracidade do aprendizado da origem dos dados.

### 5.2 Objetivos específicos

| ID | Objetivo específico | Subpergunta | Entregável verificável |
|---|---|---|---|
| **OE0** | Auditar o FakenewsBR (contagens, duplicatas entre versões, vazamentos, documentação do Selau) e produzir uma versão auditada com splits de avaliação oficiais. | pré-condição | FakenewsBR v1.1 (ou "-audit"), relatório de auditoria, arquivo de splits |
| **OE1** | Medir a identificabilidade da proveniência a partir do texto sob condições crescentes de normalização. | SP1 | Tabela/curva de identificabilidade; matrizes de confusão entre fontes |
| **OE2** | Definir métricas de dependência de proveniência e medir, para várias famílias de modelos, o gap entre avaliação in-distribution e fora da distribuição. | SP2 | Especificação das métricas; resultados com IC 95% |
| **OE3** | Identificar e quantificar a contribuição de artefatos específicos para a dependência, com intervenções controladas e atribuições validadas. | SP3 | Ranking de artefatos por efeito; léxico de marcadores de proveniência |
| **OE4** | Verificar se as representações internas codificam a proveniência e se sua remoção altera a classificação de veracidade. | SP4 | Curvas de sondagem por camada; resultados de apagamento |
| **OE5** | Comparar a dependência entre famílias de modelos, incluindo LLMs, com controle de contaminação e de sensibilidade à fonte declarada. | SP5 | Tabela comparativa; resultados de prompts contrafactuais e de memorização |
| **OE6** | Avaliar métodos de mitigação sob protocolo estritamente disjunto por fonte, reportando o trade-off ID/OOD. | SP6 | Benchmark de mitigação; fronteira ID×OOD |
| **OE7** | Disponibilizar protocolo, código, splits e conjunto de contraste para reprodução e reuso pela comunidade. | transversal | Repositório público; documentação |

---

## 6. Justificativa e relevância

### 6.1 Relevância científica

- **Validade de construto dos benchmarks.** Se boa parte do F1 reportado em detecção de fake news em português é identificação de fonte, então a comparação entre modelos na literatura nacional mede outra coisa. Quantificar isso é condição para que resultados futuros sejam interpretáveis.
- **Ponte entre duas literaturas.** A literatura geral de shortcut learning (NLI, visão, imagem médica) desenvolveu instrumentos de diagnóstico maduros; a literatura de desinformação os usa pouco. O projeto faz a transferência metodológica de forma sistemática.
- **Caso estrutural diferente do canônico.** O caso estudado em inglês é o rótulo por site (NELA-GT). O FakenewsBR apresenta o caso de **classe por pipeline + gênero por plataforma**, com priors de rótulo heterogêneos. A revisão indica que, nele, o prior de fonte isolado rende pouco em acurácia (≈70,8% vs. 68,65% da regra "sempre falsa") mas muito em macro-F1 (≈0,62 vs. ≈0,41) [cálculo a conferir], e que o risco maior está nos artefatos intrafonte. Isso é uma hipótese nova a ser testada.

### 6.2 Relevância social

- O Brasil é um dos ambientes mais estudados e afetados por desinformação em mensageria (WhatsApp) e redes sociais, com ciclos eleitorais e crises sanitárias marcados por ela. Ferramentas que falham silenciosamente fora da distribuição de treino podem gerar falsa sensação de segurança.
- O viés de proveniência tem **efeitos de equidade**: detectores que aprendem "estilo mainstream = verdadeiro" penalizam veículos regionais, pequenos, comunitários ou com registro linguístico não padrão (evidência em inglês: Bozarth & Budak 2020) [V]. Em um país com a diversidade linguística e midiática do Brasil, isso é relevante.

### 6.3 Relevância tecnológica

- Checadores e plataformas que usam triagem automática precisam saber **em quais condições** um detector é confiável. Métricas de dependência de proveniência funcionam como instrumento de auditoria pré-implantação.
- O protocolo e o código são reutilizáveis para qualquer corpus com metadados de origem.

### 6.4 Relevância para o grupo e continuidade

- Continua diretamente o FakenewsBR (DSW 2026), que foi construído com essa finalidade (preservação de proveniência).
- Dialoga com trabalhos do mesmo ecossistema (UFG/AKCIT): Guedes et al. (PROPOR 2026), Mori et al. (WICS/SBBD 2026), Gôlo et al. (ENIAC 2024), Gomes (2025). **Diferenciação**: estes medem generalização entre corpora; este projeto mede e decompõe a **causa** (proveniência), com intervenção e mitigação.

---

## 7. Fundamentação teórica e definições operacionais

> A fundamentação completa, com todas as referências e status de verificação, está na [revisão de literatura](../reports/Viés%20de%20proveniência%20em%20detectores.md). Aqui ficam as definições que o projeto **operacionaliza**.

### 7.1 Cadeia conceitual

A revisão articula cinco conceitos em uma cadeia:

```
viés de dataset  →  correlação espúria  →  subespecificação  →  shortcut learning  →  falha fora da distribuição
(origem, na coleta)   (mecanismo)           (por que i.i.d.      (escolha do modelo)   (consequência)
                                             não detecta)
```

- **Shortcut learning** — regras de decisão que funcionam em benchmarks padrão mas falham em transferir para condições mais desafiadoras (Geirhos et al., 2020) [V].
- **Subespecificação** — o pipeline de treino retorna muitos preditores com desempenho i.i.d. equivalente e comportamento distinto fora dele (D'Amour et al., 2022) [V].
- **Competency problems** — em tarefas de compreensão complexa, toda correlação simples entre atributo isolado e rótulo é espúria (Gardner et al., EMNLP 2021) [V]. Se a veracidade é um competency problem, a identidade do publicador é espúria por definição.
- **Nuance causal** — nem todo traço correlacionado à fonte é espúrio: estilo sensacionalista pode ser indicador genuíno, embora insuficiente (Joshi et al., 2022; Eisenstein, 2022) [M]. O projeto, portanto, **quantifica o grau de dependência** em vez de exigir dependência zero.

### 7.2 Definição de proveniência neste trabalho

O termo "proveniência" tem sentido técnico em bancos de dados (*why/where provenance*, Buneman et al., 2001 — citado no próprio FakenewsBR). Aqui usamos uma noção relacionada, aplicada a aprendizado:

> **Proveniência** de uma instância é o conjunto de atributos do seu processo de **geração e coleta** que, em princípio, não determinam a veracidade do seu conteúdo: (a) o **dataset de origem** (`dataset_name`); (b) a **plataforma / gênero textual** (`source_type`: web, WhatsApp, X); (c) o **veículo ou emissor** (site, agência de checagem, grupo), quando recuperável; (d) a **janela temporal** de coleta; (e) os **procedimentos de coleta e pré-processamento** (raspagem, truncamento, sumarização, filtragem por palavra-chave).

> **Traços de proveniência** (artefatos) são propriedades observáveis do texto induzidas por esses atributos: comprimento, formatação, boilerplate, datelines, marcadores de plataforma (emojis, "encaminhada", hashtags, @menções, RT), metatexto de checagem ("é falso que", "#FAKE", "boato"), URLs, entidades e marcadores temporais característicos do período.

> **Viés de proveniência** de um detector é o grau em que suas predições dependem de traços de proveniência, condicionado ao conteúdo relevante para a veracidade.

### 7.3 Modelo causal assumido

Usamos um grafo causal simplificado para fixar o que significa "atalho" (enquadramento de Veitch et al., NeurIPS 2021, e Feder et al., TACL 2022) [M]:

```mermaid
graph LR
    S["S: proveniência<br/>(dataset, plataforma, veículo, período)"]
    Y["Y: veracidade"]
    C["C: conteúdo / alegação"]
    A["A: traços de proveniência<br/>(comprimento, formato, metatexto, ...)"]
    X["X: texto observado"]
    S -- "seleção na coleta" --> Y
    S --> A
    Y --> C
    C --> X
    A --> X
    S -.-> C
```

- O caminho **legítimo** é X ← C ← Y: o texto carrega a alegação, cuja veracidade é o alvo.
- O **atalho** é X ← A ← S → Y: o texto carrega traços da proveniência, e a proveniência está associada ao rótulo **por seleção na coleta**.
- A geração de desinformação é plausivelmente **anticausal** (o texto é escrito daquela forma porque é falso). Pela análise de Veitch et al. [M], a invariância desejada é então **condicional ao rótulo**: f(X) ⊥ S | Y. Isso orienta as escolhas de apagamento e regularização (E4, E6).
- O arco tracejado S ⇢ C representa que a proveniência também afeta o **tema** (COVID no COVID-19.BR, eleição de 2018 no FakeWhatsApp-BR). Tema é um confundidor intermediário: parte dele é legítima (desinformação se concentra em certos temas), parte é atalho. O projeto trata tema como **fator controlado**, não como atalho por definição.

### 7.4 Métricas operacionais de dependência

Notação: `M` = métrica principal (macro-F1 ou AUROC); `f` = detector; `b_triv` = baseline trivial (classe majoritária global); `b_prov` = melhor preditor que usa **apenas** informação de proveniência.

| Métrica | Definição | Interpretação |
|---|---|---|
| **Gap absoluto e relativo** | Δ = M_ID − M_OOD; Δ_rel = Δ / (M_ID − M_triv) | Quanto do desempenho acima do trivial se perde fora da distribuição. |
| **Robustez efetiva** | Resíduo de M_OOD em relação ao ajuste linear ID→OOD entre modelos (Taori et al., 2020; Miller et al., 2021) [M] | Separa "robusto de verdade" de "melhor ID, logo melhor OOD". |
| **PSR — índice de atalho de proveniência** | PSR = (M(b_prov) − M(b_triv)) / (M(f) − M(b_triv)), com b_prov estimado por (i) prior de rótulo por fonte, (ii) classificador só de traços superficiais, (iii) **modelo treinado com rótulos permutados intrafonte** (§9.4.3) | Fração do ganho do detector que é alcançável sem informação de veracidade. PSR→1: o detector não faz mais do que identificar a origem. |
| **AUROC intrafonte** | AUROC calculado separadamente dentro de cada fonte (e média ponderada) | Remove a contribuição do prior entre fontes; mede se o modelo ordena falsas acima de verdadeiras *dentro* de uma mesma origem. |
| **Flip rate sob intervenção** | Fração de predições que mudam quando um traço de proveniência é alterado com conteúdo mantido | Medida causal-local de dependência; 0 = invariância. |
| **Consistência entre plataformas** | Concordância de predição entre itens de mesma narrativa/alegação em fontes diferentes (clusters de quase-duplicatas e alegações com o mesmo `factcheck_url`) | Um detector de veracidade deve dar a mesma resposta à mesma alegação no WhatsApp e no X. |
| **Massa de atribuição em proveniência** | Fração da atribuição absoluta (método validado, §9.5.4) sobre tokens do léxico de marcadores de proveniência | Quanto da "justificativa" do modelo está em marcadores de origem. |
| **Seletividade de sonda** | Acurácia da sonda de fonte − acurácia em tarefa de controle (Hewitt & Liang, 2019) [M]; e MDL (Voita & Titov, 2020) [M] | Quanto a representação codifica proveniência além do que a sonda memorizaria. |
| **Pior grupo** | Desempenho mínimo sobre grupos (source_type × rótulo), onde definidos | Robustez de subgrupo; indefinido para fontes quase puras (MuMiN-PT) — reportado com essa ressalva. |
| **Calibração por fonte** | ECE por fonte, ID e OOD | Confiança desalinhada sob shift de fonte. |

**Métrica principal (para decisões de hipótese):** macro-F1 e AUROC. Acurácia é reportada mas não usada para decisão, por causa da variação de priors entre fontes. MCC e acurácia balanceada são secundárias.

---

## 8. Delimitação do escopo

### 8.1 Dentro do escopo

- **Língua:** português (majoritariamente brasileiro).
- **Modalidade:** texto. Mídias (imagem, vídeo, áudio) apenas na medida em que viram texto (título/descrição) no corpus.
- **Tarefa:** classificação binária fake/true no nível da instância, conforme o rótulo canônico do FakenewsBR.
- **Dados:** FakenewsBR (base de treino e avaliação interna); corpora externos **não incluídos** no FakenewsBR para teste fora da distribuição: FakeRecogna 2.0, FakeTrueBR, Fakepedia, Central de Fatos (subconjunto balanceável), BoatosBR (se disponível) — sujeitos a licença e disponibilidade (E0).
- **Modelos:** quatro famílias — (F1) lineares sobre TF-IDF/n-gramas e sobre atributos estilísticos; (F2) encoders ajustados (BERTimbau base/large; um multilíngue como controle); (F3) LLM aberto ajustado com LoRA; (F4) LLMs em zero/few-shot (abertos 7–9B e um modelo com foco em português; um modelo proprietário via API se houver orçamento).
- **Eixos de proveniência:** dataset, plataforma, período, veículo/emissor (quando recuperável), procedimentos de coleta.

### 8.2 Fora do escopo (explicitamente)

- **Construir um novo detector de estado da arte.** Modelos são instrumentos de medição.
- **Verificação de fatos com recuperação de evidência** (fact verification com retrieval). Mencionada como trabalho futuro; a tarefa aqui é a classificação de conteúdo isolado, como nos benchmarks avaliados.
- **Sinais sociais e de propagação** (grafos de compartilhamento, usuários).
- **Desinformação multimodal.**
- **Nova coleta em larga escala.** Exceção possível e limitada: um pequeno conjunto temporal recente para controle de contaminação de LLMs (E5), apenas se viável (ver Riscos).
- **Rotulagem nova em larga escala.** A anotação humana se restringe ao conjunto de contraste (centenas de itens) e à validação de reescritas.

### 8.3 Premissas

- Os rótulos originais dos corpora são aceitos como referência (com o ruído inerente reconhecido), exceto onde a auditoria (E0) indicar erro sistemático.
- O tema é tratado como fator a controlar, não como atalho por definição (§7.3).

---

## 9. Metodologia

### 9.1 Natureza e desenho da pesquisa

Pesquisa **quantitativa, experimental e diagnóstica**, com componente **intervencional** (manipulação controlada de entradas, representações e procedimentos de treino). O desenho é organizado em sete estudos (E0–E6) encadeados: cada estudo produz artefatos (splits, léxicos, modelos, métricas) consumidos pelos seguintes.

```mermaid
graph TD
    E0["E0 · Auditoria e protocolo<br/>(dados, splits, conjunto de contraste)"]
    E1["E1 · Identificabilidade<br/>(Name That Dataset textual)"]
    E2["E2 · Dependência<br/>(baselines, OOD, permutação, PSR)"]
    E3["E3 · Mecanismos<br/>(intervenções por artefato, atribuição)"]
    E4["E4 · Representações<br/>(sondagem, LEACE)"]
    E5["E5 · Famílias e LLMs<br/>(zero-shot, contaminação, fonte no prompt)"]
    E6["E6 · Mitigação<br/>(benchmark sob split disjunto)"]
    E0 --> E1 --> E2
    E0 --> E2
    E2 --> E3 --> E6
    E2 --> E4 --> E6
    E2 --> E5
    E3 --> E5
```

### 9.2 Variáveis do estudo

| Tipo | Variável | Níveis |
|---|---|---|
| **Independentes** | Família de modelo | F1 linear (TF-IDF+LR; estilo+LR), F2 encoder (BERTimbau base/large; mBERT/XLM-R), F3 LLM+LoRA, F4 LLM zero/few-shot |
| | Protocolo de split | aleatório estratificado; aleatório agrupado por quase-duplicata; LODO; LOPO; temporal; externo; intrafonte |
| | Condição de entrada | bruta (`text`); `text_no_url`; `text_clean`; normalizações por artefato (§9.5.2) |
| | Método de mitigação (E6) | ERM; normalização; reponderação; DANN; Group DRO; JTT; PoE/learned-mixin; LEACE; aumento por reestilização |
| **Dependentes** | Desempenho | macro-F1, AUROC (principais); acurácia balanceada, MCC, recall por classe |
| | Dependência | gap, Δ_rel, robustez efetiva, PSR, AUROC intrafonte, flip rate, consistência entre plataformas, massa de atribuição, seletividade, pior grupo, ECE |
| **Controladas** | Hiperparâmetros | grade fixa por família; seleção apenas em validação ID (§9.8) |
| | Sementes | 5 sementes por configuração |
| | Pré-processamento | pipeline único versionado; hashes SHA-256 (herdados do FakenewsBR) |
| | Tamanho de treino | controlado por subamostragem quando comparar fontes (curvas de aprendizado) |

### 9.3 Estudo 0 — Auditoria dos dados e protocolo de avaliação (OE0)

**Objetivo:** garantir que as conclusões quantitativas não sejam artefato do próprio corpus integrado, e fixar o protocolo de avaliação.

**Etapas:**

1. **Reconciliação de contagens.** Para cada corpus componente, comparar o FakenewsBR com o original (artigo e repositório). Hipóteses a testar: Fake.br ingerido em duas versões (`full_texts` + `size_normalized_texts`); MuMiN-PT duplicado entre versões (large/medium/small); COVID-19.BR e FakeWhatsApp-BR ingeridos sem os filtros pós-rotulagem ou de releases distintos. Usar `rid`, hash do texto normalizado e **contenção** (não só Jaccard), porque o texto truncado do Fake.br tem ≈1/6 do original e a detecção MinHash com Jaccard 0,70 pode não pegar o par completo/truncado.
2. **Detecção de duplicatas e quase-duplicatas entre corpora** (não apenas dentro de cada corpus): mesmas mensagens virais no FakeWhatsApp-BR e no COVID-19.BR; alegações do MuMiN-PT que reaparecem em outras fontes. Gerar **clusters de quase-duplicatas** (`cluster_id`).
3. **Documentação do Portuguese Fake News (Selau).** Inferir fontes por URLs, datelines e boilerplate; decidir entre manter (com documentação), manter apenas como análise separada, ou excluir das análises principais. A decisão é registrada.
4. **Inventário de artefatos por fonte.** Estatísticas descritivas: distribuição de comprimento por fonte×rótulo; presença de URLs, emojis, hashtags, menções, "encaminhada", datelines, termos de checagem; distribuição temporal por fonte×rótulo.
5. **Definição dos splits oficiais** (todos agrupados por `cluster_id` para impedir vazamento de quase-duplicatas):

| Split | Construção | Pergunta que responde |
|---|---|---|
| **R** — aleatório estratificado | Estratificado por rótulo; sem agrupamento | Baseline "como a literatura faz" (inflado) |
| **RG** — aleatório agrupado | Estratificado por fonte×rótulo; agrupado por cluster | Efeito do vazamento por quase-duplicatas (R − RG) |
| **LODO** — leave-one-dataset-out | Treina em 5 corpora, testa no 6º (6 dobras) | Generalização para dataset novo |
| **LOPO** — leave-one-platform-out | Treina em duas plataformas, testa na terceira (3 dobras) | Generalização para plataforma nova |
| **WP** — within-platform cross-dataset | Web: Fake.br ↔ Portuguese Fake News; WhatsApp: FakeWhatsApp-BR ↔ COVID-19.BR | Proveniência de pipeline com gênero fixo |
| **T** — temporal | Treino ≤ ano de corte, teste > corte, apenas itens com `date_iso` | Envelhecimento / viés temporal |
| **EXT** — externo | Treina no FakenewsBR inteiro, testa em corpora externos | Generalização para coleta independente |
| **IF** — intrafonte | Treino e teste dentro de uma única fonte | Teto de desempenho "do pipeline" |

> LODO com MuMiN-PT como teste (126 verdadeiras) e LLM4BR-300 como teste (299 itens) tem baixa potência para a classe minoritária. Essas dobras são reportadas com IC por bootstrap e **recall por classe**, e analisadas à parte na agregação.

6. **Conjunto de contraste CS-Prov** (≈300–500 itens, construído e validado por humanos):
   - **Pares de mesmo tema com rótulos opostos:** o Fake.br já pareia cada falsa com uma verdadeira de tema similar — usar pares com tema validado.
   - **Pares de mesma alegação em plataformas diferentes:** clusters de quase-duplicatas e itens com o mesmo `factcheck_url` em fontes distintas.
   - **Reescritas de transferência de estilo de plataforma** (ex.: notícia em formato de mensagem de WhatsApp e vice-versa), geradas com auxílio de LLM e **validadas por dois anotadores** quanto à preservação do conteúdo e da veracidade (concordância por κ de Cohen; itens com divergência descartados).
7. **Pré-registro interno**: congelar hipóteses, limiares, splits e métricas principais em `projeto/preregistro.md` antes de E2.

**Saídas:** FakenewsBR auditado (v1.1), relatório de auditoria, arquivo de splits, CS-Prov, pré-registro.

### 9.4 Estudo 1 — Identificabilidade da proveniência (SP1, H1)

**Pergunta:** a partir apenas do texto, um classificador consegue dizer de qual corpus/plataforma veio a instância?

**Desenho:**

- **Alvos:** `dataset_name` (6 classes); `source_type` (3 classes); pares within-platform (Fake.br vs. Portuguese Fake News; FakeWhatsApp-BR vs. COVID-19.BR).
- **Condições de entrada, em escada de normalização:**
  1. texto bruto;
  2. sem URLs;
  3. `text_clean` (minúsculas, sem caracteres especiais);
  4. + remoção de marcadores de plataforma e boilerplate;
  5. + truncamento a comprimento comum (por exemplo, 64 tokens) ou amostragem pareada por comprimento;
  6. + mascaramento de entidades nomeadas e datas.
- **Controle de rótulo:** o experimento é repetido **dentro de cada rótulo** (identificar fonte só entre falsas; só entre verdadeiras), para separar identificação de fonte de identificação de veracidade.
- **Controle de tema:** repetir com amostragem pareada por tópico (tópicos via BERTopic ou clusterização de embeddings), para separar fonte de tema.
- **Modelos:** TF-IDF+LR (interpretável), BERTimbau ajustado, sonda linear sobre embeddings congelados.

**Saídas:** curva "identificabilidade × nível de normalização"; matrizes de confusão; termos mais discriminativos por fonte (que alimentam o léxico de marcadores de E3).

**Leitura esperada:** se a identificabilidade continua alta mesmo no nível 6, a proveniência está no estilo e na estrutura, não em tokens isoláveis — como Bozarth & Budak (2020) [V] e Mansour & Heckel (2025) [V] sugerem.

### 9.5 Estudo 2 — Dependência do desempenho em relação à proveniência (SP2, H2, H3)

#### 9.5.1 Baselines de proveniência

| Baseline | Descrição |
|---|---|
| **B0** Trivial | Classe majoritária global ("sempre falsa") |
| **B1** Prior por fonte | Prevê o rótulo majoritário da fonte (usa `dataset_name` como oráculo) — teto de "proveniência declarada" |
| **B2** Fonte prevista | Usa a fonte *prevista pelo classificador de E1* e então o prior — proveniência inferida do texto |
| **B3** Superficial | LR sobre atributos não-semânticos: comprimento, proporção de maiúsculas, pontuação, emojis, URLs, hashtags, menções, dígitos |
| **B4** Permutação intrafonte | Ver 9.5.3 |

#### 9.5.2 Matriz de avaliação

Todas as famílias de modelo (F1–F3; F4 em E5) em todos os splits (R, RG, LODO, LOPO, WP, T, EXT, IF), com 5 sementes. Métricas da §7.4.

**Análises:**

- **R − RG:** inflação por vazamento de quase-duplicatas.
- **RG − LODO / LOPO / EXT:** gap de generalização por tipo de shift; matriz de transferência dataset×dataset (treino em um, teste em cada outro), procurando **assimetrias** e pares **abaixo do acaso** (pistas invertidas, como em Guedes et al. 2026 e Haroon 2026).
- **AUROC global vs. intrafonte:** quanto do AUROC global vem de ordenar fontes, e não instâncias.
- **Curvas de aprendizado por fonte:** se o desempenho satura muito cedo em uma fonte, a tarefa ali é fácil demais (sinal de atalho).

#### 9.5.3 Teste de permutação intrafonte (contribuição metodológica central)

Adaptação do probe de rótulos permutados de Zhou et al. (2021) [V] para corpora com rótulo por instância:

1. No conjunto de **treino**, permutar aleatoriamente os rótulos **dentro de cada fonte**. Isso **preserva P(Y | S)** (o prior de cada fonte) e **destrói P(Y | conteúdo, S)** (qualquer relação entre conteúdo e veracidade dentro da fonte).
2. Treinar o detector nesses rótulos e avaliar no teste **com rótulos verdadeiros**.
3. O desempenho resultante é uma estimativa do que o modelo consegue **usando apenas proveniência** (inclusive a proveniência inferida do texto). Entra no PSR como b_prov.
4. **Variante estratificada por artefato:** permutar dentro de fonte × faixa de comprimento, para isolar também o comprimento.
5. Repetir com 10 permutações para obter distribuição nula.

> Leitura: no split aleatório, se o modelo com rótulos permutados intrafonte atinge, por exemplo, macro-F1 de 0,60 e o modelo real 0,95, com B0 = 0,41, então PSR ≈ (0,60 − 0,41)/(0,95 − 0,41) ≈ 0,35. Isso mostra que 35% do ganho é atingível sem nenhuma relação conteúdo-veracidade. A diferença restante **não é automaticamente "veracidade"** — pode ser artefato intrafonte (comprimento, metatexto), que é o que E3 decompõe.

### 9.6 Estudo 3 — Mecanismos: quais traços carregam a proveniência (SP3, H4)

#### 9.6.1 Inventário de artefatos candidatos

| Artefato | Evidência prévia | Operacionalização |
|---|---|---|
| **Comprimento** | Fake.br (216 vs. 1.268 tokens), FakeWhatsApp-BR, COVID19.BR, FakeRecogna [V] | Truncamento comum; amostragem pareada por comprimento; sumarização simétrica |
| **Metatexto de checagem** | LLM4BR-300 e FakeRecogna (refutação no subtítulo) [V] | Léxico + classificador de "enquadramento de desmentido"; remoção/mascaramento |
| **Linguagem de desmentido nas verdadeiras** | Fake.br: verdadeiras que negam a falsa pareada [V] | Detecção com o mesmo classificador; análise dos pares |
| **Marcadores de plataforma** | gênero textual por fonte | Emojis, "encaminhada", hashtags, @, RT, quebras de linha, caixa alta; normalização |
| **Boilerplate / datelines / nomes de veículo** | ISOT "(Reuters)"; Bozarth & Budak ("Mr.") [V]; "UOL", "Lupa" em Vicentini et al. [V] | Léxico de veículos e agências; regex de datelines; mascaramento |
| **URLs e domínios** | `extracted_urls` | Remoção vs. substituição por token de domínio |
| **Entidades / políticos** | Viés de entidade (ENDEF) [V]; "political view drift" (Vicentini et al.) [V] | Mascaramento por tipo (PER, ORG, LOC) |
| **Marcadores temporais** | Viés temporal (Horne et al.; Mu et al.) [V] | Mascaramento de datas, anos, eventos datados |
| **Tema** | Viés temático reconhecido no FakenewsBR | Pareamento por tópico (controle, não remoção) |

#### 9.6.2 Associação estatística

- Para cada token/atributo: teste z de *competency problems* (Gardner et al., 2021) [M] de p̂(y | atributo) contra o prior, **por fonte e global**, com correção de Bonferroni; PMI token-rótulo e token-fonte.
- Resultado: lista de atributos com associação significativa ao rótulo **e** à fonte — candidatos a atalho.

#### 9.6.3 Intervenções controladas (desenho fatorial)

Para cada artefato *a*, um desenho 2 × 2:

| | Teste original | Teste com *a* neutralizado |
|---|---|---|
| **Treino original** | referência | **sensibilidade** do modelo a *a* (flip rate, queda de desempenho) |
| **Treino com *a* neutralizado** | o modelo aprendeu algo além de *a*? | desempenho sem *a* disponível |

- Executado primeiro artefato a artefato, depois de forma **cumulativa** (na ordem da magnitude de efeito), para estimar a contribuição marginal de cada um.
- Avaliado em RG (ID) e LODO/EXT (OOD): a hipótese H4 prevê queda ID **e** redução do gap.

#### 9.6.4 Atribuição de features — com validação prévia

1. **Validação do método:** antes de usar qualquer método de atribuição, plantar atalhos sintéticos conhecidos (por exemplo, um token inserido em 100% das falsas de uma fonte) e verificar quais métodos (Gradient L2, Gradient×Input, Integrated Gradients, LIME, SHAP) recuperam o atalho, seguindo o protocolo de Bastings et al. (EMNLP 2022) [V].
2. **Aplicação:** com o método validado, calcular a **massa de atribuição em marcadores de proveniência** (léxico construído em E1 e 9.6.1) por fonte, rótulo e split.
3. **Fidelidade:** compreensividade e suficiência (DeYoung et al., ACL 2020) [M].

#### 9.6.5 Testes de invariância (estilo CheckList)

Sobre o CS-Prov e sobre perturbações automáticas: remover nome de veículo; trocar dateline; converter formato de notícia para mensagem e vice-versa; inserir/remover "encaminhada"; truncar. Métrica: **flip rate** e variação de probabilidade. Consistência entre plataformas sobre os pares de mesma alegação.

### 9.7 Estudo 4 — Proveniência nas representações (SP4, H5)

1. **Sondagem por camada** (BERTimbau ajustado e não ajustado): sondas lineares e MLP pequenas para `dataset_name` e `source_type`, com **tarefas de controle** (seletividade, Hewitt & Liang 2019) e **MDL** (Voita & Titov 2020) [M]. Comparar o modelo pré-treinado com o ajustado: o ajuste para veracidade **aumenta** a codificação de proveniência?
2. **Apagamento de conceito:**
   - **LEACE** (Belrose et al., NeurIPS 2023) [M] aplicado à fonte, em versão **condicional ao rótulo** (apagar S dentro de cada Y, coerente com f(X) ⊥ S | Y, §7.3), na camada de representação usada pelo classificador.
   - **INLP / amnesic probing** (Ravfogel et al. 2020; Elazar et al. 2021) [M] como alternativa iterativa.
   - **Controle:** apagar direções aleatórias de mesmo posto.
3. **Medidas:** desempenho de veracidade ID e OOD antes e depois do apagamento; recuperabilidade residual da fonte por sonda **não linear** pós-apagamento (alerta de Elazar & Goldberg 2018 [M]: a informação pode continuar recuperável).
4. **Cuidado interpretativo** (Kumar et al., NeurIPS 2022 [M]): como fonte e rótulo são correlacionados, o apagamento pode remover sinal legítimo. Mitigação: apagamento condicional + comparação com o efeito de apagamento no CS-Prov, onde a veracidade varia com a fonte fixa.

### 9.8 Protocolo de treino e seleção de modelos (transversal)

- **Seleção de hiperparâmetros e early stopping exclusivamente em validação ID** (fatia agrupada do treino). O desempenho OOD nunca é usado para escolher configuração — condição para que o gap seja interpretável (Gulrajani & Lopez-Paz 2021) [M].
- **Oráculo como referência:** reportar também o resultado com seleção no OOD, rotulado explicitamente como "oráculo" (teto otimista), nunca como resultado principal.
- **Grades de hiperparâmetros fixas por família**, documentadas no pré-registro.
- **Desbalanceamento:** perda ponderada por classe como padrão; sem reamostragem por fonte, exceto quando ela é o método avaliado (E6).
- **Mesma semente → mesma partição de validação** em todos os métodos comparados.

### 9.9 Estudo 5 — Famílias de modelos e LLMs (SP5, H6)

1. **Comparação controlada:** F1 (linear), F2 (encoder), F3 (LLM + LoRA), F4 (LLM zero/few-shot) na mesma matriz de splits, com as mesmas métricas de dependência; ajuste linear ID→OOD entre todos os modelos para robustez efetiva.
2. **LLMs zero/few-shot:**
   - Prompts padronizados (instrução + saída restrita a rótulo), com **3 variações de prompt** para medir sensibilidade; few-shot com exemplos (a) da mesma fonte e (b) de outras fontes.
   - Registro de **saídas inválidas** e de **viés de rótulo** (taxa de "falso" em itens verdadeiros por fonte).
   - **Prompts contrafactuais de proveniência:** o mesmo texto apresentado como "mensagem encaminhada em grupo de WhatsApp", "publicado no portal G1", "tweet" ou sem contexto. Mede-se o **flip rate por fonte declarada** — adaptação de Germani & Spitale (2025) [P] para veracidade de notícias.
3. **Contaminação:**
   - Sondas de memorização: completar continuação de textos do corpus; perplexidade relativa / Min-K% sobre textos do corpus versus paráfrases de mesmo conteúdo.
   - Comparação com subconjunto **pós-corte de conhecimento** — viável apenas se houver um pequeno conjunto recente (ver Riscos). Alternativa: usar o CS-Prov (textos reescritos, não presentes na web) como controle de contaminação.
4. **Ataque de reestilização (estilo SheepDog):** reescrever falsas no estilo de portal e verdadeiras no estilo de mensagem de WhatsApp com LLM; subamostra validada por humanos quanto à preservação de conteúdo. Mede-se a queda de desempenho por família.

### 9.10 Estudo 6 — Mitigação sob avaliação disjunta por fonte (SP6, H7)

| Método | Classe | Conhece a fonte? | Referência |
|---|---|---|---|
| ERM ajustado | baseline | — | — |
| Normalização de entrada (artefatos de E3) | edição de dados | não | prática brasileira atual |
| Reponderação por fonte × rótulo | dados | sim | — |
| DANN / reversão de gradiente contra a fonte (condicional ao rótulo) | adversarial | sim | Ganin et al. 2016 [NV] |
| Group DRO (grupos = source_type × rótulo, onde definidos) | robustez de grupo | sim | Sagawa et al. 2020 [V] |
| JTT | robustez de grupo sem rótulo de grupo | não | Liu et al. 2021 [V] |
| Product-of-experts / learned-mixin com modelo de viés = B2/B3/B4 | debiasing com modelo de viés | indiretamente | Clark et al. 2019 [V] |
| LEACE condicional (pós-hoc) | apagamento de conceito | sim | Belrose et al. 2023 [M] |
| Aumento por reestilização entre plataformas | aumento de dados | não | Wu et al. 2024 [V] |

- **Avaliação:** LODO, LOPO, EXT e CS-Prov; métricas de desempenho **e** de dependência (PSR, flip rate, AUROC intrafonte, consistência entre plataformas).
- **Fronteira ID × OOD:** cada método é um ponto no plano (M_ID, M_OOD); reporta-se a fronteira de Pareto. Uma queda ID após debiasing é interpretada, à luz de Utama et al. (2020), como evidência de que o benchmark recompensava o atalho — não como falha do método.
- **Seleção sem acesso ao OOD** (§9.8). Métodos que precisam de grupos na validação usam apenas grupos das fontes de treino.

### 9.11 Infraestrutura e recursos

- **Hardware:** GPUs do AKCIT/UFG. Estimativa preliminar: E2+E3+E6 com BERTimbau-base ≈ 300–500 execuções de 10–30 min (≈100–200 GPU-h); BERTimbau-large e LoRA em LLM 7–9B elevam para ≈400–600 GPU-h; inferência zero-shot sobre ≈51k itens × prompts × modelos ≈ 50–150 GPU-h. A estimativa será refeita após E0.
- **Software:** Python; PyTorch; Hugging Face Transformers/PEFT; scikit-learn; bibliotecas de concept erasure (implementação de LEACE); Captum ou equivalente para atribuição; rastreamento de experimentos (MLflow ou Weights & Biases); pipeline do FakenewsBR (CLI `fakenews-br-data`).
- **Anotação humana:** 2 anotadores para o CS-Prov e para a validação de reescritas (≈20–40 horas no total).
- **API de LLM proprietário:** opcional, condicionada a orçamento.

---

## 10. Plano de análise estatística e variabilidade dos testes

### 10.1 Fontes de variabilidade controladas

| Fonte de variabilidade | Como é tratada |
|---|---|
| Semente de inicialização / ordem de dados | 5 sementes por configuração; média ± desvio padrão |
| Partição treino/teste | Múltiplas dobras (LODO: 6; LOPO: 3; RG: 5 repetições agrupadas) |
| Amostra de teste | Bootstrap estratificado por fonte × rótulo (1.000 reamostragens) → IC 95% |
| Prompt (LLMs) | 3 variações de prompt; reportar média e amplitude |
| Permutação (B4) | 10 permutações → distribuição nula |
| Hiperparâmetros | Grade fixa; seleção só em validação ID |
| Tamanho da fonte | Curvas de aprendizado; subamostragem para comparar fontes em igualdade |
| Classe minoritária pequena | Recall por classe e IC por bootstrap; análise separada para MuMiN-PT e LLM4BR-300 |

### 10.2 Testes de hipótese

- **Comparação de condições sobre as mesmas instâncias** (por exemplo, treino original vs. normalizado): McNemar para predições; teste de permutação pareado para macro-F1/AUROC; DeLong para AUROC quando aplicável.
- **Comparação entre sementes/dobras:** Wilcoxon signed-rank pareado por semente×dobra.
- **Múltiplas comparações:** Holm-Bonferroni dentro de cada família de testes (por estudo).
- **Tamanho de efeito:** sempre reportado (diferença em p.p. com IC; δ de Cliff para distribuições sobre sementes). Decisões de hipótese consideram **significância e magnitude** — um efeito significativo menor que 1 p.p. não suporta H4.
- **Robustez efetiva:** regressão linear ID→OOD entre modelos (transformação probit, como em Miller et al. 2021 [M]); resíduos com IC.
- **Concordância de anotação:** κ de Cohen; limiar mínimo de 0,6 para usar o CS-Prov como está; abaixo disso, revisar as diretrizes.

### 10.3 Relato

- Todas as tabelas com IC 95%.
- Para cada split OOD: resultado por dobra **e** agregado (média macro sobre dobras, para não deixar que o Portuguese Fake News, com 45% do corpus, domine).
- Resultados negativos são relatados com a mesma ênfase (o pré-registro garante isso).

---

## 11. Resultados esperados e critérios de sucesso

### 11.1 Resultados esperados por estudo

| Estudo | Resultado esperado (hipótese de trabalho) | Se o resultado for o oposto... |
|---|---|---|
| **E0** | Confirmação de duplicação de versões em ao menos um corpus; FakenewsBR auditado com contagens reconciliadas. | Contagens explicadas por releases distintos → documentar e seguir. |
| **E1** | Identificabilidade alta (macro-F1 ≥ 0,8) mesmo com normalização; alta também dentro de cada rótulo e de cada plataforma. | Identificabilidade baixa após normalização → a proveniência está em tokens isoláveis; mitigação por edição de entrada deve bastar (resultado útil e mais simples). |
| **E2** | Inflação R − RG mensurável; gap RG→LODO ≥ 15 p.p.; transferências assimétricas e algumas abaixo do acaso; PSR ≥ 0,5 em F1/F2; AUROC intrafonte bem menor que o global. | Gap pequeno → o FakenewsBR permite aprendizado mais generalizável do que se supunha; investigar por que o caso difere do NELA-GT. |
| **E3** | Comprimento e metatexto de checagem como maiores contribuintes; marcadores de plataforma relevantes para LOPO; entidades relevantes para T. | Nenhum artefato isolado relevante → a proveniência é difusa (estilo); reforça E4 e métodos de representação. |
| **E4** | Proveniência linearmente codificada com seletividade alta; ajuste para veracidade aumenta essa codificação; LEACE condicional reduz mais o ID que o OOD. | Apagamento não altera o desempenho → o modelo codifica, mas não usa, a fonte (distinção importante entre codificação e uso). |
| **E5** | LLMs zero-shot com gap menor e PSR menor, mas com viés de rótulo por plataforma e flip rate não trivial sob fonte declarada; sinais de memorização em corpora antigos/indexados. | LLMs invariantes à fonte declarada → evidência a favor de LLMs como detectores menos dependentes de proveniência. |
| **E6** | Métodos conscientes de fonte (DANN condicional, Group DRO, PoE) reduzem o gap parcialmente, com custo ID; nenhum zera PSR. | Nenhum supera ERM → resultado alinhado ao DomainBed; publicável como benchmark negativo. |

### 11.2 Critérios de sucesso do mestrado

O mestrado é bem-sucedido se, **independentemente do sinal dos resultados**:

1. o protocolo de avaliação (splits, baselines, permutação intrafonte, métricas) estiver definido, implementado e publicado;
2. a pergunta central for respondida quantitativamente para pelo menos duas famílias de modelos (F1 e F2), com IC e testes;
3. pelo menos três artefatos tiverem seu efeito causal estimado (E3);
4. pelo menos um artigo for submetido a um veículo revisado por pares.

E4, E5 e E6 completos são o cenário pleno. Ordem de corte em caso de restrição de tempo: ver §14.

---

## 12. Contribuições e produtos

### 12.1 Contribuições científicas

1. **Primeira quantificação sistemática do viés de proveniência em detectores de fake news para o português**, em corpus multiplataforma.
2. **Teste de permutação intrafonte e índice PSR** — adaptação do probe de Zhou et al. (2021) para corpora com rótulo por instância e priors heterogêneos.
3. **Decomposição mecanística** da dependência em artefatos de pipeline, com intervenções fatoriais e atribuições validadas.
4. **Primeira aplicação de sondagem com controle e de apagamento de conceito (LEACE condicional) à identidade de fonte** em detectores de desinformação.
5. **Benchmark de mitigação sob avaliação estritamente disjunta por fonte.**
6. **Evidência sobre LLMs** em português: sensibilidade à fonte declarada, viés de rótulo e contaminação.

### 12.2 Produtos

| Produto | Descrição |
|---|---|
| **FakenewsBR v1.1 (auditado)** | Contagens reconciliadas, `cluster_id` de quase-duplicatas, documentação do Selau |
| **Splits oficiais** | R, RG, LODO, LOPO, WP, T, EXT, IF — versionados com hash |
| **CS-Prov** | Conjunto de contraste com validação humana |
| **Biblioteca de avaliação** | Métricas de dependência (PSR, AUROC intrafonte, flip rate, consistência, massa de atribuição), baselines e permutação |
| **Léxico de marcadores de proveniência** | Veículos, agências, marcadores de plataforma e de checagem em português |
| **Artigos** | Ver 12.3 |
| **Dissertação** | Documento final |

### 12.3 Plano de publicações (indicativo)

| Artigo | Conteúdo | Veículos candidatos |
|---|---|---|
| **A1** | E0 + E1 + E2: "Name that source" + dependência + protocolo | PROPOR, STIL, BRACIS (ou workshop de dados da SBC para a auditoria) |
| **A2** | E3 + E4: mecanismos e representações | ACL/EMNLP Findings, workshops (FEVER, Insights from Negative Results), JBCS |
| **A3** | E5 + E6: LLMs e mitigação | ACL/EMNLP/NAACL Findings, Information Processing & Management, JBCS |

---

## 13. Ameaças à validade

| Tipo | Ameaça | Mitigação |
|---|---|---|
| **Construto** | "Veracidade" no rótulo pode ela mesma ser proxy de fonte (rótulo herdado de quem coletou). | Usar CS-Prov e consistência entre plataformas como medidas que não dependem do rótulo da fonte; discutir explicitamente. |
| **Construto** | Remover um artefato pode remover também sinal legítimo (estilo sensacionalista é parcialmente legítimo). | Enquadramento causal (§7.3): quantificar dependência, não exigir zero; análise no CS-Prov, onde a veracidade varia com a fonte fixa. |
| **Construto** | Reescritas por LLM podem alterar o conteúdo. | Validação humana com κ; descarte de itens divergentes. |
| **Interna** | Vazamento por quase-duplicatas entre treino e teste. | Splits agrupados por `cluster_id`; R − RG como medida explícita. |
| **Interna** | Seleção de hiperparâmetros contaminada pelo OOD. | Seleção só em validação ID; oráculo apenas como referência rotulada. |
| **Interna** | Confundimento de fonte com tema e tempo. | Controles de tema (pareamento por tópico) e de tempo (T e mascaramento de datas). |
| **Interna** | Atribuições infiéis. | Validação com atalhos plantados; compreensividade e suficiência. |
| **Externa** | Resultados específicos do FakenewsBR. | Teste em corpora externos (EXT); comparar com achados do NELA-GT na discussão. |
| **Externa** | Corpora de 2005–2022; LLMs recentes. | Discutir; conjunto recente opcional; CS-Prov como controle. |
| **Conclusão** | Baixa potência em fontes pequenas (LLM4BR-300; verdadeiras do MuMiN-PT). | IC por bootstrap; recall por classe; análise separada; sem decisões de hipótese baseadas apenas nessas dobras. |
| **Conclusão** | Múltiplas comparações. | Holm-Bonferroni por família; pré-registro. |
| **Conclusão** | Variância entre sementes. | 5 sementes; testes pareados. |

---

## 14. Riscos e planos de contingência

| Risco | Prob. | Impacto | Contingência |
|---|---|---|---|
| Auditoria (E0) revela problemas grandes no FakenewsBR | Média | Alto | Tratar como contribuição (versão auditada); reprocessar com o pipeline do próprio FakenewsBR; atrasar E2 no máximo 1 mês. |
| Portuguese Fake News (Selau) não pode ser documentado | Alta | Médio | Análises principais com e sem ele; resultado reportado nos dois cenários. |
| Corpora externos indisponíveis ou com licença restritiva | Média | Médio | LODO/LOPO dentro do FakenewsBR já respondem SP2; usar os externos disponíveis. |
| Orçamento de GPU insuficiente | Média | Médio | Priorizar BERTimbau-base; LoRA só em um LLM; zero-shot em subamostra estratificada. |
| Custo de API para LLM proprietário | Alta | Baixo | Usar apenas modelos abertos. |
| Anotadores indisponíveis para o CS-Prov | Média | Médio | Reduzir o CS-Prov a ≈200 itens; priorizar pares naturais (Fake.br, clusters) que exigem menos anotação. |
| Nenhuma hipótese suportada | Baixa | Baixo | Resultados negativos são contribuição (pré-registro garante a interpretabilidade). |
| Atraso de cronograma | Média | Alto | **Ordem de corte:** E6 reduzido a 4 métodos → E5 sem LoRA e sem contaminação → E4 apenas sondagem. E0–E3 são inegociáveis. |
| Trabalho concorrente publica algo semelhante (por exemplo, Silva & Bianchi, ENIAC 2026) | Média | Médio | Diferenciação: multiplataforma, permutação intrafonte/PSR, representações, mitigação. Acompanhar a literatura mensalmente. |

---

## 15. Aspectos éticos, legais e de reprodutibilidade

- **Dados:** apenas corpora públicos de pesquisa; respeitar as licenças de cada corpus componente e externo (verificar em E0). Mensagens de WhatsApp já anonimizadas na origem; nenhum esforço de reidentificação; não redistribuir texto se a licença não permitir (redistribuir apenas IDs e scripts).
- **Anotação humana:** voluntária, com diretrizes escritas; sem dados pessoais dos anotadores; verificar se é necessária submissão ao CEP da UFG (provavelmente dispensada por não envolver dados de participantes, mas confirmar com a orientação).
- **Uso dual:** os ataques de reestilização demonstram vulnerabilidades; serão publicados com foco em avaliação e defesa, sem liberar prompts otimizados para evasão em escala.
- **Equidade:** reportar efeitos diferenciais por tipo de fonte (veículos pequenos e regionais, plataformas).
- **IA generativa:** uso declarado, como no artigo do FakenewsBR.
- **Reprodutibilidade:** código, configurações, sementes, splits e hashes versionados; pré-registro interno com data; manifesto SHA-256 herdado do pipeline do FakenewsBR.

---

## 16. Cronograma

> **Premissa:** mestrado de 24 meses; o mês M1 é o início efetivo deste plano. Ajustar às datas oficiais do programa (qualificação, prazos de créditos e de defesa).

| Atividade | M1–3 | M4–6 | M7–9 | M10–12 | M13–15 | M16–18 | M19–21 | M22–24 |
|---|---|---|---|---|---|---|---|---|
| Revisão de literatura (manutenção contínua) | ■ | ■ | □ | □ | □ | □ | □ | □ |
| E0 — Auditoria, splits, pré-registro | ■ | ■ | | | | | | |
| E0 — CS-Prov (construção e anotação) | | ■ | ■ | | | | | |
| E1 — Identificabilidade | | ■ | ■ | | | | | |
| E2 — Dependência (F1, F2) | | | ■ | ■ | | | | |
| Artigo A1 | | | | ■ | ■ | | | |
| **Qualificação** | | | | ■ | | | | |
| E3 — Mecanismos | | | | ■ | ■ | ■ | | |
| E4 — Representações | | | | | ■ | ■ | | |
| E5 — LLMs | | | | | | ■ | ■ | |
| Artigo A2 | | | | | | ■ | ■ | |
| E6 — Mitigação | | | | | | | ■ | ■ |
| Artigo A3 | | | | | | | | ■ |
| Redação da dissertação | | | | □ | □ | ■ | ■ | ■ |
| **Defesa** | | | | | | | | ■ |

■ = atividade principal · □ = atividade contínua ou de menor intensidade

**Marcos de controle:**

| Marco | Mês | Critério |
|---|---|---|
| M-A: dados prontos | M4 | FakenewsBR auditado + splits + pré-registro congelado |
| M-B: resposta quantitativa | M10 | E1 e E2 concluídos para F1 e F2 → pergunta central respondida em sua parte "quanto" |
| M-C: qualificação | ≈M12 | Texto com fundamentação, protocolo, E1–E2 e plano de E3–E6 |
| M-D: mecanismos | M18 | E3 e E4 concluídos |
| M-E: estudos completos | M22 | E5 e E6 concluídos |

---

## 17. Registro de decisões e versões

| Data | Versão | Decisão / mudança | Motivo |
|---|---|---|---|
| 29/11/2026 | 0.1 | Versão inicial do pré-projeto | Consolidação da revisão de literatura |
| 30/11/2026 | 0.2 | E0 executado; corpus auditado reconstruído das fontes primárias (ADR 0002) | Dupla ingestão e vazamentos no FakenewsBR publicado |
| 30/11/2026 | 0.2 | Selau mantido, com proveniência documentada (verificador, variedade pt-PT/pt-BR) | E0-F4; S1 do pré-registro testa sem pt-PT |
| 30/11/2026 | 0.2 | LOPO por gênero textual; H1 com pares do mesmo gênero | E0-F3/F4/F5; ADR 0005 |
| 30/11/2026 | 0.2 | Rascunho do pré-registro de E1/E2 (`projeto/preregistro.md`) | Aguardando congelamento |
| | | *Pendente:* lista final de corpora externos | Depende de licenças |
| | | *Pendente:* lista final de LLMs | Depende da infraestrutura e da data de execução |
| | | *Pendente:* congelar limiares de H1–H3 (E1/E2); H4–H7 em pré-registros posteriores | Pré-registro |

---

## 18. Referências principais

> Lista restrita às referências que sustentam decisões deste documento. A lista completa, com links e status de verificação, está na [revisão de literatura](../reports/Viés%20de%20proveniência%20em%20detectores.md#referências-consolidadas). **Antes de citar na dissertação, conferir todas as marcadas [M], [NV] e [P].**

**Fundamentos**
- Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*. [V]
- D'Amour, A. et al. (2022). Underspecification presents challenges for credibility in modern machine learning. *JMLR* 23(226). [V]
- Torralba, A.; Efros, A. (2011). Unbiased look at dataset bias. *CVPR*. [V]
- Gururangan, S. et al. (2018). Annotation artifacts in natural language inference data. *NAACL*. [V]
- Gardner, M. et al. (2021). Competency problems: On finding and removing artifacts in language data. *EMNLP*. [V]
- Mansour, ?; Heckel, R. (2025). [Identificação do corpus de pré-treino de origem — título a conferir]. *NeurIPS* (arXiv 2412.02857). [V resumo]
- Veitch, V. et al. (2021). Counterfactual invariance to spurious correlations. *NeurIPS*. [M]
- Feder, A. et al. (2022). Causal inference in natural language processing. *TACL*. [M]

**Viés de fonte em desinformação**
- Zhou, X.; Elfardy, H.; Christodoulopoulos, C.; Butler, T.; Bansal, M. (2021). Hidden biases in unreliable news detection datasets. *EACL*. [V]
- Bozarth, L.; Budak, C. (2020). Toward a better performance evaluation framework for fake news classification. *ICWSM*. [V]
- Horne, B.; Nørregaard, J.; Adalı, S. (2019). Robust fake news detection over time and attack. *ACM TIST*. [V]
- Mu, Y.; Bontcheva, K.; Aletras, N. (2023). It's about time: Rethinking evaluation on rumor detection benchmarks using chronological splits. *Findings of EACL*. [V]
- Zhu, Y. et al. (2022). Generalizing to the future: Mitigating entity bias in fake news detection (ENDEF). *SIGIR*. [V conteúdo; autores NV]
- Wu, J.; Guo, J.; Hooi, B. (2024). Fake news in sheep's clothing: Robust fake news detection against LLM-empowered style attacks. *KDD*. [V]
- Verhoeven, I.; Mishra, P.; Shutova, E. (2025). misinfo-general. *Computational Linguistics*. [V]
- Thibault, C. et al. (2025). A guide to misinformation detection data and evaluation. *KDD*. [V resumo]

**Métodos de diagnóstico e mitigação**
- Hewitt, J.; Liang, P. (2019). Designing and interpreting probes with control tasks. *EMNLP-IJCNLP*. [M]
- Belrose, N. et al. (2023). LEACE: Perfect linear concept erasure in closed form. *NeurIPS*. [M]
- Ravfogel, S. et al. (2020). Null it out (INLP). *ACL*. [M]
- Elazar, Y.; Goldberg, Y. (2018). Adversarial removal of demographic attributes from text data. *EMNLP*. [M]
- Kumar, A. et al. (2022). Probing classifiers are unreliable for concept removal and detection. *NeurIPS*. [M; autores NV]
- Bastings, J. et al. (2022). "Will you find these shortcuts?" A protocol for evaluating the faithfulness of input salience methods. *EMNLP*. [V]
- Ribeiro, M. T. et al. (2020). Beyond accuracy: Behavioral testing of NLP models with CheckList. *ACL*. [V]
- Sagawa, S. et al. (2020). Distributionally robust neural networks (Group DRO). *ICLR*. [V]
- Liu, E. Z. et al. (2021). Just train twice (JTT). *ICML*. [V]
- Clark, C.; Yatskar, M.; Zettlemoyer, L. (2019). Don't take the easy way out: Ensemble based methods for avoiding known dataset biases. *EMNLP-IJCNLP*. [V]
- Gulrajani, I.; Lopez-Paz, D. (2021). In search of lost domain generalization (DomainBed). *ICLR*. [M]
- Taori, R. et al. (2020); Miller, J. et al. (2021). Robustez efetiva / accuracy on the line. *NeurIPS*; *ICML*. [M]

**LLMs**
- Su, J.; Cardie, C.; Nakov, P. (2024). Adapting fake news detection to the era of large language models. *Findings of NAACL*. [V]
- Chen, C.; Shu, K. (2024). Can LLM-generated misinformation be detected? *ICLR*. [V]
- Kishi, ? et al. (2026). [Generalização de detectores entre datasets, BERT vs. LLMs]. *EACL SRW*. [V]
- Xu, ?; Yan, ? (2025). TripleFact. *ACL*. [V]
- Germani, F.; Spitale, G. (2025). Source attribution and LLM judgments. arXiv 2505.13488. [P]

**Português**
- Mariano, K. D. P. et al. (2026). FakenewsBR: A unified Portuguese misinformation corpus for reproducible data integration research. *DSW/SBC*. [V]
- Monteiro, R. A. et al. (2018). Contributions to the study of fake news in Portuguese: New corpus and automatic detection results (Fake.br). *PROPOR*. [V]
- Cabral, L. et al. (2021). FakeWhatsApp.BR. *ICEIS*. [V]
- Martins, A. D. et al. (2021). COVID19.BR. *DSW/SBC*. [V]
- Nielsen, D. S.; McConville, R. (2022). MuMiN. *SIGIR*. [V]
- Gôlo, M. et al. (2024). On the use of large language models to detect Brazilian politics fake news (LLM4BR-300). *ENIAC*. [V]
- Guedes, ?; Barros, ?; do Nascimento, ? (2026). [Generalização entre corpora em português]. *PROPOR*. [V]
- Vicentini, ? et al. (2026). [Explicabilidade de detectores em português]. *JBCS*. [V]
- Mori, ? et al. (2026). *WICS* e *SBBD*. [V]
- Silva, ? et al. (2025). [Fake news geradas por LLM em português]. *JBCS*. [V]
- Silva, ?; Bianchi, ? (2026). [Confundidores em generalização PT-BR]. *ENIAC*. [NV]

> Os "?" indicam prenomes ou títulos não registrados nas notas de pesquisa — completar a partir da fonte primária.

---

## 19. Apêndices

### Apêndice A — Matriz rastreável: pergunta → lacuna → objetivo → hipótese → estudo → métrica

| Subpergunta | Lacunas | Objetivo | Hipóteses | Estudo | Métricas principais |
|---|---|---|---|---|---|
| SP1 Identificabilidade | L1 | OE1 | H1 | E1 | macro-F1 do classificador de fonte por nível de normalização |
| SP2 Dependência | L2, L3 | OE2 | H2, H3 | E0, E2 | gap, Δ_rel, PSR, AUROC intrafonte, robustez efetiva |
| SP3 Mecanismos | L4, L5, L9 | OE3 | H4 | E3 | efeito fatorial por artefato, flip rate, massa de atribuição, consistência |
| SP4 Representações | L6 | OE4 | H5 | E4 | seletividade, MDL, Δ desempenho pós-LEACE (ID vs. OOD) |
| SP5 Famílias/LLMs | L7 | OE5 | H6 | E5 | gap por família, flip rate por fonte declarada, memorização |
| SP6 Mitigação | L8 | OE6 | H7 | E6 | gap LODO/EXT, PSR, fronteira ID×OOD |

### Apêndice B — Esboço do léxico inicial de marcadores de proveniência

> A ser expandido em E1 (termos discriminativos) e validado manualmente.

- **Veículos:** G1, Folha, Estadão, UOL, Correio Braziliense, Extra, Diário do Brasil, A Folha do Brasil, The Jornal Brasil, Top Five TV.
- **Agências de checagem:** Lupa, Aos Fatos, Boatos.org, E-farsas, Comprova, Fato ou Fake, Estadão Verifica, AFP Checamos, UOL Confere.
- **Metatexto de checagem:** "é falso", "é fake", "#FAKE", "boato", "checagem", "verificamos", "não é verdade que", "enganoso", "publicações nas redes sociais", "circula nas redes".
- **Marcadores de plataforma:** "encaminhada", "encaminhe", "compartilhe", "repassem", "RT", "@", "#", sequências de emojis, caixa alta prolongada, múltiplos "!!!".
- **Boilerplate/datelines:** padrões "(Foto: ...)", "Leia também", "— Agência ...", "Cidade, dd/mm".

### Apêndice C — Checklist de pré-registro (a preencher no fim de E0)

- [ ] Versão do FakenewsBR (hash) e decisões de auditoria
- [ ] Definição final de cada split (com hash do arquivo)
- [ ] Métricas principais e secundárias
- [ ] Limiares definitivos de H1–H7
- [ ] Grades de hiperparâmetros por família
- [ ] Protocolo de seleção de modelos
- [ ] Testes estatísticos e correções
- [ ] Lista de modelos (versões exatas)
- [ ] Diretrizes de anotação do CS-Prov
- [ ] Data de congelamento
