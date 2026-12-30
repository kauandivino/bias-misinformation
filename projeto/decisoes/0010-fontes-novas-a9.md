# 0010 — Fontes novas para o adendo A9: escolha, regras de rótulo e exclusões
- Status: aceita
- Data: 2026-12-30

## Contexto
O A8 confirmou a soma de escores em detectores novos, mas nas mesmas 5 fontes em que ela foi descoberta. A
principal limitação declarada foi essa. O A9 precisa de fontes que nunca entraram no projeto: nem no treino,
nem na escolha de métodos, nem nas análises.

## Decisão
**Critérios, fixados antes de rodar qualquer modelo:**
1. o texto é público e baixável (não só identificadores de postagem);
2. o texto é o que circulou, e não a checagem que o desmente;
3. há itens falsos e verdadeiros;
4. a maior parte dos itens não está no corpus de treino.

**Fontes escolhidas** (`configs/sources_a9.yaml`, versão e SHA-256 fixados):

| Fonte | O que é | Regra de rótulo | Itens usados (falsas / verdadeiras) |
|---|---|---|---|
| WhaVax | mensagens de WhatsApp sobre vacinas, anotadas por 4 médicos | falsa com 3 ou 4 votos (regra dos autores) | 266 / 544 |
| FakeTweet.Br | tuítes sobre temas checados | a dos autores; arquivos de treino e teste juntos | 198 / 98 |
| FakeTrue.Br | boatos do Boatos.org pareados a matérias de jornal | a dos autores | 1.728 / 1.398 |
| BRACE.br v1.1.1 | boatos do Boatos.org pareados a matérias da Agência Brasil | a dos autores | 2.415 / 2.516 |

- **Dois tipos.** No WhaVax e no FakeTweet.Br, falsas e verdadeiras vêm da mesma plataforma. No FakeTrue.Br e
  no BRACE.br, cada rótulo vem de uma origem, e um classificador pode acertar pelo estilo da origem. Os
  resultados são sempre relatados também por tipo.
- **BRACE.br:** só o subconjunto pareado e só a parte de teste dos autores (06/08/2024 a 14/09/2026, depois de
  todos os textos de treino). Ficam de fora as entradas que os autores marcaram como problemáticas e as falsas
  cujo texto viral não foi conferido no artigo. O campo `justificativa` não é usado: ele entrega o rótulo.
- **Limpeza:** as políticas da auditoria E0 (mínimo de 5 tokens, sem cópias exatas dentro da fonte, sem textos
  idênticos com rótulos opostos).
- **Purga:** todo item de treino no mesmo grupo de quase-duplicatas de um item novo sai do treino (535 itens,
  524 deles por causa do FakeTrue.Br). O item novo fica.
- Os arquivos ficam em `data/external/a9_raw`, com registro e lock próprios. O estágio `acquire`, já congelado,
  não muda.

## Alternativas
| Fonte | Motivo da exclusão |
|---|---|
| FACTCK.BR | ≈70% dos itens já estão no corpus de treino, via Selau |
| Tuítes sobre a CoronaVac (Zenodo 6388126) | só identificadores |
| FakeRecogna 1 e 2 | o texto é a página da agência de checagem, ou um resumo dela |
| Central de Fatos | uma classe só |
| FakeNewsSet | muito pequeno; mesmas checagens já presentes no corpus |
| COVID-19 RUMOR (Mendeley) | 8 itens não falsos |
| Outros corpora de tuítes citados na literatura | não encontrei endereço de download |

## Consequências
- O treino passa a usar **todas** as fontes antigas, e um só detector por modelo e semente atende as 4 novas.
  O erro de semente é comum às fontes e é tratado assim na estatística.
- 426 dos 3.126 itens do FakeTrue.Br tinham parente próximo no corpus antigo. A purga evita o vazamento direto,
  mas os mesmos boatos podem aparecer no treino com outras palavras.
- O FakeTrue.Br e o FakeTweet.Br não declaram licença. Vale o ADR 0007: nenhum texto é redistribuído.
- No FakeTrue.Br os zeros foram removidos dos números na própria fonte ("223" por "2023"). O texto é usado como
  foi publicado.
