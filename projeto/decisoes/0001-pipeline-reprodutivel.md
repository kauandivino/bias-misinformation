# 0001 — Pipeline com DVC, lock de hashes e manifestos de execução
- Status: aceita
- Data: 2026-11-30

## Contexto
A dissertação faz afirmações quantitativas sobre artefatos de dados. Qualquer número precisa ser
rastreável até (i) a versão exata das fontes, (ii) os parâmetros, (iii) o código. A própria
auditoria do FakenewsBR (achado E0) mostrou o custo de não ter isso: o artigo publicado não tem log
recuperável de correções e as contagens divergem do pipeline rastreável.

## Decisão
- **DVC** (`dvc.yaml`) define o DAG `acquire → build → audit → splits → (E1, E2, …)`; `dvc.lock`
  registra os hashes de dependências, parâmetros e saídas de cada execução. Analytics do DVC
  desativado no repositório (`.dvc/config`).
- **Fontes fixadas** em `configs/sources.yaml` (commit/revisão/versão) e **lock de integridade**
  `configs/sources.lock.json` (TOFU: o primeiro download grava o SHA-256; divergências posteriores
  são erro). Zips verificados pelo hash de conteúdo dos membros.
- **Manifesto `_run.json`** por estágio: commit + árvore suja, ambiente, parâmetros, hashes.
- **Sementes derivadas por nome** a partir de `seed` em `params.yaml`.
- **CLI única** (`python -m provbias <estágio>`), utilizável com ou sem DVC.

## Alternativas
- Makefile: não disponível por padrão no Windows; sem lock de hashes.
- Snakemake: bom DAG, mas suporte a Windows menos estável.
- Orquestrador próprio: reinventaria o DVC, que é conhecido por revisores e colaboradores.

## Consequências
- `data/` fica fora do git (reconstruível); `results/` (pequeno) é versionado no git.
- Resultados que irão para artigos devem vir de árvore **limpa** (`git.dirty = false` no manifesto).
- Para arquivamento de longo prazo (ex.: splits congelados), configurar um remote DVC (pendente).
