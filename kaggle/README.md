# Adendo A3 no Kaggle — passo a passo

Ajuste fino do BERTimbau-base na GPU gratuita do Kaggle, na matriz pré-registrada
([projeto/preregistro_A3.md](../projeto/preregistro_A3.md)). São 18 ajustes; a estimativa é de 6–9 h de
GPU, em uma ou duas sessões. O que roda no Kaggle só **produz** predições e representações. Decisões e
análises rodam depois, nesta máquina.

## Antes de tudo (uma vez)

1. Conta no Kaggle com **telefone verificado**: exigido para GPU e Internet nos notebooks.
2. Nesta máquina, na raiz do repositório e com a árvore git limpa (já no commit congelado do A3):

   ```bash
   python kaggle/make_bundle.py      # gera dist/provbias_a3_bundle.zip (só código; sem dados)
   ```

3. No Kaggle: **Datasets → New Dataset**, envie `dist/provbias_a3_bundle.zip` e deixe o dataset
   **Private**. Se o Kaggle descompactar o zip, tudo bem: o notebook aceita as duas formas.

## Sessão 1

1. **Code → New Notebook.** Em *Settings*: **Accelerator = GPU T4 ×2** (ou P100), **Internet = On**,
   *Persistence* desligada.
2. **Add Input** → o seu dataset `provbias_a3_bundle`.
3. Cole o conteúdo de [`a3_kaggle.py`](a3_kaggle.py) (cada bloco `# %%` numa célula, ou tudo numa
   célula só).
4. **Save Version → Save & Run All (Commit).** Roda em segundo plano por até 12 h, e você pode fechar
   o navegador.
   - Primeiro o notebook reconstrói o corpus das fontes originais (~20–30 min).
   - Depois ajusta as tarefas em ordem de prioridade e **para sozinho** antes de estourar 11 h.
5. Ao terminar, abra a versão e veja a última célula. Ela lista as tarefas concluídas. Se o portão
   recusar o corpus reconstruído (hash diferente do congelado), **não force**: me traga a mensagem.

## Sessão 2 (se sobrar tarefa)

1. Abra o mesmo notebook → **Add Input** → *Notebook Output Files* → a versão anterior deste notebook.
2. **Save & Run All** de novo. As tarefas já concluídas são copiadas e puladas; só o que falta roda.

## Trazer as saídas para cá

1. Na versão final do notebook: **Output → Download** (a pasta `a3`, ~5 GB: predições e as médias
   por camada dos 5 modelos do RG).
2. Descompacte em `data/external/a3_kaggle/` nesta máquina. A pasta deve conter `jobs/…`,
   `bundle.json` e `_run_finetune.json`.
3. Depois disso, eu rodo `a3-integrate` (verifica hashes e cobertura e aplica o avaliador congelado)
   e `a3-analysis` (sondas, LEACE e comparação), registro tudo no DVC e escrevo os achados.

## O que NÃO fazer

- Não mude `params.yaml`, o código ou o notebook depois do congelamento. Qualquer mudança vira desvio
  registrado.
- Não publique o notebook nem as saídas. As saídas não têm texto das fontes, mas os metadados e as
  predições pertencem ao estudo em andamento. Mantenha tudo **privado**.
- Não troque hiperparâmetros por causa de um resultado.
  - Se um ajuste divergir, a regra pré-registrada de reinício age sozinha.
  - Se a sessão cair, basta rodar de novo: a execução é retomável.

## Rodando célula por célula (sem "Save & Run All")

Numa sessão interativa o Kaggle apaga `/kaggle/working` quando a sessão termina. O `a3_kaggle.py` salva
cada tarefa assim que ela termina:

1. Crie um token de **escrita** no Hugging Face (Settings → Access Tokens).
2. No notebook: **Add-ons → Secrets → Add secret**, nome `HF_TOKEN`, valor = o token; marque o acesso
   para este notebook.
3. Rode as células em ordem. A célula do ajuste fino roda o treino em segundo plano e envia cada tarefa
   para o dataset **privado** `<seu-usuário>/provbias-a3-saidas` no Hugging Face, além de gerar um `.zip`
   por tarefa em `/kaggle/working/a3_zips` (com link de download).
4. Se a sessão cair, abra de novo e rode tudo: as tarefas já salvas são baixadas e puladas.
5. No fim, baixe o dataset do Hugging Face (ele tem `bundle.json` e `jobs/`) para `data/external/a3_kaggle/`.

---

# Adendo A5 no Kaggle — mitigação durante o treino (2 GPUs)

Mesmo fluxo célula por célula do A3, agora com **as duas T4 em paralelo** (um processo de treino por
GPU). Matriz pré-registrada ([projeto/preregistro_A5.md](../projeto/preregistro_A5.md)): 52 ajustes,
~15 min cada numa T4, ≈ 13 GPU-h, ou seja, **~7 h de relógio com T4 ×2** (uma sessão; se não couber,
a segunda sessão retoma de onde parou).

1. Nesta máquina, com a árvore limpa no commit de congelamento do A5:

   ```bash
   python kaggle/make_bundle.py a5     # gera dist/provbias_a5_bundle.zip (só código; sem dados)
   ```

2. No Kaggle: **Datasets → New Dataset**, envie `dist/provbias_a5_bundle.zip`, **Private**.
3. **New Notebook** → *Settings*: **Accelerator = GPU T4 ×2**, **Internet = On** → **Add Input** → o
   dataset `provbias_a5_bundle` → **Add-ons → Secrets**: o mesmo `HF_TOKEN` (escrita) do A3.
4. Cole [`a5_kaggle.py`](a5_kaggle.py) (cada bloco `# %%` numa célula) e rode as células em ordem.
   - A célula de treino inicia `gpu0` e, 90 s depois, `gpu1`; cada tarefa concluída vai para o dataset
     **privado** `<seu-usuário>/provbias-a5-saidas` no Hugging Face e vira um `.zip` em
     `/kaggle/working/a5_zips`.
   - As 2 primeiras tarefas (`erm_RG_0_r0`, `erm_LODO_covid19br_r0`) refazem ajustes do A3 com a mesma
     semente: servem para conferir que o ambiente do Kaggle reproduz o A3.
5. Se a sessão cair ou acabar: abra de novo e rode tudo. Tarefas salvas são baixadas e puladas; reservas
   de tarefas interrompidas são liberadas.
6. No fim, baixe o dataset do Hugging Face (`bundle.json`, `jobs/`, logs e `_run_finetune_gpu*.json`)
   para `data/external/a5_kaggle/` nesta máquina. Daí eu rodo `a5-analysis`.

As regras de "O que NÃO fazer" acima valem igualmente.

---

# Adendo A8 no Kaggle e no Colab — detectores novos

Treina os detectores da parte G ([projeto/preregistro_A8.md](../projeto/preregistro_A8.md)): BERTimbau com
sementes novas, XLM-R e RoBERTaCrawlPT. São **53 tarefas** (3 embeddings e 50 ajustes), ≈ 15 h de GPU T4. Os
opcionais (Albertina 100M e BERTimbau-large) somam 12 tarefas e ≈ 7 h.

**Os notebooks são autossuficientes:** levam o código congelado embutido. Não há pacote para enviar nem
código para colar. Gere-os uma vez, no commit congelado e com a árvore limpa:

```bash
python kaggle/make_notebooks.py     # gera dist/a8_kaggle.ipynb e dist/a8_colab.ipynb (só código; sem dados)
```

| | Kaggle (recomendado) | Colab |
|---|---|---|
| Arquivo | `dist/a8_kaggle.ipynb` | `dist/a8_colab.ipynb` |
| GPU | T4 ×2 (não a P100) | T4 |
| Tempo do núcleo | ≈ 8 h, uma sessão | ≈ 15 h, duas ou mais sessões |
| Onde salva | dataset privado `provbias-a8-saidas` no Hugging Face (segredo `HF_TOKEN`) | `MyDrive/provbias_a8` |

**Kaggle.** *Create → New Notebook → File → Import Notebook* e envie o arquivo. Em *Settings*: **GPU T4 ×2** e
**Internet On**. Em *Add-ons → Secrets*: marque `HF_TOKEN`. Depois, *Save Version → Save & Run All (Commit)*.

**Colab.** *Arquivo → Fazer upload de notebook*. Em *Ambiente de execução → Alterar o tipo*: **GPU T4**.
Depois, *Executar tudo* e autorize o Drive.

**Se a sessão cair,** rode tudo de novo: o que já foi salvo é pulado. Antes do treino longo, os notebooks
conferem o corpus reconstruído com o congelado e fazem um teste de poucos minutos na GPU.

**A primeira célula tem as únicas opções que podem mudar:**
- `NIVEL`: `"nucleo"` primeiro. Só com o núcleo completo use `"opcional"`.
- `DIVIDIR`: `True` nas **duas** plataformas reparte a matriz (2/3 no Kaggle, 1/3 no Colab), para rodar as
  duas ao mesmo tempo. Junte depois as duas pastas `jobs/`.

**Trazer as saídas:** coloque `bundle.json` e `jobs/` em `data/external/a8_gpu/`. A análise (`a8-analysis`)
só roda com as 53 tarefas do núcleo completas.

As regras de "O que NÃO fazer" acima valem igualmente.

---

# Adendo A9 no Colab e no Kaggle — fontes nunca usadas

Treina os detectores da parte G ([projeto/preregistro_A9.md](../projeto/preregistro_A9.md)): BERTimbau, XLM-R e
RoBERTaCrawlPT em todas as fontes antigas, com e sem PoE, 3 sementes. São **21 tarefas** (3 embeddings e 18
treinos), ≈ 5 h de treino numa L4. Como no A8, os notebooks são autossuficientes:

```bash
python kaggle/make_notebooks_a9.py  # gera dist/a9_colab.ipynb e dist/a9_kaggle.ipynb (só código; sem dados)
```

| | Colab | Kaggle |
|---|---|---|
| Arquivo | `dist/a9_colab.ipynb` | `dist/a9_kaggle.ipynb` |
| GPU | L4 (T4 e A100 também servem) | T4 ×2 (não a P100) |
| Onde salva | `MyDrive/provbias_a9` | dataset privado `provbias-a9-saidas` no Hugging Face (segredo `HF_TOKEN`) |

Use **uma** das duas plataformas. Os passos de importação são os do A8. Se a sessão cair, rode tudo de novo: o que
já foi salvo é pulado.

**Trazer as saídas:** coloque `bundle.json` e `jobs/` (ou o zip) em `data/external/a9_gpu/`. A análise
(`a9-analysis`) só roda com as 21 tarefas completas.

---

# Adendo A10, parte G, no Colab e no Kaggle — efeito de cada artefato

Ajusta o BERTimbau sem cada artefato ([projeto/preregistro_A10G.md](../projeto/preregistro_A10G.md)): **50 ajustes**, mais 10
por placebo que a regra pedir e 5 exploratórios do RoBERTaCrawlPT. Os notebooks são autossuficientes:

```bash
python kaggle/make_notebooks_a10.py  # gera dist/a10_colab.ipynb e dist/a10_kaggle.ipynb (só código; sem dados)
```

| | Colab | Kaggle |
|---|---|---|
| Arquivo | `dist/a10_colab.ipynb` | `dist/a10_kaggle.ipynb` |
| GPU | L4 (A100 e T4 também servem) | T4 ×2 (não a P100) |
| Tempo com um bloco de placebos | ≈ 11 h numa L4 | ≈ 8 h |
| Saídas (≈ 2 GB) | `MyDrive/provbias_a10` | dataset privado `provbias-a10-saidas` no Hugging Face |
| Pesos (≈ 14 GB) | Hugging Face `provbias-a10-pesos`, se houver `HF_TOKEN`; senão, `MyDrive/provbias_a10_pesos` | Hugging Face `provbias-a10-pesos` |

Use **uma** das duas plataformas. Se a sessão cair, rode tudo de novo: o que já foi salvo é pulado.

**Pesos.** São opcionais (`PESOS = "nao"` desliga) e a análise não precisa deles. Se o envio falhar, o treino segue. Devem
continuar privados. Para usar um detector depois:

```python
from provbias.e3g.weights import load_detector, score
model, tok, info = load_detector("caminho/comp_RG_0")
score(model, tok, info, ["texto"])   # P(falsa); passe o texto na condição de info["cond"]
```

**Trazer as saídas:** coloque `bundle.json` e `jobs/` (ou o zip) em `data/external/a10_gpu/`. A análise (`e3g-analysis`) só
roda com os 50 ajustes e os placebos pedidos completos.
