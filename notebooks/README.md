# notebooks/

Espaço de **exploração livre**. Regras:

1. Nenhum número que vá para artigo, dissertação ou achado pode vir só de um notebook: se a análise
   importa, ela vira função em `src/provbias/` + estágio do pipeline (ou script versionado) com manifesto.
2. Notebooks leem apenas artefatos do pipeline (`data/processed/*`, `results/*`), nunca as fontes brutas.
3. Nomeie como `AAAA-MM-DD_tema.ipynb`; limpe as saídas antes de commitar se houver texto de fontes
   (licenças — ver projeto/decisoes/0007).
4. Análises exploratórias de E1+ antes do congelamento do pré-registro **não** devem olhar desempenho
   de modelos no corpus real (use dados sintéticos ou `--exploratory`, registrando no achado).
