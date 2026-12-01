# 0009 — Detector linear sobre embeddings congelados (CPU) como primeira família pré-treinada
- Status: aceita
- Data: 2026-12-01

## Contexto
O E1/E2 confirmatório usou só TF-IDF, e a pergunta seguinte é se as conclusões dependem dessa
representação. O ajuste fino de encoders (família F2) exige GPU, que o projeto não tem: a máquina
local tem 4 CPUs (i5-3570, sem AVX2) e a GPU institucional não está disponível. A inferência do
BERTimbau-base nessa CPU roda a cerca de 370 tokens/s (medido), o que basta para EXTRAIR
representações (≈ 8 h para quatro níveis da escada), mas não para ajustar o encoder na matriz de
protocolos.

## Decisão
1. Primeira família pré-treinada = **detector linear sobre embeddings congelados** do BERTimbau-base
   (média da última camada, 512 tokens), com o MESMO desenho do E1/E2 (adendo de pré-registro A1).
2. O código fica num pacote separado (`provbias.encoders`), sem tocar no código congelado do
   pré-registro original. Os estágios DVC já confirmados continuam válidos. O avaliador de hipóteses
   congelado é reutilizado sem alteração por meio de `FamilyPaths` (mesmas entradas, saídas num
   espaço da família).
3. O modelo é fixado por revisão do Hugging Face Hub, com o arquivo de pesos dessa revisão
   (`use_safetensors: false`) e o SHA-256 dos pesos e dos embeddings congelados no adendo.
4. O ajuste fino (F2) fica para um adendo futuro com GPU (Kaggle/Colab), com matriz reduzida.

## Alternativas
- **Ajuste fino em CPU:** inviável (estimado em 10–20 h por ajuste; ~100 ajustes por arquitetura).
- **Quantização int8 ou ONNX para acelerar:** muda numericamente a representação e acrescenta
  dependências. Rejeitada para a análise confirmatória.
- **Pooling pelo `[CLS]`:** sem ajuste fino, o `[CLS]` do BERT é uma representação fraca de sentença.
  A média é o padrão.
- **Truncar em 256 tokens:** reduziria o custo em ~20%, mas cortaria 12% dos textos. Com 512 (o
  máximo do modelo), o corte cai para 3,6% e não se introduz um parâmetro arbitrário.

## Consequências
- A comparação TF-IDF × embeddings é pareada item a item (mesmos folds, sementes e reamostras).
- "Linear sobre embeddings congelados" mede o que a representação pré-treinada **disponibiliza**
  linearmente. Não mede o que um encoder ajustado **aprenderia**: os resultados não se estendem
  automaticamente à F2.
- As médias por camada (float16) ficam disponíveis para o Estudo 4 sem nova extração.
