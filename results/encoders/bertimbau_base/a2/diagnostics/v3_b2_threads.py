"""Diagnóstico da falha de V3 (B2): refaz o B2 do A1 (RG, fold 0, grade do A1) com o número padrão de
threads de BLAS e com 1 thread, e compara com as predições congeladas do A1."""
import sys
import numpy as np, pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits
from provbias.paths import Paths
from provbias.config import load_params
from provbias.encoders.embed import EmbeddingStore
from provbias.encoders.models import EmbInferredSourcePrior
from provbias.experiments.common import iter_folds, load_inputs
from provbias.utils.seeds import derive_seed
paths = Paths.discover(); params = load_params(paths)
corpus, splits = load_inputs(paths)
fold, tr, va, te = next(iter_folds(corpus, splits, "RG"))
seed = derive_seed(int(params["seed"]), "e2", "main", "RG", fold)
store = EmbeddingStore(paths, "bertimbau_base")
a1 = pd.read_parquet("data/processed/encoders/bertimbau_base/predictions/e2.parquet")
ref = a1[(a1.protocol == "RG") & (a1.fold == fold)].set_index("rid").loc[te["rid"], "score_B2"].to_numpy()
print("BLAS:", [(i["internal_api"], i["num_threads"]) for i in threadpool_info()], flush=True)
for label, limit in (("threads padrão", None), ("1 thread", 1)):
    with threadpool_limits(limits=limit):
        m = EmbInferredSourcePrior(store=store, level="L0", c_grid=(0.01, 0.1, 1.0), seed=seed).fit(tr, va)
        s = m.predict_proba(te)
    print(f"{label}: C={m.src_clf_.selected_c}  max|Δ| vs A1 = {np.abs(s - ref).max():.3e}", flush=True)
