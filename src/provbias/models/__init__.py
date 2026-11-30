"""Modelos-instrumento: baselines de proveniência (B0–B4) e classificadores lineares.

Interface comum: ``fit(train_df, val_df) -> self`` e ``predict_proba(df) -> np.ndarray`` (P(fake)).
Seleção de hiperparâmetros SEMPRE na validação ID (nunca no teste/OOD).
"""
