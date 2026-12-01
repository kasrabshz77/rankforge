from submission.params_bm25f import params_bm25f

params_window = dict(
    params_bm25f,
    B=1.05,
    window_power=2.0
)
