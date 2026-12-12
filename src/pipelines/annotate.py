import pandas as pd, numpy as np
from src.utils.config import load_config
from src.utils.logging_config import setup_logging

def label_churn_proxy(df: pd.DataFrame, ref_date='2025-08-01', days=180) -> pd.Series:
    # Heuristic churn label: inactive for > N days or zero orders and older signup
    # FIX: original had an operator-precedence bug ((a & b).dt.days > 180) and a hard-coded date.
    age = (pd.to_datetime(ref_date) - pd.to_datetime(df['signup_date'])).dt.days
    cond = (df['days_since_last_order'] > days) | ((df['total_orders'] == 0) & (age > days))
    return cond.astype(int)

def main():
    cfg = load_config()
    log = setup_logging('annotate')
    p = cfg.paths

    feats = pd.read_parquet(f"{p.processed}/customer_features.parquet")
    import json
    ref = json.load(open(f"{p.processed}/run_meta.json"))['reference_date']
    feats['churn_label'] = label_churn_proxy(feats, ref, cfg.churn_inactive_days)
    feats.to_parquet(f"{p.processed}/customer_features_labeled.parquet")
    log.info('Annotated churn labels.')

if __name__ == '__main__':
    main()
