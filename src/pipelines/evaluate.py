import json
import joblib
import pandas as pd, numpy as np
from src.utils.config import load_config
from src.utils.logging_config import setup_logging

KEY = ['total_orders', 'total_spend', 'avg_order_value', 'days_since_last_order']


def main():
    cfg = load_config()
    log = setup_logging('evaluate')
    p = cfg.paths

    df = pd.read_parquet(f"{p.processed}/customer_features_scored.parquet")
    full = pd.read_parquet(f"{p.processed}/customer_features_labeled.parquet")
    meta = json.load(open(f"{p.processed}/run_meta.json"))
    models = joblib.load(f"{p.models}/tabular_embed_iforest.joblib")
    evr = models['pca'].explained_variance_ratio_

    thr = df['anomaly_score'].quantile(1 - cfg.modeling.isolation_forest.contamination)
    df['is_anomaly'] = df['anomaly_score'] >= thr
    tick_cols = [c for c in full.columns if c.startswith('priority_')] + ['ticket_count']
    df = df.merge(full[['customer_id'] + tick_cols], on='customer_id', how='left')

    profile = df.groupby('is_anomaly')[KEY + tick_cols + ['churn_label']].median().T
    profile.columns = ['normal (median)', 'anomalous (median)']
    means = df.groupby('is_anomaly')[KEY + tick_cols + ['churn_label']].mean().T
    means.columns = ['normal (mean)', 'anomalous (mean)']

    print('=== Evaluation Report ===')
    print(f"Source: {cfg.source} | Reference date: {meta['reference_date']}")
    print(f"Rows: {len(df):,} | Churn rate (proxy, >{cfg.churn_inactive_days}d inactive): {df['churn_label'].mean():.3f}")
    print(f"Repeat customers (>1 order): {(df['total_orders'] > 1).mean():.3%}")
    print(f"PCA ({len(evr)} comps) explained variance: {evr.sum():.3f}  per comp: {np.round(evr, 3).tolist()}")
    print(f"Anomalies flagged: {int(df['is_anomaly'].sum()):,} ({df['is_anomaly'].mean():.1%})")
    print('\nProfile: anomalous vs normal customers')
    print(pd.concat([profile, means], axis=1).round(2).to_string())
    print('\nTop-10 anomalies:')
    top = df.sort_values('anomaly_score', ascending=False).head(10)
    print(top[['customer_id', 'anomaly_score'] + KEY + ['ticket_count']].round(3).to_string(index=False))

    summary = {
        'source': cfg.source, 'reference_date': meta['reference_date'], 'rows': int(len(df)),
        'churn_rate_proxy': float(df['churn_label'].mean()),
        'repeat_customer_share': float((df['total_orders'] > 1).mean()),
        'pca_explained_variance_total': float(evr.sum()),
        'pca_explained_variance': [float(x) for x in evr],
        'n_anomalies': int(df['is_anomaly'].sum()),
        'profile': pd.concat([profile, means], axis=1).round(4).to_dict(),
        'top10': top[['customer_id', 'anomaly_score'] + KEY + ['ticket_count']].round(4).to_dict('records'),
    }
    json.dump(summary, open(f"{p.processed}/evaluation_summary.json", 'w'), indent=2, default=str)
    log.info('Wrote evaluation_summary.json')


if __name__ == '__main__':
    main()
