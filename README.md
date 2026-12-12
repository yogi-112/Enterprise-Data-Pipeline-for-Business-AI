# Enterprise Data Pipeline for Business AI

A modular data pipeline that takes raw business tables (customers, products, orders, invoices, support tickets), checks them, turns them into one clean profile per customer, flags unusual customers with machine learning, and stores everything in a **feature store** that analysts and data scientists can query. It runs on **real e-commerce data**: about 100k orders from the Brazilian marketplace Olist.

```
ingest → validate → transform → annotate → embed + anomaly detection → feature store → evaluate
```

---

## 1. In plain terms

Companies keep customer data scattered across many systems: the CRM has customers, the ERP has orders and invoices, the helpdesk has tickets. Before anyone can do analytics or AI, someone has to **collect, check, join and clean** that data. That's what a data engineer builds, and that's what this pipeline does:

1. **Ingest:** read five raw tables from a real online marketplace.
2. **Validate:** check that the required columns exist and remove duplicates.
3. **Transform:** build one row per customer: how many orders, how much they spent, how long since their last order, how many complaints.
4. **Annotate:** label customers as "churned" if they haven't bought anything for 180 days.
5. **Learn:** compress each customer into 8 numbers (an *embedding*), then let an anomaly detector find the 5% of customers who look most unusual.
6. **Store:** write everything into a SQLite feature store, ready for dashboards or other models.
7. **Report:** print a summary of who is unusual and why.

The whole thing runs with one command in about 9 seconds on 425,000 rows.

---

## 2. Results on real data (Olist, 2016–2018)

| Metric | Value |
|---|---|
| Rows processed (5 tables) | 424,924 |
| Customers / orders / invoices / reviews | 95,420 / 98,666 / 98,665 / 99,222 |
| Revenue processed | R$15.85M invoiced, R$15.42M from delivered orders |
| Churn rate (no order in 180+ days) | **60.5%** |
| Repeat customers | **3.1%** |
| Information kept by the 8-number embedding | 76% |
| Anomalies flagged | 4,771 (5%) |
| Runtime | ~9 s end-to-end |

**What the anomaly detector finds**

| Customer profile (mean) | Normal | Flagged as unusual |
|---|---|---|
| Total spend (R$) | 143 | **515** |
| Orders per customer | 1.02 | **1.30** |
| Has left a 1–2★ review | 15% | **22%** |
| Repeat buyer | 2% | **23%** |

In plain words, the detector picks out three kinds of customer: **big spenders** (96% of the top 1% are flagged, including the single largest order in the dataset, R$13,664), **people who come back** (rare on Olist), and **unhappy customers**. Those are exactly the groups a retention or account-management team would want to look at first.

> **Why no "accuracy" number?** The anomaly detector is *unsupervised*: there is no "correct answer" column to score it against. It is judged by whether the customers it flags make business sense (the table above). The churn label is a rule (inactive for more than 180 days), not a prediction.

---

## 3. What I improved, and by how much

The first version of this project only ran on made-up data and had bugs that stayed hidden because the data was fake. To measure the improvement, I ran the **original, unchanged code** on the same real data and compared it with the fixed version:

| | Original code (on real data) | Fixed version | Change |
|---|---|---|---|
| **Customer spend** | Counted *items*, not money: total "spend" = 110,194 | R$15,422,461.77, matching the invoices to the cent | Spend went from wrong units to exact |
| Per-customer spend vs reality | Correlation **0.25** with true spend | 1.00 | Every spend-based feature is now correct |
| **Churn rate** | **100%** of customers "churned" (reference date hardcoded to 2025) | 60.5% | Went from useless to meaningful |
| Median "days since last order" | 2,747 days | 224 days | Recency now measured from the data's own end date |
| Second churn rule ("no orders and old account") | Could **never** fire: an operator-precedence bug made it always false | Works | Fixed logic error |
| **Top 1% spenders the anomaly model flags** | **13%** | **96%** | The model now finds the customers that matter |
| Anomaly list | n/a | 31% of flagged customers differ from what the buggy code would flag | Changes who the business would contact |
| Unit test | 0 of 1 passing | 1 of 1 passing | |
| Installs on Python 3.13 | No (pinned `numpy==1.26.4`) | Yes | |
| Data | 30,250 synthetic rows | **424,924 real rows** (14× more) | Real-world evidence |
| Speed | 3.5 s for 30k rows (≈ 8,700 rows/s) | 8.9 s for 425k rows (≈ 47,700 rows/s) | **≈ 5.5× higher throughput** |

The fixed version's numbers also **agree with independent analyses of the same dataset** (section 4), which is a good sign the pipeline is correct:

| Check | This pipeline | Independent analysis |
|---|---|---|
| Revenue from delivered orders | R$15.42M | R$15.4M ([ndjstn](https://ndjstn.github.io/posts/olist-ecommerce-retention/)) |
| Delivered orders | 96,477 | 96,478 ([ndjstn](https://ndjstn.github.io/posts/olist-ecommerce-retention/)) |
| Repeat-customer rate | 3.05% | 3% ([ndjstn](https://ndjstn.github.io/posts/olist-ecommerce-retention/)); 3.12% ([Ahmed Elatwy](https://ahmedelatwy.github.io/Ahmed-Elatwy-portfolio/Projects/Olist-Retention-Analysis)) |

---

## 4. How this differs from other Olist projects online

Olist is one of the most popular public e-commerce datasets, so many projects exist. They mostly fall into three groups:

| Type of project | Example | What it does | How this project differs |
|---|---|---|---|
| **Analytics / dashboards** | [Olist retention analytics (ndjstn)](https://ndjstn.github.io/posts/olist-ecommerce-retention/), [Olist retention analysis (Ahmed Elatwy)](https://ahmedelatwy.github.io/Ahmed-Elatwy-portfolio/Projects/Olist-Retention-Analysis) | SQL/BI cohort analysis, retention funnels, revenue KPIs. The ndjstn post states it uses no machine learning | Adds an automated, re-runnable **pipeline** with validation, ML scoring and a feature store, not a one-off analysis |
| **Supervised churn models** | [olist-ml (mathpn)](https://github.com/mathpn/olist-ml), [Olist-Churn (xGabrielR)](https://github.com/xGabrielR/Olist-Churn) | Predict churn with a labelled target. Olist-Churn focuses on **seller** churn with feature stores on AWS | Focuses on **customer** profiles and **unsupervised** anomaly detection, and runs locally with no cloud account |
| **Multi-task notebooks** | [olist (dujiaying)](https://github.com/dujiaying/olist) | Segmentation, LTV, churn, sales forecasting, reviews, recommendations | Fewer tasks, but structured as **production-style code**: modules, config, logging, tests, DAG |

**What is distinctive here:**
- **Schema mapping:** real marketplace tables are mapped into a generic enterprise schema (customers, products, orders, invoices, tickets). The same pipeline therefore runs on synthetic ERP-style data *or* real data with one config switch (`source: olist | synthetic`). Customer reviews are used as "support tickets", with priority set by star rating.
- **Engineering over notebooks:** separate pipeline stages, a pydantic-validated YAML config, structured logging, a feature store, an orchestration stub and tests.
- **Honest measurement:** a before/after comparison of the original code on real data (section 3), with results cross-checked against independent analyses.

**What it does *not* do (yet)**, compared with the best projects above: no supervised churn model, no cloud deployment, no dashboard. See section 8.

---

## 5. How the real data maps to the pipeline

| Pipeline table | Built from Olist | Notes |
|---|---|---|
| `customers` | `olist_customers` | Keyed on `customer_unique_id` (the real person). `signup_date` = first purchase, `region` = Brazilian macro-region, `segment` = most-used payment method |
| `products` | `olist_products` + category translation | English category, `unit_price` = median sold price |
| `orders` | `olist_orders` + `olist_order_items` | One row per order: main product, item count, purchase time, value incl. freight |
| `invoices` | `olist_order_payments` + order status | `amount` = total paid. `PAID` (delivered), `CANCELED`, `OPEN` (in progress) |
| `tickets` | `olist_order_reviews` | 1–2★ `HIGH`, 3★ `MED`, 4–5★ `LOW` priority |

---

## 6. Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Real data:** download the [Olist dataset from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), unzip the CSVs into `data/olist/`, keep `source: olist` in `configs/config.yaml`, then:
```bash
bash scripts/run_all.sh
```
**Synthetic data:** set `source: synthetic` and run the same command. **Tests:** `pytest -q`.

| Output | Contents |
|---|---|
| `data/processed/customer_features_scored.parquet` | Features, churn label, anomaly score, embedding |
| `data/processed/evaluation_summary.json` | Metrics, anomaly profile, top-10 anomalies |
| `data/feature_store.sqlite` | `customer_features` table |
| `data/models/tabular_embed_iforest.joblib` | Fitted scaler, PCA and IsolationForest |

---

## 7. Project layout

```
├── configs/config.yaml            # source switch, paths, reference date, model settings
├── src/
│   ├── pipelines/
│   │   ├── ingest.py              # synthetic or Olist ingest
│   │   ├── ingest_olist.py        # real-data adapter (Olist → 5-table schema)
│   │   ├── validate.py            # schema checks + de-duplication
│   │   ├── transform.py           # customer-level features
│   │   ├── annotate.py            # churn proxy label
│   │   ├── train_embed_and_anomaly.py  # StandardScaler → PCA → IsolationForest
│   │   └── evaluate.py            # report + evaluation_summary.json
│   ├── infra/                     # SQLite engine + feature store
│   └── utils/                     # pydantic config + logging
├── dags/                          # orchestration stub (Airflow-style)
├── tests/test_transform.py
└── scripts/run_all.sh
```

---

## 8. Limitations and next steps

- **The churn label is a rule, not a prediction.** Next step: a supervised model that predicts future repurchase with a time-based train/test split.
- **Anomalies have no ground truth.** They are profiled, not scored for accuracy.
- **Validation is basic** (required columns plus de-duplication). Add Great Expectations-style rules for ranges, nulls and referential integrity.
- **The DAG is a stub.** Wire it into real Airflow or Prefect, add Docker and CI.
- **Embeddings:** PCA could be replaced with an autoencoder or TabTransformer.

## Data and licence

Real-data results use the *Brazilian E-Commerce Public Dataset by Olist* (Kaggle, **CC BY-NC-SA 4.0**). The data is not included in this repository. Code: MIT.
