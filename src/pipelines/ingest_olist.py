"""Ingest the real Olist Brazilian E-Commerce dataset into the pipeline's 5-table schema.

Source: Kaggle `olistbr/brazilian-ecommerce` (CC BY-NC-SA 4.0) - ~100k real, anonymised
orders placed on the Olist marketplace in Brazil, 2016-2018.

Mapping onto the pipeline's enterprise schema:
  customers <- olist_customers (keyed on customer_unique_id = the real person)
               signup_date = first purchase; region = Brazilian macro-region of the state;
               segment = the customer's most-used payment method
  products  <- olist_products + English category names; unit_price = median sold price
  orders    <- one row per order: main product (highest-priced item), item count,
               purchase timestamp, order_value = sum(price + freight)
  invoices  <- one per order with payments: amount = total payment_value,
               status PAID (delivered) / CANCELED (canceled, unavailable) / OPEN (in flight)
  tickets   <- customer reviews used as service tickets: score 1-2 HIGH, 3 MED, 4-5 LOW;
               created = review_creation_date, resolved = review_answer_timestamp
"""
import pandas as pd
from pathlib import Path
from src.utils.config import load_config
from src.utils.logging_config import setup_logging

STATE_TO_REGION = {
    **dict.fromkeys(['SP', 'RJ', 'MG', 'ES'], 'SUDESTE'),
    **dict.fromkeys(['PR', 'SC', 'RS'], 'SUL'),
    **dict.fromkeys(['BA', 'PE', 'CE', 'MA', 'PB', 'RN', 'AL', 'SE', 'PI'], 'NORDESTE'),
    **dict.fromkeys(['DF', 'GO', 'MT', 'MS'], 'CENTRO_OESTE'),
    **dict.fromkeys(['AM', 'PA', 'RO', 'RR', 'AP', 'AC', 'TO'], 'NORTE'),
}


def _read(d, name, dates=None):
    return pd.read_csv(Path(d) / name, parse_dates=dates or [])


def build_tables(d):
    cust = _read(d, 'olist_customers_dataset.csv')
    orders = _read(d, 'olist_orders_dataset.csv', ['order_purchase_timestamp', 'order_approved_at'])
    items = _read(d, 'olist_order_items_dataset.csv')
    pays = _read(d, 'olist_order_payments_dataset.csv')
    revs = _read(d, 'olist_order_reviews_dataset.csv', ['review_creation_date', 'review_answer_timestamp'])
    prods = _read(d, 'olist_products_dataset.csv')
    trans = _read(d, 'product_category_name_translation.csv')

    # --- integer surrogate keys -------------------------------------------------
    uid_codes = {u: i + 1 for i, u in enumerate(sorted(cust['customer_unique_id'].unique()))}
    cust['cust_int'] = cust['customer_unique_id'].map(uid_codes)
    orders = orders.merge(cust[['customer_id', 'cust_int', 'customer_state']], on='customer_id', how='inner')
    orders = orders[orders['order_id'].isin(items['order_id'])].copy()          # orders with line items
    orders = orders.sort_values('order_purchase_timestamp').reset_index(drop=True)
    orders['order_int'] = range(1, len(orders) + 1)
    prod_codes = {p: i + 1 for i, p in enumerate(sorted(prods['product_id'].unique()))}

    # --- products ---------------------------------------------------------------
    prods = prods.merge(trans, on='product_category_name', how='left')
    med_price = items.groupby('product_id')['price'].median()
    products = pd.DataFrame({
        'product_id': prods['product_id'].map(prod_codes),
        'category': prods['product_category_name_english'].fillna('unknown'),
        'unit_price': prods['product_id'].map(med_price).round(2),
    }).dropna(subset=['unit_price'])

    # --- orders -----------------------------------------------------------------
    items['line_value'] = items['price'] + items['freight_value']
    main_item = items.sort_values('price', ascending=False).drop_duplicates('order_id')
    agg = items.groupby('order_id').agg(quantity=('order_item_id', 'count'), order_value=('line_value', 'sum'))
    o = orders.merge(main_item[['order_id', 'product_id']], on='order_id').merge(agg, on='order_id')
    orders_out = pd.DataFrame({
        'order_id': o['order_int'],
        'customer_id': o['cust_int'],
        'product_id': o['product_id'].map(prod_codes),
        'quantity': o['quantity'],
        'order_date': o['order_purchase_timestamp'],
        'order_value': o['order_value'].round(2),
    })

    # --- customers --------------------------------------------------------------
    pay_tot = pays.groupby('order_id')['payment_value'].sum()
    top_pay = (pays.merge(o[['order_id', 'cust_int']], on='order_id')
                   .groupby(['cust_int', 'payment_type']).size().reset_index(name='n')
                   .sort_values(['cust_int', 'n'], ascending=[True, False])
                   .drop_duplicates('cust_int').set_index('cust_int')['payment_type'])
    first = o.sort_values('order_purchase_timestamp').drop_duplicates('cust_int')
    customers = pd.DataFrame({
        'customer_id': first['cust_int'].values,
        'signup_date': first['order_purchase_timestamp'].values,
        'region': first['customer_state'].map(STATE_TO_REGION).values,
        'segment': first['cust_int'].map(top_pay).fillna('unknown').str.upper().values,
    })

    # --- invoices ---------------------------------------------------------------
    status_map = {'delivered': 'PAID', 'canceled': 'CANCELED', 'unavailable': 'CANCELED'}
    inv = o[o['order_id'].isin(pay_tot.index)].copy()
    invoices = pd.DataFrame({
        'order_id': inv['order_int'],
        'customer_id': inv['cust_int'],
        'product_id': inv['product_id'].map(prod_codes),
        'quantity': inv['quantity'],
        'invoice_date': inv['order_approved_at'].fillna(inv['order_purchase_timestamp']),
        'status': inv['order_status'].map(status_map).fillna('OPEN'),
        'amount': inv['order_id'].map(pay_tot).round(2),
    })
    invoices.insert(0, 'invoice_id', range(1, len(invoices) + 1))

    # --- tickets (customer reviews) --------------------------------------------
    r = revs.merge(o[['order_id', 'cust_int']], on='order_id')
    tickets = pd.DataFrame({
        'customer_id': r['cust_int'],
        'created_at': r['review_creation_date'],
        'resolved_at': r['review_answer_timestamp'],
        'priority': pd.cut(r['review_score'], [0, 2, 3, 5], labels=['HIGH', 'MED', 'LOW']).astype(str),
        'review_score': r['review_score'],
    })
    tickets.insert(0, 'ticket_id', range(1, len(tickets) + 1))

    return dict(customers=customers, products=products, orders=orders_out,
                invoices=invoices, tickets=tickets)


def main():
    cfg = load_config()
    log = setup_logging('ingest_olist')
    p = cfg.paths
    for sub in ['raw', 'interim', 'processed', 'models']:
        Path(getattr(p, sub)).mkdir(parents=True, exist_ok=True)
    for name, df in build_tables(cfg.olist_dir).items():
        df.to_parquet(f"{p.raw}/{name}.parquet", index=False)
        log.info(f"Ingested {name}: {len(df):,} rows")


if __name__ == '__main__':
    main()
