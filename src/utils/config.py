from pydantic import BaseModel
from typing import Optional
import yaml

class Paths(BaseModel):
    raw: str
    interim: str
    processed: str
    models: str
    feature_db: str

class IFConfig(BaseModel):
    contamination: float
    n_estimators: int

class Modeling(BaseModel):
    pca_components: int
    isolation_forest: IFConfig

class Settings(BaseModel):
    seed: int
    source: str = "synthetic"          # "synthetic" or "olist"
    olist_dir: Optional[str] = None
    reference_date: Optional[str] = None  # None -> day after the last order in the data
    churn_inactive_days: int = 180
    n_customers: int = 3000
    n_products: int = 250
    n_orders: int = 12000
    n_invoices: int = 11000
    n_tickets: int = 4000
    paths: Paths
    modeling: Modeling

def load_config(path: str = "configs/config.yaml") -> Settings:
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return Settings(**data)
