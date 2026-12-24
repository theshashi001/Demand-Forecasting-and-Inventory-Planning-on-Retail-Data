import pandas as pd

def load_weekly_data():
    # -----------------------------
    # 1. Load Historical Demand Data
    # -----------------------------
    demand = pd.read_csv("../data/Historical Product Demand.csv")
    demand['Date'] = pd.to_datetime(demand['Date'])
    demand['Order_Demand'] = demand['Order_Demand'].astype(int)

    # Create ISO week fields
    demand["ISO_Year"] = demand["Date"].dt.isocalendar().year
    demand["ISO_Week"] = demand["Date"].dt.isocalendar().week

    # Weekly aggregated demand
    weekly_demand = demand.groupby(
        ["Product_Code", "Warehouse", "Product_Category", "ISO_Year", "ISO_Week"]
    )["Order_Demand"].sum().reset_index()

    # --------------------------------------------------
    # 2. Load OLIST datasets (product, orders, customers, etc.)
    # --------------------------------------------------
    customers = pd.read_csv("../data/olist_customers_dataset.csv")
    geolocation = pd.read_csv("../data/olist_geolocation_dataset.csv")
    order_items = pd.read_csv("../data/olist_order_items_dataset.csv")
    order_payments = pd.read_csv("../data/olist_order_payments_dataset.csv")
    order_reviews = pd.read_csv("../data/olist_order_reviews_dataset.csv")
    orders = pd.read_csv("../data/olist_orders_dataset.csv")
    products = pd.read_csv("../data/olist_products_dataset.csv")
    sellers = pd.read_csv("../data/olist_sellers_dataset.csv")
    category_map = pd.read_csv("../data/product_category_name_translation.csv")

    # -----------------------------
    # 3. Merge OLIST product metadata
    # -----------------------------
    products = products.merge(category_map, how="left", on="product_category_name")

    # Join product info → order items
    order_items = order_items.merge(products, on="product_id", how="left")

    # Join customer info
    orders = orders.merge(customers, on="customer_id", how="left")

    # Join order items → orders
    full_olist = order_items.merge(orders, on="order_id", how="left")

    # -----------------------------
    # 4. Convert OLIST order dates → weekly
    # -----------------------------
    full_olist["order_purchase_timestamp"] = pd.to_datetime(
        full_olist["order_purchase_timestamp"]
    )

    full_olist["ISO_Year"] = full_olist["order_purchase_timestamp"].dt.isocalendar().year
    full_olist["ISO_Week"] = full_olist["order_purchase_timestamp"].dt.isocalendar().week

    # Weekly OLIST aggregation (units sold)
    weekly_olist = full_olist.groupby(
        ["product_id", "seller_id", "product_category_name_english", 
         "ISO_Year", "ISO_Week"]
    ).agg(
        weekly_olist_qty=("order_item_id", "count"),
        weekly_price=("price", "mean"),
        weekly_freight=("freight_value", "mean")
    ).reset_index()

    # -----------------------------
    # 5. JOIN OLIST + Historical Demand
    # -----------------------------
    # Map Historical Product_Code → product_id (if needed)
    # You can manually build mapping if codes match differently

    master_weekly = weekly_demand.merge(
        weekly_olist,
        how="left",
        left_on=["Product_Code", "ISO_Year", "ISO_Week"],
        right_on=["product_id", "ISO_Year", "ISO_Week"]
    )

    # -----------------------------
    # 6. Final cleanup
    # -----------------------------
    master_weekly = master_weekly.fillna(0)

    print(">>> Weekly dataset prepared!")
    print("Shape:", master_weekly.shape)
    return master_weekly
