import pandas as pd
import numpy as np

def load_data(data_path="data/"):
    calendar = pd.read_csv(data_path + "calendar.csv")
    sell_prices = pd.read_csv(data_path + "sell_prices.csv")
    train = pd.read_csv(data_path + "sales_train_validation.csv")

    return calendar, sell_prices, train
def convert_to_long(train):
    df = pd.melt(
        train,
        id_vars=['id','item_id','dept_id','cat_id','store_id','state_id'],
        var_name='d',
        value_name='sales'
    )
    return df
def merge_calendar_prices(df, calendar, sell_prices):
    df = df.merge(
        calendar[['d','date','wm_yr_wk','event_name_1','event_type_1',
                  'event_name_2','event_type_2','snap_CA','snap_TX','snap_WI']],
        on='d', how='left'
    )

    df = df.merge(
        sell_prices,
        on=['item_id','store_id','wm_yr_wk'],
        how='left'
    )

    df['date'] = pd.to_datetime(df['date'])

    return df
