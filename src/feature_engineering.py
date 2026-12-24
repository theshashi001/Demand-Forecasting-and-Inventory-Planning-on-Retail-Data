def add_time_features(df):
    df['day'] = df['date'].dt.day
    df['weekday'] = df['date'].dt.weekday
    df['week'] = df['date'].dt.isocalendar().week
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['year'] = df['date'].dt.year
    return df
def add_lag_features(df):
    for lag in [7, 14, 28]:
        df[f'lag_{lag}'] = df.groupby('id')['sales'].shift(lag)

    for window in [7, 14, 28]:
        df[f'rolling_mean_{window}'] = (
            df.groupby('id')['sales'].shift(1).rolling(window).mean()
        )

    return df
