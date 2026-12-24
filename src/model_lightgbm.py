import lightgbm as lgb

def train_lightgbm(train_df, features, target="sales"):

    print(">>> train_lightgbm CALLED")
    print(">>> Converting object columns to category...")

    # 1️⃣ Remove datetime columns
    datetime_cols = train_df.select_dtypes(include="datetime").columns.tolist()
    if datetime_cols:
        print(">>> Dropping datetime columns:", datetime_cols)
        train_df = train_df.drop(columns=datetime_cols)

    # 2️⃣ Convert object columns to 'category'
    object_cols = train_df.select_dtypes(include='object').columns.tolist()
    for col in object_cols:
        train_df[col] = train_df[col].astype("category")

    # ⭐ DO NOT RECOMPUTE FEATURES — KEEP WHAT main.py SENDS
    print(">>> Using features:", features)

    # 4️⃣ Debug output
    print(">>> Dtypes AFTER conversion:")
    print(train_df[features].dtypes)

    # 5️⃣ categorical features
    categorical_cols = train_df[features].select_dtypes(include="category").columns.tolist()
    print(">>> Categorical columns:", categorical_cols)

    # 6️⃣ Create dataset
    train_set = lgb.Dataset(
        train_df[features],
        label=train_df[target],
        categorical_feature=categorical_cols,
        free_raw_data=False
    )

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 255,
        "device": "cpu"
    }

    model = lgb.train(params, train_set, num_boost_round=1500)
    return model
