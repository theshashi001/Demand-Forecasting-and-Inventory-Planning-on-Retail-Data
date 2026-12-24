from data_prep import load_data

# load your data
calendar, prices, train = load_data()

df = train
features = df.columns.tolist()

print("🔍 Dtypes of features:")
print(df[features].dtypes)
