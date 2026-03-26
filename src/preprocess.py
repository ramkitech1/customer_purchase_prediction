import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_preprocess(path):
    df = pd.read_csv(path)

    df.fillna(df.mean(numeric_only=True), inplace=True)

    
    le = LabelEncoder()
    df['Gender'] = le.fit_transform(df['Gender'])
    df['Purchase'] = le.fit_transform(df['Purchase'])

    
    X = df.drop('Purchase', axis=1)
    y = df['Purchase']

   
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, le