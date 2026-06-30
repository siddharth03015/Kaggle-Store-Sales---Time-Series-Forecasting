import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

def main():
    print("Loading data...")
    # Load data
    train = pd.read_csv(r'train.csv\train.csv')
    test = pd.read_csv('test.csv')
    
    print("Preprocessing data...")
    # Convert date to datetime
    train['date'] = pd.to_datetime(train['date'])
    test['date'] = pd.to_datetime(test['date'])
    
    # Extract date features
    for df in [train, test]:
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['dayofweek'] = df['date'].dt.dayofweek
        
    # Encode categorical features
    le = LabelEncoder()
    # Fit on both train and test to ensure consistent classes
    le.fit(pd.concat([train['family'], test['family']]))
    train['family_encoded'] = le.transform(train['family'])
    test['family_encoded'] = le.transform(test['family'])
    
    # Features and target
    features = ['store_nbr', 'family_encoded', 'onpromotion', 'year', 'month', 'day', 'dayofweek']
    
    X_train = train[features]
    # Log transform target because the evaluation metric is RMSLE
    y_train = np.log1p(train['sales'].clip(lower=0)) 
    
    X_test = test[features]
    
    print("Training XGBoost model...")
    # Train model
    model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    print("Predicting...")
    # Predict and inverse log transform
    preds = model.predict(X_test)
    preds = np.expm1(preds)
    # Sales cannot be negative
    preds = np.clip(preds, a_min=0, a_max=None)
    
    # Create submission file
    submission = pd.DataFrame({
        'id': test['id'],
        'sales': preds
    })
    
    submission.to_csv('submission.csv', index=False)
    print("Saved submission.csv!")

if __name__ == '__main__':
    main()
