"""
Store Sales - Time Series Forecasting — V3 (Optimized)
Advanced model targeting top leaderboard with:
- Group-aware rolling statistics (fixed cross-boundary bug)
- Day-of-week mean sales profiles per store-family
- EWM (exponentially weighted mean) features
- Holiday proximity features (days to/from nearest holiday)
- Better promotion features
- 3-model ensemble (2 LightGBM configs + XGBoost)
- Optimized hyperparameters

Target: minimize RMSLE on 16-day forecast window (2017-08-16 to 2017-08-31)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb
import warnings
import gc
import time

warnings.filterwarnings('ignore')

# ============================================================================
# 1. DATA LOADING
# ============================================================================

def load_data():
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    train = pd.read_csv(r'train.csv\train.csv', parse_dates=['date'])
    test = pd.read_csv('test.csv', parse_dates=['date'])
    stores = pd.read_csv('stores.csv')
    oil = pd.read_csv('oil.csv', parse_dates=['date'])
    holidays = pd.read_csv('holidays_events.csv', parse_dates=['date'])
    transactions = pd.read_csv(r'transactions.csv\transactions.csv', parse_dates=['date'])

    print(f"  Train: {train.shape}, {train['date'].min().date()} to {train['date'].max().date()}")
    print(f"  Test:  {test.shape}, {test['date'].min().date()} to {test['date'].max().date()}")

    return train, test, stores, oil, holidays, transactions


# ============================================================================
# 2. PREPROCESSING
# ============================================================================

def preprocess_oil(oil):
    """Clean oil prices and create derived features."""
    oil = oil.set_index('date').resample('D').mean().reset_index()
    oil.rename(columns={'dcoilwtico': 'oil_price'}, inplace=True)
    oil['oil_price'] = oil['oil_price'].ffill().bfill()

    # Lagged oil prices
    for lag in [7, 14, 28]:
        oil[f'oil_lag_{lag}'] = oil['oil_price'].shift(lag)

    # Rolling mean oil
    for window in [7, 14, 28]:
        oil[f'oil_rmean_{window}'] = oil['oil_price'].rolling(window, min_periods=1).mean()

    # Oil price change
    oil['oil_pct_change_7'] = oil['oil_price'].pct_change(7)
    oil['oil_pct_change_28'] = oil['oil_price'].pct_change(28)

    oil = oil.ffill().bfill()
    return oil


def preprocess_holidays(holidays, stores):
    """Create granular holiday features."""
    holidays_clean = holidays[
        (holidays['transferred'] == False) |
        (holidays['type'] == 'Transfer')
    ].copy()

    national = holidays_clean[holidays_clean['locale'] == 'National'][['date']].drop_duplicates()
    national['is_national_holiday'] = 1

    regional = holidays_clean[holidays_clean['locale'] == 'Regional'][['date', 'locale_name']].drop_duplicates()
    regional.rename(columns={'locale_name': 'state'}, inplace=True)
    regional['is_regional_holiday'] = 1

    local = holidays_clean[holidays_clean['locale'] == 'Local'][['date', 'locale_name']].drop_duplicates()
    local.rename(columns={'locale_name': 'city'}, inplace=True)
    local['is_local_holiday'] = 1

    events = holidays_clean[holidays_clean['type'] == 'Event'][['date']].drop_duplicates()
    events['is_event'] = 1

    # All holiday dates for proximity computation
    all_holiday_dates = sorted(holidays_clean['date'].unique())

    return national, regional, local, events, all_holiday_dates


def merge_holidays(df, national, regional, local, events):
    """Merge holiday flags onto the main dataframe."""
    df = df.merge(national, on='date', how='left')
    df['is_national_holiday'] = df['is_national_holiday'].fillna(0).astype(np.int8)

    df = df.merge(regional, on=['date', 'state'], how='left')
    df['is_regional_holiday'] = df['is_regional_holiday'].fillna(0).astype(np.int8)

    df = df.merge(local, on=['date', 'city'], how='left')
    df['is_local_holiday'] = df['is_local_holiday'].fillna(0).astype(np.int8)

    df = df.merge(events, on='date', how='left')
    df['is_event'] = df['is_event'].fillna(0).astype(np.int8)

    df['is_any_holiday'] = (
        (df['is_national_holiday'] == 1) |
        (df['is_regional_holiday'] == 1) |
        (df['is_local_holiday'] == 1)
    ).astype(np.int8)

    return df


def add_holiday_proximity(df, all_holiday_dates):
    """Add days-to-nearest-holiday and days-since-last-holiday features."""
    print("  Computing holiday proximity features...")
    holiday_set = pd.to_datetime(all_holiday_dates)

    dates = df['date'].unique()
    date_proximity = {}

    for d in dates:
        diffs = (holiday_set - d).days
        # Days to next holiday
        future = diffs[diffs > 0]
        days_to_next = int(future.min()) if len(future) > 0 else 30
        # Days since last holiday
        past = diffs[diffs < 0]
        days_since_last = int(abs(past.max())) if len(past) > 0 else 30
        date_proximity[d] = (min(days_to_next, 30), min(days_since_last, 30))

    df['days_to_holiday'] = df['date'].map(lambda x: date_proximity[x][0]).astype(np.int8)
    df['days_since_holiday'] = df['date'].map(lambda x: date_proximity[x][1]).astype(np.int8)
    return df


def preprocess_earthquake(df):
    """Flag 2016 Ecuador earthquake impact periods."""
    eq_date = pd.Timestamp('2016-04-16')
    df['earthquake_impact'] = 0
    mask_spike = (df['date'] >= eq_date) & (df['date'] < eq_date + pd.Timedelta(days=14))
    df.loc[mask_spike, 'earthquake_impact'] = 2
    mask_recovery = (df['date'] >= eq_date + pd.Timedelta(days=14)) & (df['date'] < eq_date + pd.Timedelta(days=60))
    df.loc[mask_recovery, 'earthquake_impact'] = 1
    df['earthquake_impact'] = df['earthquake_impact'].astype(np.int8)
    return df


# ============================================================================
# 3. FEATURE ENGINEERING
# ============================================================================

def add_calendar_features(df):
    """Extract rich calendar/temporal features."""
    df['year'] = df['date'].dt.year.astype(np.int16)
    df['month'] = df['date'].dt.month.astype(np.int8)
    df['day'] = df['date'].dt.day.astype(np.int8)
    df['dayofweek'] = df['date'].dt.dayofweek.astype(np.int8)
    df['dayofyear'] = df['date'].dt.dayofyear.astype(np.int16)
    df['weekofyear'] = df['date'].dt.isocalendar().week.astype(np.int8)
    df['quarter'] = df['date'].dt.quarter.astype(np.int8)

    df['is_weekend'] = (df['dayofweek'] >= 5).astype(np.int8)
    df['is_month_start'] = df['date'].dt.is_month_start.astype(np.int8)
    df['is_month_end'] = df['date'].dt.is_month_end.astype(np.int8)

    # Week of month (1-5)
    df['week_of_month'] = ((df['day'] - 1) // 7 + 1).astype(np.int8)

    # Payday features: Ecuador public sector pays on 15th and last day of month
    df['is_payday'] = ((df['day'] == 15) | (df['is_month_end'] == 1)).astype(np.int8)

    # Days to next payday (vectorized, no apply)
    days_in_month = df['date'].dt.days_in_month
    df['days_to_payday'] = np.where(
        df['day'] <= 15,
        15 - df['day'],
        days_in_month - df['day']
    ).astype(np.int8)

    # Cyclical encoding
    df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7).astype(np.float32)
    df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7).astype(np.float32)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12).astype(np.float32)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12).astype(np.float32)
    df['doy_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365).astype(np.float32)
    df['doy_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365).astype(np.float32)

    return df


def add_lag_and_rolling_features(df):
    """
    Add lag features and GROUP-AWARE rolling statistics.
    Minimum safe lag = 16 days (test gap).
    """
    print("  Computing lag & rolling features...")

    df = df.sort_values(['store_nbr', 'family', 'date']).reset_index(drop=True)

    group_cols = ['store_nbr', 'family']
    grouped = df.groupby(group_cols)

    # --- Sales lag features ---
    lag_days = [16, 17, 18, 19, 20, 21, 22, 23, 28, 35, 42, 49, 56]
    for lag in lag_days:
        df[f'sales_lag_{lag}'] = grouped['sales'].shift(lag).astype(np.float32)

    # --- GROUP-AWARE Rolling statistics on lagged sales ---
    # Use .transform() with rolling to stay within groups
    shifted_sales = grouped['sales'].shift(16)

    # Create a helper column for group-aware rolling
    df['_shifted_sales'] = shifted_sales

    for window in [7, 14, 21, 28]:
        df[f'sales_rmean_{window}'] = (
            df.groupby(group_cols)['_shifted_sales']
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
            .astype(np.float32)
        )

    for window in [7, 14, 28]:
        df[f'sales_rstd_{window}'] = (
            df.groupby(group_cols)['_shifted_sales']
            .transform(lambda x: x.rolling(window, min_periods=1).std())
            .astype(np.float32)
        )
        df[f'sales_rmedian_{window}'] = (
            df.groupby(group_cols)['_shifted_sales']
            .transform(lambda x: x.rolling(window, min_periods=1).median())
            .astype(np.float32)
        )

    # Min/Max
    df['sales_rmin_28'] = (
        df.groupby(group_cols)['_shifted_sales']
        .transform(lambda x: x.rolling(28, min_periods=1).min())
        .astype(np.float32)
    )
    df['sales_rmax_28'] = (
        df.groupby(group_cols)['_shifted_sales']
        .transform(lambda x: x.rolling(28, min_periods=1).max())
        .astype(np.float32)
    )

    # --- EWM (Exponentially Weighted Mean) features ---
    # Gives more weight to recent sales — strong signal for trend
    for span in [7, 14, 28]:
        df[f'sales_ewm_{span}'] = (
            df.groupby(group_cols)['_shifted_sales']
            .transform(lambda x: x.ewm(span=span, min_periods=1).mean())
            .astype(np.float32)
        )

    df.drop(columns=['_shifted_sales'], inplace=True)

    # --- Day-of-week mean sales per store-family ---
    # Average sales on this weekday for this store-family (using lagged data)
    df['_dow'] = df['date'].dt.dayofweek
    # Use lag-16 shifted sales grouped by store, family, and day-of-week
    shifted_for_dow = grouped['sales'].shift(16)
    df['_shifted_for_dow'] = shifted_for_dow

    dow_means = (
        df.groupby(['store_nbr', 'family', '_dow'])['_shifted_for_dow']
        .transform(lambda x: x.expanding(min_periods=1).mean())
        .astype(np.float32)
    )
    df['sales_dow_mean'] = dow_means
    df.drop(columns=['_dow', '_shifted_for_dow'], inplace=True)

    # --- Onpromotion lags ---
    for lag in [16, 21, 28]:
        df[f'promo_lag_{lag}'] = grouped['onpromotion'].shift(lag).astype(np.float32)

    # Group-aware rolling promotion mean
    df['_shifted_promo'] = grouped['onpromotion'].shift(16)
    for window in [7, 14, 28]:
        df[f'promo_rmean_{window}'] = (
            df.groupby(group_cols)['_shifted_promo']
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
            .astype(np.float32)
        )
    # Promotion change: current vs recent average
    df['promo_change'] = (df['onpromotion'] - df['promo_rmean_14']).astype(np.float32)

    df.drop(columns=['_shifted_promo'], inplace=True)

    # --- Zero sales indicator ---
    shifted_sales2 = grouped['sales'].shift(16)
    df['_shifted_zero'] = (shifted_sales2 == 0).astype(np.float32)
    df['zero_sales_count_28'] = (
        df.groupby(group_cols)['_shifted_zero']
        .transform(lambda x: x.rolling(28, min_periods=1).sum())
        .astype(np.float32)
    )
    df.drop(columns=['_shifted_zero'], inplace=True)

    # --- Sales velocity / trend ---
    # Difference between recent and older lag means
    df['sales_trend_short'] = (df['sales_lag_16'] - df['sales_lag_28']).astype(np.float32)
    df['sales_trend_long'] = (df['sales_rmean_7'] - df['sales_rmean_28']).astype(np.float32)

    return df


def add_transaction_features(df, transactions):
    """Merge transaction data and create lagged transaction features."""
    print("  Computing transaction features...")

    df = df.merge(transactions, on=['date', 'store_nbr'], how='left')
    df['transactions'] = df['transactions'].fillna(0).astype(np.float32)

    df = df.sort_values(['store_nbr', 'family', 'date']).reset_index(drop=True)

    group_cols = ['store_nbr', 'family']
    grouped = df.groupby(group_cols)

    # Transaction lags
    for lag in [16, 21, 28]:
        df[f'txn_lag_{lag}'] = grouped['transactions'].shift(lag).astype(np.float32)

    # Group-aware rolling mean transactions
    df['_shifted_txn'] = grouped['transactions'].shift(16)
    for window in [7, 14, 28]:
        df[f'txn_rmean_{window}'] = (
            df.groupby(group_cols)['_shifted_txn']
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
            .astype(np.float32)
        )
    df.drop(columns=['_shifted_txn'], inplace=True)

    return df


def add_store_family_agg_features(df):
    """Aggregate features at store-family and family level."""
    print("  Computing store-family aggregation features...")

    group_cols = ['store_nbr', 'family']
    grouped = df.groupby(group_cols)

    # Expanding mean of lagged sales
    shifted = grouped['sales'].shift(16)
    df['_shifted_expand'] = shifted
    df['sf_expand_mean'] = (
        df.groupby(group_cols)['_shifted_expand']
        .transform(lambda x: x.expanding(min_periods=1).mean())
        .astype(np.float32)
    )

    # Expanding mean onpromotion
    shifted_promo = grouped['onpromotion'].shift(16)
    df['_shifted_promo_expand'] = shifted_promo
    df['sf_promo_expand_mean'] = (
        df.groupby(group_cols)['_shifted_promo_expand']
        .transform(lambda x: x.expanding(min_periods=1).mean())
        .astype(np.float32)
    )

    df.drop(columns=['_shifted_expand', '_shifted_promo_expand'], inplace=True)

    return df


# ============================================================================
# 4. ENCODING
# ============================================================================

def encode_categoricals(train, test):
    """Encode categorical features with LabelEncoder."""
    cat_features = ['family', 'city', 'state', 'type']
    encoders = {}

    for cat in cat_features:
        le = LabelEncoder()
        combined = pd.concat([train[cat], test[cat]]).astype(str)
        le.fit(combined)
        train[cat + '_encoded'] = le.transform(train[cat].astype(str)).astype(np.int16)
        test[cat + '_encoded'] = le.transform(test[cat].astype(str)).astype(np.int16)
        encoders[cat] = le

    return train, test, encoders


# ============================================================================
# 5. MODEL TRAINING — 3-Model Ensemble per Family
# ============================================================================

def get_feature_columns(df):
    """Return the list of feature columns for modeling."""
    exclude_cols = {
        'id', 'date', 'sales', 'family', 'city', 'state', 'type',
        'family_orig', 'transactions'  # transactions=0 for all test rows
    }
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in [
        np.float32, np.float64, np.int8, np.int16, np.int32, np.int64, float, int
    ]]
    return feature_cols


def train_per_family(train_df, test_df, families):
    """
    Train 3-model ensemble per product family:
    - LightGBM (deep, more trees)
    - LightGBM (shallow, regularized — diversity)
    - XGBoost

    Each model: find best iterations via val, retrain on full data, predict test.
    """
    print("=" * 60)
    print("TRAINING PER-FAMILY MODELS (3-model ensemble)")
    print("=" * 60)

    val_split_date = train_df['date'].max() - pd.Timedelta(days=15)

    all_val_preds = []
    all_val_true = []
    test_predictions = np.zeros(len(test_df))

    feature_cols = get_feature_columns(train_df)
    print(f"  Using {len(feature_cols)} features")
    print(f"  Validation split: train < {val_split_date.date()}, val >= {val_split_date.date()}")

    family_scores = []
    start_time = time.time()

    # Model configs for diversity
    lgb_config_1 = dict(  # Deep model
        n_estimators=2000, learning_rate=0.02, max_depth=8, num_leaves=127,
        subsample=0.75, colsample_bytree=0.75, reg_alpha=0.05, reg_lambda=0.05,
        min_child_samples=15, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_config_2 = dict(  # Shallow regularized model (diversity)
        n_estimators=2000, learning_rate=0.05, max_depth=5, num_leaves=31,
        subsample=0.85, colsample_bytree=0.85, reg_alpha=0.3, reg_lambda=0.3,
        min_child_samples=30, random_state=123, n_jobs=-1, verbose=-1,
    )
    xgb_config = dict(
        n_estimators=2000, learning_rate=0.02, max_depth=7,
        subsample=0.75, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=0.1,
        min_child_weight=5, random_state=42, n_jobs=-1,
        eval_metric='rmse', early_stopping_rounds=50, verbosity=0,
    )

    for i, family in enumerate(families):
        family_train = train_df[train_df['family_orig'] == family].copy()
        family_test = test_df[test_df['family_orig'] == family].copy()

        if len(family_train) == 0 or len(family_test) == 0:
            continue

        tr_mask = family_train['date'] < val_split_date
        vl_mask = family_train['date'] >= val_split_date

        X_tr = family_train.loc[tr_mask, feature_cols]
        y_tr = np.log1p(family_train.loc[tr_mask, 'sales'].clip(lower=0))
        X_vl = family_train.loc[vl_mask, feature_cols]
        y_vl = np.log1p(family_train.loc[vl_mask, 'sales'].clip(lower=0))
        X_full = family_train[feature_cols]
        y_full = np.log1p(family_train['sales'].clip(lower=0))
        X_te = family_test[feature_cols]

        if len(X_tr) == 0 or len(X_vl) == 0:
            continue

        for df_temp in [X_tr, X_vl, X_te, X_full]:
            df_temp.replace([np.inf, -np.inf], np.nan, inplace=True)

        val_preds_list = []
        test_preds_list = []
        weights = [0.4, 0.3, 0.3]  # lgb1, lgb2, xgb

        # ---- Model 1: LightGBM (deep) ----
        m1 = lgb.LGBMRegressor(**lgb_config_1)
        m1.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)],
               callbacks=[lgb.early_stopping(50, verbose=False)])
        val_preds_list.append(m1.predict(X_vl))
        best_iter_1 = m1.best_iteration_ if hasattr(m1, 'best_iteration_') else 500
        del m1; gc.collect()

        m1f = lgb.LGBMRegressor(**{**lgb_config_1, 'n_estimators': best_iter_1})
        m1f.fit(X_full, y_full)
        test_preds_list.append(m1f.predict(X_te))
        del m1f; gc.collect()

        # ---- Model 2: LightGBM (shallow/regularized) ----
        m2 = lgb.LGBMRegressor(**lgb_config_2)
        m2.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)],
               callbacks=[lgb.early_stopping(50, verbose=False)])
        val_preds_list.append(m2.predict(X_vl))
        best_iter_2 = m2.best_iteration_ if hasattr(m2, 'best_iteration_') else 300
        del m2; gc.collect()

        m2f = lgb.LGBMRegressor(**{**lgb_config_2, 'n_estimators': best_iter_2})
        m2f.fit(X_full, y_full)
        test_preds_list.append(m2f.predict(X_te))
        del m2f; gc.collect()

        # ---- Model 3: XGBoost ----
        m3 = xgb.XGBRegressor(**xgb_config)
        m3.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], verbose=False)
        val_preds_list.append(m3.predict(X_vl))
        best_iter_3 = (m3.best_iteration + 1) if hasattr(m3, 'best_iteration') else 500
        del m3; gc.collect()

        xgb_final_config = {k: v for k, v in xgb_config.items()
                            if k not in ('early_stopping_rounds', 'eval_metric')}
        xgb_final_config['n_estimators'] = best_iter_3
        m3f = xgb.XGBRegressor(**xgb_final_config)
        m3f.fit(X_full, y_full)
        test_preds_list.append(m3f.predict(X_te))
        del m3f; gc.collect()

        # ---- Weighted Ensemble ----
        val_pred = sum(w * p for w, p in zip(weights, val_preds_list))
        test_pred = sum(w * p for w, p in zip(weights, test_preds_list))

        all_val_preds.extend(val_pred.tolist())
        all_val_true.extend(y_vl.values.tolist())

        test_idx = family_test.index
        test_predictions[test_idx] = test_pred

        family_rmsle = np.sqrt(np.mean((val_pred - y_vl.values) ** 2))
        family_scores.append((family, family_rmsle))

        if (i + 1) % 5 == 0 or (i + 1) == len(families):
            elapsed = time.time() - start_time
            print(f"  [{i+1}/{len(families)}] '{family}' "
                  f"(val RMSLE: {family_rmsle:.5f}) [{elapsed:.0f}s]")

        del family_train, family_test, X_tr, y_tr, X_vl, y_vl, X_full, y_full, X_te
        gc.collect()

    all_val_preds = np.array(all_val_preds)
    all_val_true = np.array(all_val_true)
    overall_rmsle = np.sqrt(np.mean((all_val_preds - all_val_true) ** 2))

    print(f"\n{'=' * 60}")
    print(f"OVERALL VALIDATION RMSLE: {overall_rmsle:.5f}")
    print(f"{'=' * 60}")

    family_scores.sort(key=lambda x: x[1], reverse=True)
    print("\nTop 5 worst families:")
    for fam, score in family_scores[:5]:
        print(f"  {fam}: {score:.5f}")
    print("Top 5 best families:")
    for fam, score in family_scores[-5:]:
        print(f"  {fam}: {score:.5f}")

    return test_predictions


# ============================================================================
# 6. POST-PROCESSING
# ============================================================================

def postprocess_predictions(preds, test_df, train_df):
    """Inverse log transform, clip, diagnostics."""
    print("\nPost-processing predictions...")

    preds = np.expm1(preds)
    preds = np.clip(preds, a_min=0, a_max=None)

    print(f"  Stats: min={preds.min():.2f}, max={preds.max():.2f}, "
          f"mean={preds.mean():.2f}, median={np.median(preds):.2f}")
    print(f"  Zeros: {(preds == 0).sum()} / {len(preds)}")

    return preds


# ============================================================================
# 7. MAIN PIPELINE
# ============================================================================

def main():
    total_start = time.time()

    train, test, stores, oil, holidays, transactions = load_data()

    print("\n" + "=" * 60)
    print("PREPROCESSING")
    print("=" * 60)

    print("  Processing oil prices...")
    oil = preprocess_oil(oil)

    print("  Processing holidays...")
    national, regional, local, events, all_holiday_dates = preprocess_holidays(holidays, stores)

    print("  Merging store metadata...")
    train = train.merge(stores, on='store_nbr', how='left')
    test = test.merge(stores, on='store_nbr', how='left')

    print("  Merging oil prices...")
    train = train.merge(oil, on='date', how='left')
    test = test.merge(oil, on='date', how='left')
    for col in [c for c in oil.columns if c != 'date']:
        train[col] = train[col].ffill().bfill().astype(np.float32)
        test[col] = test[col].ffill().bfill().astype(np.float32)

    print("  Merging holidays...")
    train = merge_holidays(train, national, regional, local, events)
    test = merge_holidays(test, national, regional, local, events)

    print("  Adding holiday proximity features...")
    train = add_holiday_proximity(train, all_holiday_dates)
    test = add_holiday_proximity(test, all_holiday_dates)

    print("  Adding earthquake features...")
    train = preprocess_earthquake(train)
    test = preprocess_earthquake(test)

    # Keep original family for per-family training
    train['family_orig'] = train['family'].copy()
    test['family_orig'] = test['family'].copy()

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    print("  Adding calendar features...")
    train = add_calendar_features(train)
    test = add_calendar_features(test)

    print("  Preparing combined dataframe for lag computation...")
    test['sales'] = np.nan
    combined = pd.concat([train, test], ignore_index=True)
    combined = combined.sort_values(['store_nbr', 'family', 'date']).reset_index(drop=True)

    combined = add_lag_and_rolling_features(combined)
    combined = add_transaction_features(combined, transactions)
    combined = add_store_family_agg_features(combined)

    gc.collect()

    print("  Splitting back into train/test...")
    train_processed = combined[combined['sales'].notna()].copy()
    test_processed = combined[combined['sales'].isna()].copy()
    del combined; gc.collect()

    print(f"  Train processed: {train_processed.shape}")
    print(f"  Test processed: {test_processed.shape}")

    # Drop early rows with insufficient lag history
    cutoff_date = pd.Timestamp('2014-01-01')
    n_before = len(train_processed)
    train_processed = train_processed[train_processed['date'] >= cutoff_date]
    print(f"  Dropped {n_before - len(train_processed)} early rows (before {cutoff_date.date()})")

    print("  Encoding categoricals...")
    train_processed, test_processed, encoders = encode_categoricals(train_processed, test_processed)

    test_processed = test_processed.reset_index(drop=True)

    families = sorted(train_processed['family_orig'].unique())
    print(f"\n  Number of product families: {len(families)}")

    test_preds = train_per_family(train_processed, test_processed, families)
    test_preds = postprocess_predictions(test_preds, test_processed, train_processed)

    print("\nSaving submission...")
    submission = pd.DataFrame({
        'id': test_processed['id'].astype(int),
        'sales': test_preds
    })
    submission = submission.sort_values('id').reset_index(drop=True)
    submission.to_csv('submission.csv', index=False)

    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 60}")
    print(f"DONE! Total time: {total_elapsed:.0f}s")
    print(f"Submission saved to submission.csv ({len(submission)} rows)")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
