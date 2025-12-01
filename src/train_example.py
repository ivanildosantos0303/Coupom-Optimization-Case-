"""
Example script to train and save X-Learner model.

This script demonstrates how to use the train_xlearner module to train
and save an X-Learner model with automatic feature engineering.
"""

import os
import pandas as pd
from train_xlearner import train_and_save_xlearner
from sklearn.model_selection import train_test_split


def main():
    df = pd.read_csv("../../processed/processed_data.csv")
    
    numerical_features = [
        "age", "credit_card_limit", "discount_value", "min_value", "duration",
        "pre_txn_count", "pre_total_spent", "pre_avg_basket", "pre_p75", "pre_max_spend",
        "pre_last_tx_delta", "past_offer_count", "past_discount_offers",
        "past_viewed_count", "past_converted_count", "first_purchase_time", "t_received"
    ]
    
    categorical_features = ["offer_type", "gender", "last_offer_type"]
    
    df_train, df_test = train_test_split(
        df, test_size=0.2, random_state=42
    )
    
    os.makedirs('../../models', exist_ok=True)
    
    model = train_and_save_xlearner(
        df_train=df_train,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        model_path='../../models/xlearner_model.pkl',
        n_estimators_base=300,
        learning_rate_base=0.05,
        max_depth_base=3,
        subsample_base=0.8,
        n_estimators_propensity=100,
        learning_rate_propensity=0.05,
        max_depth_propensity=3,
        subsample_propensity=0.8,
        random_state=42
    )
    
    uplift_scores = model.predict(df=df_test)


if __name__ == "__main__":
    main()
