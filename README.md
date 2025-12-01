# Uplift Modeling for Coupon Distribution Optimization - iFood Case

**Author:** Ivanildo Santos

## Problem Description

To increase customer engagement, companies use coupons sent through various marketing channels. This strategy not only attracts customers to a service but can also establish a long-term relationship, increasing the probability of transforming occasional customers into recurring consumers.

However, having an efficient offer distribution strategy is a considerable challenge due to multiple aspects involved:

- Different types of offers available (BOGO, discount, informational)
- Various marketing channels (web, email, mobile, social)
- Varied customer consumption profiles
- Timing of offer delivery

The challenge is to optimize the distribution of coupons and offers to iFood customers by determining **which offer to send to each customer** to maximize engagement and conversion while minimizing costs.

## Solution Proposal

This project implements an **X-Learner** uplift modeling approach to predict the incremental effect (uplift) of sending offers to customers. Unlike traditional classification models that predict purchase probability, uplift models identify customers who are most likely to be **persuaded** by the offer - those who wouldn't purchase without the offer but will purchase with it.

### Why X-Learner?

The X-Learner algorithm is particularly suited for this problem because:

1. **Heterogeneous Treatment Effects**: It captures that different customers respond differently to offers
2. **Robust to Imbalanced Treatment**: Works well even when treatment groups are imbalanced (80% treated vs 20% control in our dataset)
3. **Flexible**: Can use any base learner (we use LightGBM for efficiency)
4. **Interpretable**: Provides clear uplift scores for targeting decisions

### Key Difference from Traditional Models

- **Traditional Classifier (LGBM Baseline)**: Targets customers with highest purchase probability regardless of treatment
- **X-Learner**: Targets customers with highest **incremental effect** from treatment (uplift)

In uplift scenarios, the best customers for targeting are those who respond positively to the offer (persuadables), not those who convert anyway (sure things).

## Main Findings

### Dataset Overview

- **Total samples**: 46,730 customer-offer interactions
- **Treatment rate**: 80.09% received offers (Bogo and Discount)
- **Overall purchase rate**: 76.57%
- **Control purchase rate**: 58.48%
- **Treatment purchase rate**: 81.07%
- **Average uplift**: ~22.6% (treatment effect)

### Customer Segmentation

The model identifies distinct customer segments:

- **Persuadables** (>5% uplift): 10.0% of customers - Best targets for offers
- **Sleeping Dogs** (<-2% uplift): 0.7% of customers - Should avoid sending offers
- **Sure Things**: Customers who convert regardless of treatment
- **Lost Causes**: Low conversion probability even with offers
- **Neutral**: Moderate uplift (88.5% of customers)

### Key Insights

1. **Heterogeneous Response**: Customers show significant variation in response to offers (uplift std dev: 0.0358)
2. **Targeting Efficiency**: Top decile shows 27.6% uplift vs 23.6% average, demonstrating strong targeting potential with QINI coefficient of 1,595
3. **Cost Optimization**: By targeting only high-uplift customers, we can reduce offer costs while maintaining or increasing conversions

## Performance Metrics

### X-Learner Model Performance

- **QINI Coefficient**: 1,595
- **AUUC (Area Under Uplift Curve)**: 1,595
- **Top Decile Uplift**: 27.6% (vs 23.6% average)
- **Top 20% Uplift**: 23.1%
- **Top Quartile Uplift**: 23.0%
- **Bottom Quartile Uplift**: 26.1%
- **Contrast (Top-Bottom)**: -3.1 percentage points
- **Improvement over Random Targeting**: +17.2%

### Cumulative Gain Curve

The cumulative gain curve is a key metric for evaluating uplift models. It shows the cumulative incremental gain (uplift) achieved as we target customers ranked by their predicted uplift scores, from highest to lowest.

#### Understanding the Curve

- **X-axis**: Number of customers targeted (sorted by predicted uplift score, highest first)
- **Y-axis**: Cumulative incremental gain - the sum of incremental conversions achieved by targeting customers up to that point
- **Interpretation**: A steeper curve indicates better model performance - the model is successfully identifying customers with high incremental treatment effects early in the ranking

#### How to Read the Curve

1. **Steep initial slope**: Indicates the model correctly identifies high-uplift customers at the top of the ranking
2. **QINI Coefficient (Area under the curve)**: Larger area means better overall targeting performance. The QINI coefficient measures the cumulative incremental gain achieved by targeting customers in order of predicted uplift.
3. **Comparison with baselines**: Shows how much better the model performs compared to random targeting or alternative approaches

#### Business Implications

- **Efficiency**: By targeting customers in order of predicted uplift, we maximize incremental conversions with minimal targeting
- **Cost optimization**: The curve helps determine the optimal number of customers to target to maximize ROI
- **Model validation**: A curve that stays above baselines demonstrates the model's value in identifying persuadable customers

The cumulative gain curve demonstrates the superior performance of the X-Learner model compared to baseline approaches:

![Cumulative Gain Curve](src/imgs/cumulative_gain_curve.png)


### Comparison with Baseline

The X-Learner outperforms a traditional LGBM classifier:

- **X-Learner**: QINI Coefficient = 1,595, Top Decile Uplift = 27.6%
- **LGBM Baseline**: QINI Coefficient = 1,495, Top Decile Uplift = 11.0%
- **Result**: X-Learner provides better targeting with 6.7% higher QINI coefficient and 2.5x better top decile uplift, enabling more cost-effective offer distribution

### Business Impact

With the following assumptions:
- **Cost per offer**: $0.50
- **Average revenue per conversion**: $11.71

The model enables:
- **Targeted Campaigns**: Focus on top 10% of customers showing 27.6% uplift
- **Cost Reduction**: Avoid sending offers to "sleeping dogs" and low-uplift segments
- **ROI Optimization**: Maximize return on marketing investment with QINI coefficient of 1,595

## Model Architecture

The X-Learner consists of 5 models:

1. **model_t**: Predicts E[Y|X,T=1] (outcome given treatment)
2. **model_c**: Predicts E[Y|X,T=0] (outcome given control)
3. **model_g1**: Predicts treatment effect for treated group
4. **model_g0**: Predicts treatment effect for control group
5. **model_propensity**: Predicts P(T=1|X) (propensity score)

Final uplift prediction: `tau(X) = p(X) * tau0(X) + (1-p(X)) * tau1(X)`

## Features Used

### Numerical Features

#### Demographics
- **`age`** (int): Customer age at account creation. Older customers tend to show higher treatment response.
- **`credit_card_limit`** (float): Registered credit card spending limit. Higher limits correlate with better offer response and indicate higher-value customers.

#### Offer Characteristics
- **`discount_value`** (int): Monetary value of the discount offered (e.g., $5, $10, $20). Higher discounts generally increase conversion probability.
- **`min_value`** (int): Minimum purchase amount required to activate the offer. Higher minimums may filter for higher-value customers.
- **`duration`** (int): Number of days the offer is valid. Longer durations provide more time for customers to complete the offer.

#### Pre-Period Behavior (Historical Purchase Patterns)
These features capture customer behavior **before** receiving the current offer, providing baseline purchase propensity:

- **`pre_txn_count`** (int): Total number of transactions made in the pre-period. **Strongest predictor** - customers with more transactions show higher uplift.
- **`pre_total_spent`** (float): Total amount spent in the pre-period. Indicates spending capacity and engagement level.
- **`pre_avg_basket`** (float): Average transaction value in the pre-period. Measures typical purchase size.
- **`pre_p75`** (float): 75th percentile of transaction values in the pre-period. Captures high-value purchase behavior (more robust than max).
- **`pre_max_spend`** (float): Maximum single transaction value in the pre-period. Identifies peak spending capacity.
- **`pre_last_tx_delta`** (int): Days since last transaction before receiving the offer. Longer gaps may indicate churn risk or re-engagement opportunity.

#### Past Offer History (Previous Offer Interactions)
These features capture how customers have responded to previous offers:

- **`past_offer_count`** (int): Total number of offers received in the past. More offers indicate higher engagement with the platform.
- **`past_discount_offers`** (int): Number of discount-type offers previously received. Measures familiarity with discount offers.
- **`past_viewed_count`** (int): Number of past offers that were viewed by the customer. Indicates engagement level.
- **`past_converted_count`** (int): Number of past offers that resulted in conversions. **Strong predictor** - past conversion behavior predicts future response.

### Categorical Features

- **`offer_type`** (string): Type of offer - **BOGO** (Buy One Get One), **discount** (percentage or fixed discount), or **informational** (no discount, just information). Different offer types may appeal to different customer segments.
- **`gender`** (string): Customer gender. Shows minimal differential impact in SHAP analysis but may be useful for segmentation.

#### Channel Features (Multi-Hot Encoded)
Binary features indicating which marketing channels were used to deliver the offer:

- **`channel_web`** (binary): Offer delivered via web platform
- **`channel_email`** (binary): Offer delivered via email
- **`channel_mobile`** (binary): Offer delivered via mobile app
- **`channel_social`** (binary): Offer delivered via social media

**Note:** Multiple channels can be active simultaneously (multi-hot encoding). Social and mobile channels show positive differential impact in SHAP analysis.

### Feature Importance Insights

Based on SHAP analysis, the most impactful features for predicting uplift are:

1. **Customer Behavior Features** (Highest Impact):
   - `pre_txn_count` - Number of past transactions
   - `credit_card_limit` - Spending capacity
   - `pre_last_tx_delta` - Recency of last purchase
   - `past_offer_count` - Past offer engagement

2. **Spending Patterns** (High Impact):
   - `pre_p75`, `pre_total_spent`, `pre_avg_basket`, `pre_max_spend` - Historical spending metrics

3. **Offer Characteristics** (Moderate Impact):
   - `discount_value`, `min_value`, `duration` - Show minimal differential impact but still important for absolute uplift

4. **Demographics** (Lower Impact):
   - `age` - Shows positive correlation
   - `gender` - Minimal impact

## Files Structure

```
ifood-case/
    |— raw/                          # Original data files
    |   |— offers.json               # Offer metadata
    |   |— profile.json              # Customer profiles
    |   \— transactions.json         # Transaction events
    |
    |— processed/                     # Processed data
    |   \— processed_data.csv         # Cleaned and feature-engineered dataset
    |
    |— src/                          # Source code
    |   |— train_xlearner.py         # X-Learner model implementation
    |   |— train_example.py          # Example training script
    |   |— inference_test_example.ipynb  # Inference example notebook
    |   |
    |   |— models/                   # Trained models
    |   |   \— xlearner_model.pkl    # Saved X-Learner model
    |
    |   |— imgs/                     # Visualization images
    |   |   |— cumulative_gain_curve.png      # Cumulative gain comparison plot
    |   |   \— shap_values_x_learner.png      # SHAP values analysis plot
    |
    |   \— utils/                     # Utility modules
    |       |— eval_functions.py     # Uplift evaluation metrics (QINI, AUUC, deciles)
    |       |— eval_pipeline.py      # Comprehensive evaluation pipeline
    |       |— visualization_functions.py  # Plotting and visualization functions
    |       |— transformations.py    # Feature engineering (channel encoding, outlier removal)
    |       \— nb21.py               # Causal inference utilities (elast, cumulative_gain)
    |
    |— 1_data_processing.ipynb       # Data processing notebook (PySpark)
    |— 2_modelling.ipynb             # Model training and evaluation notebook
    |— 3_tunning.ipynb               # Hyperparameter optimization notebook
    |
    |— presentation/                  # Presentation materials
    |   \— ifood_ivanildo_case_presentation.pdf
    |
    |— README.md                     # Project documentation
    \— requirements.txt              # Python dependencies
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Training a Model

```python
from train_xlearner import train_and_save_xlearner
import pandas as pd
from sklearn.model_selection import train_test_split

# Load processed data
df = pd.read_csv("./processed/processed_data.csv")

# Split data
df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)

# Define features
numerical_features = [
    "age", "credit_card_limit", "discount_value", "min_value", "duration",
    "pre_txn_count", "pre_total_spent", "pre_avg_basket", "pre_p75", 
    "pre_max_spend", "pre_last_tx_delta", "past_offer_count", 
    "past_discount_offers", "past_viewed_count", "past_converted_count"
]

categorical_features = ["offer_type", "gender"]

# Train and save model
model = train_and_save_xlearner(
    df_train=df_train,
    numerical_features=numerical_features,
    categorical_features=categorical_features,
    model_path='src/models/xlearner_model.pkl',
    n_estimators_base=300,
    learning_rate_base=0.05,
    max_depth_base=3,
    random_state=42
)
```

### Loading and Using a Model

```python
from train_xlearner import XLearner

# Load model
model = XLearner.load('src/models/xlearner_model.pkl')

# Predict uplift scores
df_test = pd.read_csv("./processed/processed_data.csv")
uplift_scores = model.predict(df=df_test)

# Rank customers by uplift
df_test['uplift_score'] = uplift_scores
df_test = df_test.sort_values('uplift_score', ascending=False)

# Target top 10% for offers
top_10_percent = df_test.head(int(len(df_test) * 0.1))
```

### Evaluation

```python
from src.utils.eval_pipeline import evaluate_model_comprehensive

results_df = pd.DataFrame({
    'uplift_score': uplift_scores,
    'treatment': df_test['treatment'],
    'outcome': df_test['made_purchase']
})

evaluation = evaluate_model_comprehensive(
    results_df=results_df,
    model_name='X-Learner',
    cost_per_offer=0.5,
    avg_revenue_per_conversion=3.71,
    plot_curves=True
)
```

## Hyperparameter Tuning

The notebook `3_tunning.ipynb` includes comprehensive hyperparameter optimization using Optuna:

- **Base models** (treatment/control): 200 trials each
- **Second-stage models** (g1/g0): 50 trials each
- **Propensity model**: 50 trials
- **LGBM baseline**: 200 trials for comparison

## Hyperparameters

- `n_estimators_base`: Number of trees for base models (default: 300)
- `learning_rate_base`: Learning rate for base models (default: 0.05)
- `max_depth_base`: Max depth for base models (default: 3)
- `subsample_base`: Subsample ratio for base models (default: 0.8)
- `n_estimators_propensity`: Number of trees for propensity model (default: 100)
- `learning_rate_propensity`: Learning rate for propensity model (default: 0.05)
- `max_depth_propensity`: Max depth for propensity model (default: 3)
- `subsample_propensity`: Subsample ratio for propensity model (default: 0.8)
- `random_state`: Random seed (default: 42)

## Model Interpretability

Understanding which features drive uplift predictions is crucial for business insights and model trust. The project includes a comprehensive interpretability pipeline that analyzes feature importance and model behavior.

### Feature Importance Analysis

The interpretability pipeline provides:

1. **Treatment vs Control Feature Importance**: Identifies which features are most important for predicting outcomes in each group
2. **Differential Importance**: Highlights features that drive uplift (difference between treatment and control importance)
3. **Top Uplift Drivers**: Lists the features that most strongly influence incremental treatment effects

### Using the Interpretability Pipeline

```python
from src.utils.eval_pipeline import interpretability_pipeline
from train_xlearner import XLearner

# Load trained model
model = XLearner.load('src/models/xlearner_model.pkl')

# Get base models (if available)
# Note: You may need to train the model first to access base models
model_t = model.model_t  # Treatment group model
model_c = model.model_c  # Control group model

# Run interpretability analysis
interpretability_results = interpretability_pipeline(
    model_t=model_t,
    model_c=model_c,
    feature_names=model.feature_names,
    X_train=X_train,
    y_train=y_train,
    T_train=T_train,
    top_n=15,
    plot_importance=True,
    plot_shap=False  # Set to True if shap library is installed
)

# Access results
top_uplift_drivers = interpretability_results['top_uplift_drivers']
feature_importance_df = interpretability_results['feature_importance']
```

### SHAP Values Analysis

SHAP (SHapley Additive exPlanations) values provide detailed insights into how each feature contributes to the differential impact between treatment and control groups:

![SHAP Difference Plot](src/imgs/shap_values_x_learner.png)

**Key Findings from SHAP Analysis:**

1. **Most Impactful Features for Uplift:**
   - **`pre_txn_count`**: Customers with higher transaction counts show stronger positive response to treatment
   - **`credit_card_limit`**: Higher credit limits correlate with better treatment response
   - **`pre_last_tx_delta`**: Longer time since last transaction indicates higher persuadability
   - **`past_offer_count`**: Customers with more past offer interactions respond better to new offers

2. **Behavioral Patterns:**
   - **Pre-period spending metrics** (`pre_p75`, `pre_total_spent`, `pre_avg_basket`, `pre_max_spend`): Higher historical spending indicates stronger treatment effect
   - **Past engagement** (`past_converted_count`, `past_discount_offers`): Previous positive interactions predict better response

3. **Channel Effects:**
   - **Social and mobile channels** show positive differential impact
   - Channel preferences help identify optimal communication methods

4. **Offer Characteristics:**
   - **Discount value** and **duration** positively influence treatment response
   - Higher minimum values correlate with better targeting

5. **Demographics:**
   - **Age** shows positive correlation with treatment response (older customers more responsive)
   - **Gender** shows minimal differential impact

## Model Monitoring

Effective model monitoring is crucial for maintaining model performance in production and ensuring business value. This section outlines key monitoring strategies and metrics for uplift models.

#### Monitoring Suggested Components

1. **Performance Dashboard**
   - QINI coefficient trend over time
   - Top decile uplift tracking
   - Model comparison metrics (if multiple models in production)

2. **Business Impact Dashboard**
   - ROI trends
   - Incremental conversions achieved
   - Revenue impact from targeting
   - Cost efficiency metrics

3. **Data Quality Dashboard**
   - Feature distribution comparisons (training vs. production)
   - Missing data rates
   - Outlier detection alerts (currently cap used)
   - Treatment/control balance monitoring

4. **Alerting System**
   - **Performance Degradation**: Alert when QINI drops below threshold (e.g., 10% decrease)
   - **Data Drift**: Alert when feature distributions shift significantly (KS test p-value < 0.05)
   - **Business Impact**: Alert when ROI drops below acceptable threshold
   - **System Health**: Alert on prediction errors.

### A/B Testing Framework

#### Continuous Validation
- Maintain holdout control group (10-20% of population)
- Compare model predictions to random targeting
- Track incremental lift achieved by model

#### Model Comparison
- Run parallel models (e.g., X-Learner vs. baseline) on different segments
- Compare business metrics (ROI, conversions) between models
- Use statistical significance tests (t-test, bootstrap) for comparisons

## Notes

- Ensure feature preparation is consistent between training and inference
- The model uses LightGBM internally for efficiency
- Model is saved as a pickle file (.pkl)
- Feature names are stored with the model for reference
- The model handles feature engineering automatically (channel encoding, outlier removal)
- For interpretability analysis, ensure you have access to the base models (model_t, model_c) from the trained X-Learner

## References

- X-Learner: [Künzel et al., 2019](https://arxiv.org/abs/1706.03461)
- Causal Inference for The Brave and True: https://matheusfacure.github.io/python-causality-handbook/
