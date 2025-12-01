"""
X-Learner Model Training and Serialization

This module provides functions to train and serialize the X-Learner uplift model.
"""

import numpy as np
import pandas as pd
import pickle
import os
from pathlib import Path
import lightgbm as lgb
from typing import Tuple, Dict, Optional, Callable, List
from transformations import encode_channels_multi_hot, remove_outliers_iqr


class XLearner:
    """
    X-Learner model for uplift modeling.
    
    The X-Learner algorithm:
    1. Trains base models: E[Y|X,T=1] and E[Y|X,T=0]
    2. Computes pseudo-outcomes D1 and D0
    3. Trains second-stage models g1 and g0 on pseudo-outcomes
    4. Trains propensity model p(X)
    5. Combines predictions: tau(X) = p(X) * tau0(X) + (1-p(X)) * tau1(X)
    """
    
    def __init__(
        self,
        n_estimators_base: int = 300,
        learning_rate_base: float = 0.05,
        max_depth_base: int = 3,
        subsample_base: float = 0.8,
        n_estimators_propensity: int = 100,
        learning_rate_propensity: float = 0.05,
        max_depth_propensity: int = 3,
        subsample_propensity: float = 0.8,
        random_state: int = 42
    ):
        """
        Initialize X-Learner model.
        
        Parameters:
        -----------
        n_estimators_base : int
            Number of trees for base models (treatment/control)
        learning_rate_base : float
            Learning rate for base models
        max_depth_base : int
            Max depth for base models
        subsample_base : float
            Subsample ratio for base models
        n_estimators_propensity : int
            Number of trees for propensity model
        learning_rate_propensity : float
            Learning rate for propensity model
        max_depth_propensity : int
            Max depth for propensity model
        subsample_propensity : float
            Subsample ratio for propensity model
        random_state : int
            Random seed
        """
        self.n_estimators_base = n_estimators_base
        self.learning_rate_base = learning_rate_base
        self.max_depth_base = max_depth_base
        self.subsample_base = subsample_base
        self.n_estimators_propensity = n_estimators_propensity
        self.learning_rate_propensity = learning_rate_propensity
        self.max_depth_propensity = max_depth_propensity
        self.subsample_propensity = subsample_propensity
        self.random_state = random_state
        
        self.model_t = None
        self.model_c = None
        self.model_g1 = None
        self.model_g0 = None
        self.model_propensity = None
        self.feature_names = None
        self.feature_engineering_params = None
        self.is_fitted = False
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        T: np.ndarray,
        feature_names: Optional[list] = None,
        feature_engineering_params: Optional[Dict] = None
    ):
        """
        Train X-Learner model.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix (n_samples, n_features) - must be numeric
        y : np.ndarray
            Outcome vector (n_samples,)
        T : np.ndarray
            Treatment assignment vector (n_samples,)
        feature_names : list, optional
            List of feature names
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        T = np.asarray(T).ravel()
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        self.feature_names = feature_names
        self.feature_engineering_params = feature_engineering_params
        
        treated_mask = (T == 1)
        control_mask = (T == 0)
        
        self.model_t = lgb.LGBMRegressor(
            n_estimators=self.n_estimators_base,
            learning_rate=self.learning_rate_base,
            max_depth=self.max_depth_base,
            subsample=self.subsample_base,
            random_state=self.random_state,
            verbose=-1
        )
        self.model_t.fit(X[treated_mask], y[treated_mask])
        
        self.model_c = lgb.LGBMRegressor(
            n_estimators=self.n_estimators_base,
            learning_rate=self.learning_rate_base,
            max_depth=self.max_depth_base,
            subsample=self.subsample_base,
            random_state=self.random_state,
            verbose=-1
        )
        self.model_c.fit(X[control_mask], y[control_mask])
        
        mu1_hat = self.model_t.predict(X)
        mu0_hat = self.model_c.predict(X)
        
        pseudo_outcome_treated = np.zeros_like(y, dtype=float)
        pseudo_outcome_treated[treated_mask] = y[treated_mask] - mu0_hat[treated_mask]
        
        pseudo_outcome_control = np.zeros_like(y, dtype=float)
        pseudo_outcome_control[control_mask] = mu1_hat[control_mask] - y[control_mask]
        
        self.model_g1 = lgb.LGBMRegressor(
            n_estimators=self.n_estimators_base,
            learning_rate=self.learning_rate_base,
            max_depth=self.max_depth_base,
            subsample=self.subsample_base,
            random_state=self.random_state,
            verbose=-1
        )
        self.model_g1.fit(X[treated_mask], pseudo_outcome_treated[treated_mask])
        
        self.model_g0 = lgb.LGBMRegressor(
            n_estimators=self.n_estimators_base,
            learning_rate=self.learning_rate_base,
            max_depth=self.max_depth_base,
            subsample=self.subsample_base,
            random_state=self.random_state,
            verbose=-1
        )
        self.model_g0.fit(X[control_mask], pseudo_outcome_control[control_mask])
        
        self.model_propensity = lgb.LGBMClassifier(
            n_estimators=self.n_estimators_propensity,
            learning_rate=self.learning_rate_propensity,
            max_depth=self.max_depth_propensity,
            subsample=self.subsample_propensity,
            random_state=self.random_state,
            verbose=-1
        )
        self.model_propensity.fit(X, T)
        
        self.is_fitted = True
    
    def predict(self, X: np.ndarray = None, df: pd.DataFrame = None) -> np.ndarray:
        """
        Predict uplift scores.
        
        Can accept either pre-processed array or raw dataframe.
        
        Parameters:
        -----------
        X : np.ndarray, optional
            Pre-processed feature matrix (n_samples, n_features)
        df : pd.DataFrame, optional
            Raw dataframe (will apply feature engineering if available)
        
        Returns:
        --------
        np.ndarray
            Uplift scores (n_samples,)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if df is not None:
            if self.feature_engineering_params is not None:
                df_processed, feature_cols = prepare_features(
                    df,
                    **self.feature_engineering_params
                )
                X = df_processed[feature_cols].values.astype(float)
            else:
                raise ValueError("Model was trained without feature engineering parameters. Provide pre-processed X array.")
        
        if X is None:
            raise ValueError("Must provide either X (array) or df (dataframe)")
        
        X = np.asarray(X)
        
        propensity_score = self.model_propensity.predict_proba(X)[:, 1]
        tau_treated = self.model_g1.predict(X)
        tau_control = self.model_g0.predict(X)
        
        uplift = propensity_score * tau_control + (1 - propensity_score) * tau_treated
        
        return uplift
    
    def save(self, filepath: str):
        """
        Save model to file.
        
        Parameters:
        -----------
        filepath : str
            Path to save model (should end with .pkl)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'model_t': self.model_t,
            'model_c': self.model_c,
            'model_g1': self.model_g1,
            'model_g0': self.model_g0,
            'model_propensity': self.model_propensity,
            'feature_names': self.feature_names,
            'hyperparameters': {
                'n_estimators_base': self.n_estimators_base,
                'learning_rate_base': self.learning_rate_base,
                'max_depth_base': self.max_depth_base,
                'subsample_base': self.subsample_base,
                'n_estimators_propensity': self.n_estimators_propensity,
                'learning_rate_propensity': self.learning_rate_propensity,
                'max_depth_propensity': self.max_depth_propensity,
                'subsample_propensity': self.subsample_propensity,
                'random_state': self.random_state
            }
        }
        
        if self.feature_engineering_params is not None:
            model_data['feature_engineering_params'] = self.feature_engineering_params
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'XLearner':
        """
        Load model from file.
        
        Parameters:
        -----------
        filepath : str
            Path to saved model file
        
        Returns:
        --------
        XLearner
            Loaded X-Learner model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        hyperparams = model_data['hyperparameters']
        model = cls(**hyperparams)
        
        model.model_t = model_data['model_t']
        model.model_c = model_data['model_c']
        model.model_g1 = model_data['model_g1']
        model.model_g0 = model_data['model_g0']
        model.model_propensity = model_data['model_propensity']
        model.feature_names = model_data['feature_names']
        if 'feature_engineering_params' in model_data:
            model.feature_engineering_params = model_data['feature_engineering_params']
        model.is_fitted = True
        
        return model


def prepare_features(
    df: pd.DataFrame,
    numerical_features: List[str],
    categorical_features: List[str],
    channels_col: str = 'channels',
    iqr_multiplier: float = 1.5,
    outlier_method: str = 'cap'
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Feature engineering pipeline for uplift modeling.
    
    Steps:
    1. Encode channels column to multi-hot features
    2. Convert categorical features to category type
    3. Remove/cap outliers in numerical features
    4. Return processed dataframe and feature column names
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    numerical_features : list
        List of numerical feature column names
    categorical_features : list
        List of categorical feature column names
    channels_col : str
        Name of channels column
    iqr_multiplier : float
        IQR multiplier for outlier detection
    outlier_method : str
        Method for handling outliers ('cap' or 'remove')
    
    Returns:
    --------
    df_processed : pd.DataFrame
        Processed dataframe with engineered features
    feature_cols : list
        List of final feature column names
    """
    df_processed = df.copy()
    
    if channels_col in df_processed.columns:
        df_processed = encode_channels_multi_hot(df_processed, channels_col=channels_col)
    
    for col in categorical_features:
        if col in df_processed.columns:
            df_processed[col] = df_processed[col].astype("category")
            df_processed[col] = df_processed[col].cat.codes
    
    channel_cols = [col for col in df_processed.columns if col.startswith('channel_')]
    final_categorical = categorical_features + channel_cols
    
    df_processed = remove_outliers_iqr(
        df_processed,
        numerical_features=numerical_features,
        iqr_multiplier=iqr_multiplier,
        method=outlier_method
    )
    
    feature_cols = final_categorical + numerical_features
    feature_cols = [col for col in feature_cols if col in df_processed.columns]
    
    return df_processed, feature_cols


def train_and_save_xlearner(
    X_train: np.ndarray = None,
    y_train: np.ndarray = None,
    T_train: np.ndarray = None,
    df_train: pd.DataFrame = None,
    feature_names: Optional[list] = None,
    numerical_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
    feature_engineering_fn: Optional[Callable] = None,
    model_path: str = 'models/xlearner_model.pkl',
    **hyperparameters
) -> XLearner:
    """
    Train and save X-Learner model.
    
    Can accept either:
    - Pre-processed arrays (X_train, y_train, T_train)
    - Raw dataframe (df_train) with feature engineering
    
    Parameters:
    -----------
    X_train : np.ndarray, optional
        Pre-processed training features (if df_train not provided)
    y_train : np.ndarray, optional
        Training outcomes (if df_train not provided)
    T_train : np.ndarray, optional
        Training treatment assignments (if df_train not provided)
    df_train : pd.DataFrame, optional
        Raw training dataframe (requires numerical_features and categorical_features)
    feature_names : list, optional
        List of feature names (auto-generated if not provided)
    numerical_features : list, optional
        List of numerical feature names (required if df_train provided)
    categorical_features : list, optional
        List of categorical feature names (required if df_train provided)
    feature_engineering_fn : callable, optional
        Custom feature engineering function: df -> (df_processed, feature_cols)
    model_path : str
        Path to save model
    **hyperparameters
        Additional hyperparameters for XLearner
    
    Returns:
    --------
    XLearner
        Trained model
    """
    feature_engineering_params = None
    if df_train is not None:
        if feature_engineering_fn is not None:
            df_processed, feature_cols = feature_engineering_fn(df_train)
            feature_engineering_params = None
        elif numerical_features is not None and categorical_features is not None:
            df_processed, feature_cols = prepare_features(
                df_train,
                numerical_features=numerical_features,
                categorical_features=categorical_features
            )
            feature_engineering_params = {
                'numerical_features': numerical_features,
                'categorical_features': categorical_features
            }
        else:
            raise ValueError("If df_train provided, must also provide numerical_features and categorical_features, or feature_engineering_fn")
        
        X_train = df_processed[feature_cols].values
        y_train = df_train['made_purchase'].values if 'made_purchase' in df_train.columns else None
        T_train = df_train['treatment'].values if 'treatment' in df_train.columns else None
        
        if y_train is None or T_train is None:
            raise ValueError("df_train must contain 'made_purchase' and 'treatment' columns")
        
        feature_names = feature_cols
    
    if X_train is None or y_train is None or T_train is None:
        raise ValueError("Must provide either (X_train, y_train, T_train) or df_train")
    
    model = XLearner(**hyperparameters)
    model.fit(X_train, y_train, T_train, feature_names=feature_names, feature_engineering_params=feature_engineering_params)
    model.save(model_path)
    return model


if __name__ == "__main__":
    pass

