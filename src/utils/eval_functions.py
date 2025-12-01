import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from nb21 import cumulative_gain, elast


def uplift_by_decile(df, score_col, outcome_col="outcome", treatment_col="treatment", n_bins=10):
    """
    Calculate uplift metrics by decile using nb21's elast function.
    
    Uses elasticity-based uplift calculation (regression-based) for consistency
    with cumulative_gain, which is more robust than simple difference in means.
    """
    df = df.copy()
    df = df.sort_values(score_col, ascending=False)
    df["decile"] = pd.qcut(df[score_col], q=n_bins, labels=False, duplicates="drop")

    summary = (
        df.groupby("decile")
        .apply(lambda g: pd.Series({
            "n": len(g),
            "treated_n": g[g[treatment_col] == 1].shape[0],
            "control_n": g[g[treatment_col] == 0].shape[0],
            "treated_conv": g.loc[g[treatment_col]==1, outcome_col].mean() \
                               if (g[treatment_col]==1).any() else 0,
            "control_conv": g.loc[g[treatment_col]==0, outcome_col].mean() \
                                if (g[treatment_col]==0).any() else 0
        }))
    )

    def calc_uplift_elast(group_df):
        if len(group_df) == 0:
            return 0.0
        has_treatment = (group_df[treatment_col] == 1).any()
        has_control = (group_df[treatment_col] == 0).any()
        
        if has_treatment and has_control:
            return elast(group_df, outcome_col, treatment_col)
        elif has_treatment:
            return group_df.loc[group_df[treatment_col] == 1, outcome_col].mean()
        elif has_control:
            return 0.0
        else:
            return 0.0
    
    summary["uplift"] = df.groupby("decile").apply(calc_uplift_elast)
    summary = summary.sort_index(ascending=False)
    return summary.reset_index()


def compute_qini(results_df, score_col, treatment_col='treatment', outcome_col='outcome', is_random_baseline=False):
    """
    Compute Qini coefficient and curve using nb21's cumulative_gain function.
    
    The Qini curve shows cumulative incremental conversions as we target customers
    sorted by predicted uplift score. The Qini coefficient is the area under this curve.
    
    This function uses nb21's cumulative_gain which calculates elasticity-based cumulative gain.
    To match the original behavior (one point per row), we set steps equal to dataset size.
    
    Parameters:
    -----------
    results_df : DataFrame
        DataFrame with columns: score_col, treatment_col, outcome_col
    score_col : str
        Column name for uplift scores
    treatment_col : str
        Column name for treatment assignment (0/1), default 'treatment'
    outcome_col : str
        Column name for outcome (0/1), default 'outcome'
    is_random_baseline : bool, default=False
        If True, forces Qini curve to be flat at 0 (for random baseline models)
    
    Returns:
    --------
    qini_coefficient : float
        Area under the Qini curve (same as AUUC)
    qini_curve : array
        Cumulative incremental conversions at each point
    """
    df = results_df.copy()
    
    n_treated_total = (df[treatment_col] == 1).sum()
    n_control_total = (df[treatment_col] == 0).sum()
    
    if n_treated_total == 0 or n_control_total == 0:
        raise ValueError("Both treatment and control groups must be present")
    
    if is_random_baseline:
        qini_curve = np.zeros(len(df))
        qini_coefficient = 0.0
        return qini_coefficient, qini_curve
    
    qini_curve_steps = cumulative_gain(df, prediction=score_col, y=outcome_col, t=treatment_col, steps=len(df))
    
    size = len(df)
    if len(qini_curve_steps) < size:
        x_steps = np.linspace(0, size - 1, len(qini_curve_steps))
        x_full = np.arange(size)
        qini_curve = np.interp(x_full, x_steps, qini_curve_steps)
    else:
        qini_curve = qini_curve_steps[:size]
    
    qini_coefficient = np.trapz(qini_curve)
    
    return qini_coefficient, qini_curve


def auuc(gain_curve):
    """
    Area Under Uplift Curve (AUUC).
    
    This is the same as the Qini coefficient when calculated from the Qini curve.
    AUUC = ∫ Qini_curve dx
    
    Parameters:
    -----------
    gain_curve : array-like
        Cumulative incremental gain curve (from compute_qini)
    
    Returns:
    --------
    float : Area under the curve
    """
    return np.trapz(gain_curve)


def comprehensive_uplift_evaluation(results_df, score_col='uplift_score', 
                                    outcome_col='outcome', treatment_col='treatment',
                                    is_random_baseline=False):
    """
    Comprehensive uplift model evaluation.
    
    Calculates all key metrics for uplift modeling including:
    - QINI coefficient and AUUC
    - Uplift by decile
    - Top decile/quartile metrics
    - Customer segment analysis
    - Correlation and calibration metrics
    
    Parameters:
    -----------
    results_df : DataFrame
        DataFrame with columns: score_col, treatment_col, outcome_col
    score_col : str, default='uplift_score'
        Column name for uplift scores
    outcome_col : str, default='outcome'
        Column name for outcome (0/1)
    treatment_col : str, default='treatment'
        Column name for treatment assignment (0/1)
    is_random_baseline : bool, default=False
        If True, treats this as random baseline and forces Qini to 0
    
    Returns:
    --------
    metrics : dict
        Dictionary with all evaluation metrics
    deciles_df : DataFrame
        DataFrame with uplift metrics by decile
    qini_curve : array
        Qini curve (cumulative gain curve)
    """
    df = results_df.copy()
    
    qini_coef, qini_curve = compute_qini(df, score_col, treatment_col, outcome_col, 
                                         is_random_baseline=is_random_baseline)
    auuc_val = auuc(qini_curve)
    
    deciles_df = uplift_by_decile(df, score_col, outcome_col, treatment_col, n_bins=10)
    
    if is_random_baseline:
        overall_treated_rate = df[df[treatment_col] == 1][outcome_col].mean()
        overall_control_rate = df[df[treatment_col] == 0][outcome_col].mean()
        overall_uplift = overall_treated_rate - overall_control_rate
        deciles_df['uplift'] = overall_uplift
    
    top_decile_uplift = deciles_df.iloc[0]['uplift'] if len(deciles_df) > 0 else 0
    top_20pct_uplift = deciles_df.head(2)['uplift'].mean() if len(deciles_df) >= 2 else top_decile_uplift
    top_quartile_uplift = deciles_df.head(3)['uplift'].mean() if len(deciles_df) >= 3 else top_decile_uplift
    bottom_quartile_uplift = deciles_df.tail(3)['uplift'].mean() if len(deciles_df) >= 3 else deciles_df.iloc[-1]['uplift']
    uplift_contrast = top_decile_uplift - deciles_df.iloc[-1]['uplift'] if len(deciles_df) > 0 else 0
    
    overall_treated_rate = df[df[treatment_col] == 1][outcome_col].mean()
    overall_control_rate = df[df[treatment_col] == 0][outcome_col].mean()
    random_uplift = overall_treated_rate - overall_control_rate
    uplift_std = deciles_df['uplift'].std()
    
    high_uplift_threshold = np.percentile(df[score_col], 90)
    median_score = np.median(df[score_col])
    
    persuadables_threshold = max(0.05, high_uplift_threshold)
    persuadables_mask = df[score_col] > persuadables_threshold
    persuadables_pct = persuadables_mask.mean()
    
    sleeping_dogs_mask = df[score_col] < -0.02
    sleeping_dogs_pct = sleeping_dogs_mask.mean()
    
    sure_things_mask = (~persuadables_mask) & (~sleeping_dogs_mask) & (df[score_col] >= 0) & (df[score_col] <= 0.02) & (df[score_col] > median_score)
    sure_things_pct = sure_things_mask.mean()
    
    lost_causes_mask = (~persuadables_mask) & (~sleeping_dogs_mask) & (df[score_col] <= 0.02) & (df[score_col] <= median_score)
    lost_causes_pct = lost_causes_mask.mean()
    
    neutral_mask = (~persuadables_mask) & (~sleeping_dogs_mask) & (~sure_things_mask) & (~lost_causes_mask) & (df[score_col] > 0.02)
    neutral_pct = neutral_mask.mean()
    
    df_with_decile = df.copy()
    df_with_decile['decile'] = pd.qcut(df_with_decile[score_col], q=10, labels=False, duplicates='drop')
    
    decile_predicted = df_with_decile.groupby('decile')[score_col].mean().sort_index(ascending=False)
    decile_observed = deciles_df.set_index('decile')['uplift'].sort_index(ascending=False)
    
    common_indices = decile_predicted.index.intersection(decile_observed.index)
    if len(common_indices) > 1:
        correlation = np.corrcoef(decile_predicted.loc[common_indices], 
                                decile_observed.loc[common_indices])[0, 1]
        if np.isnan(correlation):
            correlation = 0
    else:
        correlation = 0
    
    if len(common_indices) > 0:
        mae = np.mean(np.abs(decile_predicted.loc[common_indices].values - 
                            decile_observed.loc[common_indices].values))
    else:
        mae = 0
    metrics = {
        'qini': qini_coef,
        'auuc': auuc_val,
        'top_decile_uplift': top_decile_uplift,
        'top_20pct_uplift': top_20pct_uplift,
        'top_quartile_uplift': top_quartile_uplift,
        'bottom_quartile_uplift': bottom_quartile_uplift,
        'uplift_contrast': uplift_contrast,
        'random_uplift': random_uplift,
        'uplift_std': uplift_std,
        'persuadables_pct': persuadables_pct,
        'sleeping_dogs_pct': sleeping_dogs_pct,
        'sure_things_pct': sure_things_pct,
        'lost_causes_pct': lost_causes_pct,
        'neutral_pct': neutral_pct,
        'correlation': correlation,
        'mae': mae
    }
    
    return metrics, deciles_df, qini_curve



