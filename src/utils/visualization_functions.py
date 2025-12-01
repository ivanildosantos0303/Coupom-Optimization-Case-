from eval_functions import *
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def evaluate_policy(df, score_col, label="Model"):
    df = df.copy().sort_values(score_col, ascending=False)
    total_samples = len(df)
    policies = [0.05, 0.10, 0.20, 0.30]

    results = []

    for policy_pct in policies:
        n_selected = int(total_samples * policy_pct)
        selected = df.iloc[:n_selected]

        treated = selected[selected["treatment"] == 1]
        control = selected[selected["treatment"] == 0]

        treated_rate = treated["outcome"].mean() if len(treated) > 0 else 0
        control_rate = control["outcome"].mean() if len(control) > 0 else 0

        uplift = treated_rate - control_rate
        incremental_conversions = uplift * n_selected

        results.append({
            "Policy": f"Top {int(policy_pct*100)}%",
            "Uplift": uplift,
            "Population": n_selected,
            "Incremental Conversions": incremental_conversions
        })

    results = pd.DataFrame(results)
    results["Model"] = label
    return results

def add_business_value(df, cost_per_offer=2, profit_per_conversion=10, avg_revenue_per_conversion=None):
    """
    Calculate business value from targeting policy.
    
    Parameters:
    -----------
    df : DataFrame
        Policy evaluation dataframe with 'Incremental Conversions' and 'Population'
    cost_per_offer : float
        Cost to send one offer
    profit_per_conversion : float
        Profit margin per conversion (used if avg_revenue_per_conversion not provided)
    avg_revenue_per_conversion : float, optional
        Average revenue per incremental conversion. If provided, this is the actual
        additional money brought in per conversion (before costs).
    
    Returns:
    --------
    DataFrame with 'Business Value', 'Revenue', and 'Cost' columns added
    """
    df = df.copy()
    
    # If average revenue per conversion is provided, use it directly
    # Otherwise use profit_per_conversion (backward compatible)
    if avg_revenue_per_conversion is not None:
        # Revenue = incremental conversions × average revenue per conversion
        df["Revenue"] = df["Incremental Conversions"] * avg_revenue_per_conversion
        # Profit = Revenue - Costs (where costs include marketing spend)
        df["Business Value"] = df["Revenue"] - (df["Population"] * cost_per_offer)
    else:
        # Legacy calculation: use profit_per_conversion
        df["Revenue"] = df["Incremental Conversions"] * profit_per_conversion
        df["Business Value"] = df["Revenue"] - (df["Population"] * cost_per_offer)
    
    # Add cost column for transparency
    df["Cost"] = df["Population"] * cost_per_offer
    
    return df

def print_evaluation_report(metrics, model_name="Model"):
        """Pretty print evaluation report"""
        print("\n" + "="*70)
        print(f"{model_name.upper()} EVALUATION REPORT")
        print("="*70)
        
        print("\nPRIMARY METRICS")
        print(f"   QINI Coefficient: {metrics['qini']:,.0f}")
        print(f"   AUUC: {metrics['auuc']:,.0f}")
        
        print("\nTARGETING PERFORMANCE")
        print(f"   Top Decile Uplift: {metrics['top_decile_uplift']:.4f} ({metrics['top_decile_uplift']:.1%})")
        print(f"   Top 20% Uplift: {metrics['top_20pct_uplift']:.4f}")
        print(f"   Top Quartile: {metrics['top_quartile_uplift']:.4f}")
        print(f"   Bottom Quartile: {metrics['bottom_quartile_uplift']:.4f}")
        print(f"   Contrast (Top-Bottom): {metrics['uplift_contrast']:.4f}")
        
        print("\nBASELINE COMPARISON")
        print(f"   Random Targeting: {metrics['random_uplift']:.4f}")
        improvement = (metrics['top_decile_uplift'] / metrics['random_uplift'] - 1) * 100
        print(f"   Top Decile vs Random: +{improvement:.1f}%")
        
        print("\nHETEROGENEITY")
        print(f"   Uplift Std Dev: {metrics['uplift_std']:.4f}")
        
        print("\nCUSTOMER SEGMENTS")
        print(f"   Persuadables (>5% uplift): {metrics['persuadables_pct']:.1%}")
        print(f"   Sleeping Dogs (<-2% uplift): {metrics['sleeping_dogs_pct']:.1%}")
        print(f"   Sure Things (low uplift, high propensity): {metrics.get('sure_things_pct', 0):.1%}")
        print(f"   Lost Causes (low uplift, low propensity): {metrics.get('lost_causes_pct', 0):.1%}")
        print(f"   Neutral (moderate uplift): {metrics.get('neutral_pct', 0):.1%}")
        
        total_segments = (metrics['persuadables_pct'] + 
                         metrics['sleeping_dogs_pct'] + 
                         metrics.get('sure_things_pct', 0) + 
                         metrics.get('lost_causes_pct', 0) + 
                         metrics.get('neutral_pct', 0))
        if abs(total_segments - 1.0) > 0.05:
            print(f"   Note: Segments sum to {total_segments:.1%} (may have overlap)")
        
        print("\n" + "="*70)

def compute_binned_business_gain(results_df, score_col='uplift_score',
                                cost_per_offer=2, profit_per_conversion=10,
                                bins=100, debug=False, use_elasticity=True):
    """
    Compute business gain at different targeting percentages.
    
    Uses the SAME elasticity-based calculation as cumulative gain for consistency.
    This ensures business gain and cumulative gain are aligned.
    
    IMPORTANT: This function calculates BUSINESS GAIN based on INCREMENTAL conversions only.
    - If uplift = 0, then incremental_conversions = 0, revenue = 0, and gain = -cost (negative)
    - Business gain can only be positive if uplift > 0 AND uplift * profit_per_conversion > cost_per_offer
    
    Parameters:
    -----------
    results_df : DataFrame
        DataFrame with columns: score_col, 'treatment', 'outcome'
    score_col : str
        Column name for uplift scores
    cost_per_offer : float
        Cost per offer sent
    profit_per_conversion : float
        Profit per incremental conversion (revenue - cost of goods sold)
    bins : int
        Number of bins/percentiles to calculate
    debug : bool
        If True, returns additional diagnostic information
    use_elasticity : bool, default=True
        If True, uses elasticity-based calculation (same as cumulative gain)
        If False, uses simple difference in means
        
    Returns:
    --------
    populations : array
        Percentage of population targeted
    gains : array
        Net profit (revenue - cost) at each targeting percentage
    revenues : array
        Revenue from incremental conversions at each percentage
    costs : array
        Total cost of offers at each percentage
    diagnostics : dict (if debug=True)
        Additional diagnostic information including uplift values
    """
    from nb21 import elast
    
    df = results_df.copy().sort_values(score_col, ascending=False).reset_index(drop=True)
    n_total = len(df)
    
    percentiles = np.linspace(0.01, 1.0, bins)
    gains = []
    revenues = []
    costs = []
    populations = []
    
    if debug:
        uplifts = []
        treat_rates = []
        control_rates = []
        incremental_convs = []
    
    for pct in percentiles:
        n_target = int(n_total * pct)
        if n_target == 0:
            continue
            
        subset = df.iloc[:n_target]
        
        if use_elasticity:
            has_treatment = (subset['treatment'] == 1).any()
            has_control = (subset['treatment'] == 0).any()
            
            if has_treatment and has_control:
                uplift = elast(subset, 'outcome', 'treatment')
                if np.isnan(uplift) or np.isinf(uplift):
                    uplift = 0.0
            else:
                uplift = 0.0
            
            incremental_conversions = uplift * n_target
            
            if debug:
                treated = subset[subset['treatment'] == 1]
                control = subset[subset['treatment'] == 0]
                treat_conv_rate = treated['outcome'].mean() if len(treated) > 0 else 0
                control_conv_rate = control['outcome'].mean() if len(control) > 0 else 0
                simple_uplift = treat_conv_rate - control_conv_rate
        else:
            treated = subset[subset['treatment'] == 1]
            control = subset[subset['treatment'] == 0]
            treat_conv_rate = treated['outcome'].mean() if len(treated) > 0 else 0
            control_conv_rate = control['outcome'].mean() if len(control) > 0 else 0
            uplift = treat_conv_rate - control_conv_rate
            incremental_conversions = uplift * n_target
        
        revenue = incremental_conversions * profit_per_conversion
        cost = n_target * cost_per_offer
        gain = revenue - cost
        
        gains.append(gain)
        revenues.append(revenue)
        costs.append(cost)
        populations.append(pct * 100)
        
        if debug:
            uplifts.append(uplift)
            treated = subset[subset['treatment'] == 1]
            control = subset[subset['treatment'] == 0]
            treat_conv_rate = treated['outcome'].mean() if len(treated) > 0 else 0
            control_conv_rate = control['outcome'].mean() if len(control) > 0 else 0
            treat_rates.append(treat_conv_rate)
            control_rates.append(control_conv_rate)
            incremental_convs.append(incremental_conversions)
    
    result = (
        np.array(populations), 
        np.array(gains), 
        np.array(revenues), 
        np.array(costs)
    )
    
    if debug:
        diagnostics = {
            'uplifts': np.array(uplifts),
            'treat_rates': np.array(treat_rates),
            'control_rates': np.array(control_rates),
            'incremental_conversions': np.array(incremental_convs),
            'populations': np.array(populations),
            'method': 'elasticity' if use_elasticity else 'simple_difference'
        }
        return result + (diagnostics,)
    
    return result

def diagnose_business_gain_vs_cumulative_gain(results_df, score_col='uplift_score',
                                               cost_per_offer=2, profit_per_conversion=10,
                                               treatment_col='treatment', outcome_col='outcome'):
    """
    Diagnostic function to compare business gain calculation with cumulative gain.
    
    This helps identify why business gain might be positive when cumulative gain is 0.
    
    Parameters:
    -----------
    results_df : DataFrame
        Results dataframe with scores, treatment, and outcome
    score_col : str
        Column name for uplift scores
    cost_per_offer : float
        Cost per offer
    profit_per_conversion : float
        Profit per conversion
    treatment_col : str
        Treatment column name
    outcome_col : str
        Outcome column name
        
    Returns:
    --------
    dict with diagnostic information
    """
    from eval_functions import compute_qini
    
    # Get cumulative gain at 100%
    _, qini_curve = compute_qini(
        results_df, 
        score_col=score_col,
        treatment_col=treatment_col,
        outcome_col=outcome_col
    )
    cumulative_gain_100 = qini_curve[-1] if len(qini_curve) > 0 else 0
    
    # Get business gain at 100%
    _, gains, revenues, costs, diagnostics = compute_binned_business_gain(
        results_df,
        score_col=score_col,
        cost_per_offer=cost_per_offer,
        profit_per_conversion=profit_per_conversion,
        bins=100,
        debug=True
    )
    
    # Get values at 100% (last bin)
    business_gain_100 = gains[-1] if len(gains) > 0 else 0
    uplift_100 = diagnostics['uplifts'][-1] if len(diagnostics['uplifts']) > 0 else 0
    treat_rate_100 = diagnostics['treat_rates'][-1] if len(diagnostics['treat_rates']) > 0 else 0
    control_rate_100 = diagnostics['control_rates'][-1] if len(diagnostics['control_rates']) > 0 else 0
    revenue_100 = revenues[-1] if len(revenues) > 0 else 0
    cost_100 = costs[-1] if len(costs) > 0 else 0
    
    # Calculate what business gain should be if uplift = 0
    n_total = len(results_df)
    expected_revenue_if_uplift_zero = 0
    expected_cost = n_total * cost_per_offer
    expected_gain_if_uplift_zero = expected_revenue_if_uplift_zero - expected_cost
    
    # Check if there's a discrepancy
    discrepancy = {
        'cumulative_gain_at_100pct': cumulative_gain_100,
        'business_gain_at_100pct': business_gain_100,
        'uplift_at_100pct': uplift_100,
        'treat_rate_at_100pct': treat_rate_100,
        'control_rate_at_100pct': control_rate_100,
        'revenue_at_100pct': revenue_100,
        'cost_at_100pct': cost_100,
        'expected_gain_if_uplift_zero': expected_gain_if_uplift_zero,
        'discrepancy_detected': abs(cumulative_gain_100) < 0.001 and business_gain_100 > 0,
        'explanation': None
    }
    
    # Generate explanation
    if discrepancy['discrepancy_detected']:
        if abs(uplift_100) > 0.001:
            discrepancy['explanation'] = (
                f"Cumulative gain uses elasticity-based calculation (may be 0), "
                f"but simple difference in means shows uplift = {uplift_100:.4f}. "
                f"This causes business gain to be positive."
            )
        elif revenue_100 > 0:
            discrepancy['explanation'] = (
                f"Uplift is 0 but revenue is {revenue_100:.2f}. "
                f"This suggests the calculation may be using total conversions instead of incremental."
            )
        else:
            discrepancy['explanation'] = (
                f"Uplift is 0 and revenue is 0, but business gain is positive. "
                f"This should not happen - check cost_per_offer calculation."
            )
    else:
        discrepancy['explanation'] = "No discrepancy detected - values are consistent."
    
    return discrepancy

# 1. Uplift Curve with Bootstrap CI
def plot_uplift_curve_enhanced(results_df, score_col='uplift_score', n_bootstrap=50):
    """Plot uplift curve with confidence intervals"""
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Original curve
    _, qini_curve = compute_qini(results_df, score_col)
    x = np.arange(len(qini_curve))
    ax.plot(x, qini_curve, linewidth=3, label='X-Learner', color='green')
    
    # Bootstrap for CI (simplified)
    bootstrap_curves = []
    for i in range(n_bootstrap):
        sample = results_df.sample(frac=1.0, replace=True)
        _, curve = compute_qini(sample, score_col)
        bootstrap_curves.append(curve)
    
    bootstrap_curves = np.array(bootstrap_curves)
    lower = np.percentile(bootstrap_curves, 2.5, axis=0)
    upper = np.percentile(bootstrap_curves, 97.5, axis=0)
    
    ax.fill_between(x, lower, upper, alpha=0.3, color='green', label='95% CI')
    ax.axhline(0, color='red', linestyle='--', linewidth=2, label='Random Baseline')
    
    ax.set_title('Cumulative Uplift Curve with Confidence Intervals', fontsize=16, fontweight='bold')
    ax.set_xlabel('Number of Customers Targeted (sorted by uplift score)', fontsize=12)
    ax.set_ylabel('Cumulative Incremental Gain', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add AUUC annotation
    auuc_val = auuc(qini_curve)
    ax.text(0.02, 0.98, f'AUUC: {auuc_val:,.0f}', 
            transform=ax.transAxes, fontsize=14, fontweight='bold',
            verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()

# 2. Enhanced Decile Plot
def plot_uplift_by_decile_enhanced(deciles_df):
    """4-panel uplift analysis by decile"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Panel 1: Uplift bars
    ax = axes[0, 0]
    colors = ['darkgreen' if x > 0.05 else 'lightgreen' if x > 0 else 'red' 
              for x in deciles_df['uplift']]
    ax.bar(deciles_df['decile'], deciles_df['uplift'], color=colors, edgecolor='black', linewidth=1.5)
    ax.axhline(0, color='black', linewidth=1)
    ax.set_title('Uplift by Decile', fontsize=14, fontweight='bold')
    ax.set_xlabel('Decile (0=highest scored)')
    ax.set_ylabel('Uplift (Treatment - Control)')
    ax.grid(True, alpha=0.3, axis='y')
    
    for idx, row in deciles_df.iterrows():
        ax.text(row['decile'], row['uplift'], f"{row['uplift']:.3f}", 
                ha='center', va='bottom' if row['uplift'] > 0 else 'top', 
                fontweight='bold', fontsize=9)
    
    # Panel 2: Conversion rates comparison
    ax = axes[0, 1]
    x = np.arange(len(deciles_df))
    width = 0.35
    ax.bar(x - width/2, deciles_df['treated_conv'], width, 
           label='Treatment', color='green', alpha=0.7, edgecolor='black')
    ax.bar(x + width/2, deciles_df['control_conv'], width, 
           label='Control', color='orange', alpha=0.7, edgecolor='black')
    ax.set_title('Conversion Rates by Decile', fontsize=14, fontweight='bold')
    ax.set_xlabel('Decile')
    ax.set_ylabel('Conversion Rate')
    ax.set_xticks(x)
    ax.set_xticklabels(deciles_df['decile'])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Panel 3: Sample sizes
    ax = axes[1, 0]
    ax.bar(deciles_df['decile'], deciles_df['n'], 
           color='skyblue', edgecolor='black', linewidth=1.5)
    ax.set_title('Sample Size by Decile', fontsize=14, fontweight='bold')
    ax.set_xlabel('Decile')
    ax.set_ylabel('Count')
    ax.grid(True, alpha=0.3, axis='y')
    
    for idx, row in deciles_df.iterrows():
        ax.text(row['decile'], row['n'], f"{row['n']:,}", 
                ha='center', va='bottom', fontsize=9)
    
    # Panel 4: Treatment/Control split
    ax = axes[1, 1]
    ax.bar(x - width/2, deciles_df['treated_n'], width, 
           label='Treatment', color='green', alpha=0.7, edgecolor='black')
    ax.bar(x + width/2, deciles_df['control_n'], width, 
           label='Control', color='orange', alpha=0.7, edgecolor='black')
    ax.set_title('Treatment/Control Split', fontsize=14, fontweight='bold')
    ax.set_xlabel('Decile')
    ax.set_ylabel('Count')
    ax.set_xticks(x)
    ax.set_xticklabels(deciles_df['decile'])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()

def plot_feature_importance_uplift(model_t, model_c, feature_names, top_n=15):
    """
    Plot and analyze feature importance for uplift modeling.
    
    Compares feature importance between treatment and control models to identify
    which features drive differential response (uplift).
    
    Parameters:
    -----------
    model_t : sklearn estimator
        Treatment group model (fitted)
    model_c : sklearn estimator
        Control group model (fitted)
    feature_names : list
        List of feature names (must match order used in training)
    top_n : int, default=15
        Number of top features to display
    
    Returns:
    --------
    DataFrame with columns:
        - 'feature': Feature name
        - 'treatment': Feature importance in treatment model
        - 'control': Feature importance in control model
        - 'diff': Differential importance (treatment - control)
    
    Notes:
    ------
    - Positive 'diff' means feature is more important for treatment group
    - Negative 'diff' means feature is more important for control group
    - Large absolute 'diff' indicates features that drive uplift heterogeneity
    """
    # Get feature importances
    if hasattr(model_t, 'feature_importances_'):
        importance_t = model_t.feature_importances_
    else:
        raise ValueError("Treatment model must have 'feature_importances_' attribute (tree-based models)")
    
    if hasattr(model_c, 'feature_importances_'):
        importance_c = model_c.feature_importances_
    else:
        raise ValueError("Control model must have 'feature_importances_' attribute (tree-based models)")
    
    # Normalize importances to sum to 1 for easier comparison
    importance_t_norm = importance_t / importance_t.sum() if importance_t.sum() > 0 else importance_t
    importance_c_norm = importance_c / importance_c.sum() if importance_c.sum() > 0 else importance_c
    
    # Calculate differential importance
    diff_importance = importance_t_norm - importance_c_norm
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'treatment': importance_t_norm,
        'control': importance_c_norm,
        'diff': diff_importance
    })
    
    # Calculate aggregate importance (average of treatment and control)
    importance_df['aggregate'] = (importance_df['treatment'] + importance_df['control']) / 2
    
    # Calculate absolute differential for sorting
    importance_df['abs_diff'] = importance_df['diff'].abs()
    
    # Create visualization: 2 rows x 2 columns layout
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # TOP LEFT: Treatment Model Importance (sorted by treatment importance)
    ax = axes[0, 0]
    top_treatment = importance_df.nlargest(top_n, 'treatment')
    bars_t = ax.barh(np.arange(len(top_treatment)), top_treatment['treatment'],
                     color='green', alpha=0.7, edgecolor='black', linewidth=1.2)
    ax.set_yticks(np.arange(len(top_treatment)))
    ax.set_yticklabels(top_treatment['feature'], fontsize=10)
    ax.set_xlabel('Feature Importance (Normalized)', fontsize=11)
    ax.set_title('Treatment Model: Feature Importance', fontsize=13, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    # TOP RIGHT: Control Model Importance (sorted by control importance)
    ax = axes[0, 1]
    top_control = importance_df.nlargest(top_n, 'control')
    bars_c = ax.barh(np.arange(len(top_control)), top_control['control'],
                     color='orange', alpha=0.7, edgecolor='black', linewidth=1.2)
    ax.set_yticks(np.arange(len(top_control)))
    ax.set_yticklabels(top_control['feature'], fontsize=10)
    ax.set_xlabel('Feature Importance (Normalized)', fontsize=11)
    ax.set_title('Control Model: Feature Importance', fontsize=13, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    # BOTTOM LEFT: Aggregate Importance (sorted by aggregate importance)
    ax = axes[1, 0]
    top_aggregate = importance_df.nlargest(top_n, 'aggregate')
    bars_agg = ax.barh(np.arange(len(top_aggregate)), top_aggregate['aggregate'],
                       color='blue', alpha=0.7, edgecolor='black', linewidth=1.2)
    ax.set_yticks(np.arange(len(top_aggregate)))
    ax.set_yticklabels(top_aggregate['feature'], fontsize=10)
    ax.set_xlabel('Aggregate Importance (Average)', fontsize=11)
    ax.set_title('Aggregate View: Average Importance (Treatment + Control) / 2',
                 fontsize=13, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    # BOTTOM RIGHT: Differential Importance (sorted by absolute differential)
    ax = axes[1, 1]
    top_diff = importance_df.nlargest(top_n, 'abs_diff').copy()
    colors = ['green' if x > 0 else 'red' for x in top_diff['diff']]
    bars_diff = ax.barh(np.arange(len(top_diff)), top_diff['diff'],
                       color=colors, alpha=0.7, edgecolor='black', linewidth=1.2)
    
    ax.set_yticks(np.arange(len(top_diff)))
    ax.set_yticklabels(top_diff['feature'], fontsize=10)
    ax.set_xlabel('Differential Importance (Treatment - Control)', fontsize=11)
    ax.set_title('Uplift Drivers: Differential Importance', fontsize=13, fontweight='bold')
    ax.axvline(0, color='black', linewidth=1.5, linestyle='--', alpha=0.5)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add legend for differential importance colors
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label='More important for Treatment'),
        Patch(facecolor='red', alpha=0.7, label='More important for Control')
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc='lower right')
    
    plt.suptitle(f'Feature Importance Analysis: Uplift Modeling (Top {top_n} Features)',
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.show()
    
    # Drop abs_diff before returning
    importance_df_return = importance_df.drop('abs_diff', axis=1)
    return importance_df_return

