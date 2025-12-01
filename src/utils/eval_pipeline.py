"""
Comprehensive Evaluation Pipeline for Uplift Models

This module provides:
1. Comprehensive model evaluation with all metrics, curves, and ROI analysis
2. Interpretability pipeline for model understanding
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error

from eval_functions import (
    comprehensive_uplift_evaluation,
    compute_qini,
    uplift_by_decile
)
from visualization_functions import (
    compute_binned_business_gain,
    print_evaluation_report,
    plot_feature_importance_uplift
)


def evaluate_model_comprehensive(
    results_df: pd.DataFrame,
    model_name: str,
    score_col: str = 'uplift_score',
    outcome_col: str = 'outcome',
    treatment_col: str = 'treatment',
    cost_per_offer: float = 0.5,
    avg_revenue_per_conversion: float = 10.0,
    is_random_baseline: bool = False,
    plot_curves: bool = True,
    save_plots: bool = False,
    plot_prefix: str = ""
) -> Dict:
    """
    Comprehensive evaluation of a single model with all metrics, curves, and ROI analysis.
    
    This function evaluates a model comprehensively including:
    - Uplift metrics (QINI, AUUC, decile analysis)
    - Cumulative gain curves
    - ROI curves
    - Business value analysis
    - Model parameters and performance metrics
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        DataFrame with columns: score_col, treatment_col, outcome_col
    model_name : str
        Name of the model (e.g., 'X-Learner', 'LGBM Baseline')
    score_col : str, default='uplift_score'
        Column name for model scores/predictions
    outcome_col : str, default='outcome'
        Column name for outcome variable (0/1)
    treatment_col : str, default='treatment'
        Column name for treatment assignment (0/1)
    cost_per_offer : float, default=0.5
        Cost per offer sent
    avg_revenue_per_conversion : float, default=10.0
        Average revenue per incremental conversion
    is_random_baseline : bool, default=False
        Whether this is a random baseline model
    plot_curves : bool, default=True
        Whether to plot curves
    save_plots : bool, default=False
        Whether to save plots to files
    plot_prefix : str, default=""
        Prefix for saved plot filenames
    
    Returns:
    --------
    dict : Comprehensive evaluation results including:
        - 'metrics': Dictionary of all metrics
        - 'deciles': DataFrame with decile analysis
        - 'qini_curve': Array with Qini curve values
        - 'business_gain': Dictionary with business metrics
        - 'roi_curve': Dictionary with ROI curve data
        - 'model_params': Dictionary with model parameters
    """
    print("="*80)
    print(f"COMPREHENSIVE EVALUATION: {model_name.upper()}")
    print("="*80)
    
    print("\nStep 1: Computing Uplift Metrics...")
    
    metrics, deciles_df, qini_curve = comprehensive_uplift_evaluation(
        results_df,
        score_col=score_col,
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        is_random_baseline=is_random_baseline
    )
    
    print_evaluation_report(metrics, model_name=model_name)
    
    populations_pct, gains, revenues, costs = compute_binned_business_gain(
        results_df,
        score_col=score_col,
        cost_per_offer=cost_per_offer,
        profit_per_conversion=avg_revenue_per_conversion,
        bins=100
    )
    
    roi_curve = (gains / costs * 100) if costs.sum() > 0 else np.zeros_like(gains)
    
    optimal_idx = np.argmax(gains)
    optimal_pct = populations_pct[optimal_idx]
    optimal_gain = gains[optimal_idx]
    optimal_roi = roi_curve[optimal_idx] if optimal_idx < len(roi_curve) else 0
    business_metrics = {
        'optimal_targeting_pct': optimal_pct,
        'optimal_gain': optimal_gain,
        'optimal_roi': optimal_roi,
        'max_gain': gains.max(),
        'min_gain': gains.min(),
        'total_revenue_at_optimal': revenues[optimal_idx] if optimal_idx < len(revenues) else 0,
        'total_cost_at_optimal': costs[optimal_idx] if optimal_idx < len(costs) else 0,
        'positive_roi_range': {
            'start': populations_pct[roi_curve > 100][0] if len(roi_curve[roi_curve > 100]) > 0 else None,
            'end': populations_pct[roi_curve > 100][-1] if len(roi_curve[roi_curve > 100]) > 0 else None
        }
    }
    
    scores = results_df[score_col].values
    model_params = {
        'score_mean': float(scores.mean()),
        'score_std': float(scores.std()),
        'score_min': float(scores.min()),
        'score_max': float(scores.max()),
        'score_median': float(np.median(scores)),
        'score_q25': float(np.percentile(scores, 25)),
        'score_q75': float(np.percentile(scores, 75)),
        'n_samples': len(results_df),
        'n_treated': int((results_df[treatment_col] == 1).sum()),
        'n_control': int((results_df[treatment_col] == 0).sum()),
        'overall_treatment_rate': float(results_df[treatment_col].mean()),
        'overall_outcome_rate': float(results_df[outcome_col].mean()),
        'treated_outcome_rate': float(results_df[results_df[treatment_col] == 1][outcome_col].mean()),
        'control_outcome_rate': float(results_df[results_df[treatment_col] == 0][outcome_col].mean())
    }
    
    if plot_curves:
        fig = plt.figure(figsize=(20, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
        ax1 = fig.add_subplot(gs[0, 0])
        x_qini = np.arange(len(qini_curve))
        ax1.plot(x_qini, qini_curve, linewidth=3, label=model_name, color='green' if 'X-Learner' in model_name else 'blue')
        ax1.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Random Baseline')
        ax1.set_title('Cumulative Gain Curve (Qini)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Number of Customers Targeted', fontsize=11)
        ax1.set_ylabel('Cumulative Incremental Gain', fontsize=11)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(populations_pct, gains, linewidth=3, color='green' if 'X-Learner' in model_name else 'blue')
        ax2.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_title('Cumulative Business Gain', fontsize=14, fontweight='bold')
        ax2.set_xlabel('% of Population Targeted', fontsize=11)
        ax2.set_ylabel('Net Profit ($)', fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(populations_pct, roi_curve, linewidth=3, color='green' if 'X-Learner' in model_name else 'blue')
        ax3.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
        ax3.axhline(100, color='orange', linestyle=':', linewidth=2, alpha=0.7, label='100% ROI')
        ax3.set_title('ROI Curve', fontsize=14, fontweight='bold')
        ax3.set_xlabel('% of Population Targeted', fontsize=11)
        ax3.set_ylabel('ROI (%)', fontsize=11)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        ax4 = fig.add_subplot(gs[1, 0])
        colors = ['darkgreen' if x > 0.05 else 'lightgreen' if x > 0 else 'red' 
                 for x in deciles_df['uplift']]
        ax4.bar(deciles_df['decile'], deciles_df['uplift'], color=colors, 
               edgecolor='black', linewidth=1.5)
        ax4.axhline(0, color='black', linewidth=1)
        ax4.set_title('Uplift by Decile', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Decile (0=highest scored)', fontsize=11)
        ax4.set_ylabel('Uplift (Treatment - Control)', fontsize=11)
        ax4.grid(True, alpha=0.3, axis='y')
        
        ax5 = fig.add_subplot(gs[1, 1])
        x = np.arange(len(deciles_df))
        width = 0.35
        ax5.bar(x - width/2, deciles_df['treated_conv'], width, 
               label='Treatment', color='green', alpha=0.7, edgecolor='black')
        ax5.bar(x + width/2, deciles_df['control_conv'], width, 
               label='Control', color='orange', alpha=0.7, edgecolor='black')
        ax5.set_title('Conversion Rates by Decile', fontsize=14, fontweight='bold')
        ax5.set_xlabel('Decile', fontsize=11)
        ax5.set_ylabel('Conversion Rate', fontsize=11)
        ax5.set_xticks(x)
        ax5.set_xticklabels(deciles_df['decile'])
        ax5.legend(fontsize=10)
        ax5.grid(True, alpha=0.3, axis='y')
        
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.bar(deciles_df['decile'], deciles_df['n'], 
               color='skyblue', edgecolor='black', linewidth=1.5)
        ax6.set_title('Sample Size by Decile', fontsize=14, fontweight='bold')
        ax6.set_xlabel('Decile', fontsize=11)
        ax6.set_ylabel('Count', fontsize=11)
        ax6.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle(f'Comprehensive Evaluation: {model_name}', 
                    fontsize=18, fontweight='bold', y=0.995)
        
        if save_plots:
            filename = f"{plot_prefix}{model_name.replace(' ', '_').lower()}_evaluation.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    results = {
        'model_name': model_name,
        'metrics': metrics,
        'deciles': deciles_df,
        'qini_curve': qini_curve,
        'business_gain': {
            'populations_pct': populations_pct,
            'gains': gains,
            'revenues': revenues,
            'costs': costs,
            'metrics': business_metrics
        },
        'roi_curve': {
            'populations_pct': populations_pct,
            'roi': roi_curve
        },
        'model_params': model_params
    }
    
    return results


def evaluate_models_comparison(
    models_results: Dict[str, pd.DataFrame],
    score_col: str = 'uplift_score',
    outcome_col: str = 'outcome',
    treatment_col: str = 'treatment',
    cost_per_offer: float = 0.5,
    avg_revenue_per_conversion: float = 10.0,
    plot_curves: bool = True,
    save_plots: bool = False,
    plot_prefix: str = ""
) -> Dict:
    """
    Evaluate and compare multiple models side-by-side.
    
    This function evaluates multiple models together and provides:
    - Side-by-side comparison of all metrics
    - Comparison plots (cumulative curves, ROI, deciles)
    - Model ranking and recommendations
    
    Parameters:
    -----------
    models_results : dict
        Dictionary mapping model names to their results DataFrames
        Example: {
            'X-Learner': xlearner_results_df,
            'LGBM Baseline': lgbm_results_df
        }
    score_col : str, default='uplift_score'
        Column name for model scores/predictions
    outcome_col : str, default='outcome'
        Column name for outcome variable (0/1)
    treatment_col : str, default='treatment'
        Column name for treatment assignment (0/1)
    cost_per_offer : float, default=0.5
        Cost per offer sent
    avg_revenue_per_conversion : float, default=10.0
        Average revenue per incremental conversion
    plot_curves : bool, default=True
        Whether to plot comparison curves
    save_plots : bool, default=False
        Whether to save plots to files
    plot_prefix : str, default=""
        Prefix for saved plot filenames
    
    Returns:
    --------
    dict : Comparison results including:
        - 'individual_results': Dictionary of individual model evaluations
        - 'comparison_metrics': DataFrame comparing all models
        - 'ranking': Model ranking by key metrics
        - 'recommendations': Model recommendations
    """
    print("="*80)
    print("COMPREHENSIVE MODEL COMPARISON")
    print("="*80)
    
    model_names = list(models_results.keys())
    
    individual_results = {}
    comparison_data = []
    
    for model_name, results_df in models_results.items():
        model_results = evaluate_model_comprehensive(
            results_df=results_df,
            model_name=model_name,
            score_col=score_col,
            outcome_col=outcome_col,
            treatment_col=treatment_col,
            cost_per_offer=cost_per_offer,
            avg_revenue_per_conversion=avg_revenue_per_conversion,
            plot_curves=False,
            save_plots=False
        )
        
        individual_results[model_name] = model_results
        comparison_data.append({
            'Model': model_name,
            'QINI': model_results['metrics']['qini'],
            'AUUC': model_results['metrics']['auuc'],
            'Top Decile Uplift': model_results['metrics']['top_decile_uplift'],
            'Correlation': model_results['metrics']['correlation'],
            'MAE': model_results['metrics']['mae'],
            'Optimal Gain ($)': model_results['business_gain']['metrics']['optimal_gain'],
            'Optimal ROI (%)': model_results['business_gain']['metrics']['optimal_roi'],
            'Optimal Targeting (%)': model_results['business_gain']['metrics']['optimal_targeting_pct'],
            'Persuadables (%)': model_results['metrics']['persuadables_pct'] * 100,
            'Sleeping Dogs (%)': model_results['metrics']['sleeping_dogs_pct'] * 100
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    rankings = {}
    rankings['QINI'] = comparison_df.nlargest(len(model_names), 'QINI')['Model'].tolist()
    rankings['Top Decile Uplift'] = comparison_df.nlargest(len(model_names), 'Top Decile Uplift')['Model'].tolist()
    rankings['Optimal Gain'] = comparison_df.nlargest(len(model_names), 'Optimal Gain ($)')['Model'].tolist()
    rankings['Correlation'] = comparison_df.nlargest(len(model_names), 'Correlation')['Model'].tolist()
    
    comparison_df['composite_score'] = (
        comparison_df['QINI'] / comparison_df['QINI'].max() * 0.3 +
        comparison_df['Top Decile Uplift'] / comparison_df['Top Decile Uplift'].max() * 0.3 +
        comparison_df['Optimal Gain ($)'] / comparison_df['Optimal Gain ($)'].max() * 0.2 +
        comparison_df['Correlation'] / comparison_df['Correlation'].max() * 0.2
    )
    best_model = comparison_df.loc[comparison_df['composite_score'].idxmax(), 'Model']
    
    if plot_curves:
        colors = ['green', 'blue', 'orange', 'red', 'purple', 'brown']
        model_colors = {name: colors[i % len(colors)] for i, name in enumerate(model_names)}
        
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)
        ax1 = fig.add_subplot(gs[0, 0])
        for model_name in model_names:
            qini_curve = individual_results[model_name]['qini_curve']
            x_qini = np.arange(len(qini_curve))
            ax1.plot(x_qini, qini_curve, linewidth=3, label=model_name, 
                    color=model_colors[model_name], alpha=0.8)
        ax1.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Random Baseline')
        ax1.set_title('Cumulative Gain Curves Comparison', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Number of Customers Targeted', fontsize=11)
        ax1.set_ylabel('Cumulative Incremental Gain', fontsize=11)
        ax1.legend(fontsize=10, loc='best')
        ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(gs[0, 1])
        for model_name in model_names:
            business_gain = individual_results[model_name]['business_gain']
            populations_pct = business_gain['populations_pct']
            gains = business_gain['gains']
            optimal_pct = business_gain['metrics']['optimal_targeting_pct']
            optimal_gain = business_gain['metrics']['optimal_gain']
            
            ax2.plot(populations_pct, gains, linewidth=3, label=model_name,
                    color=model_colors[model_name], alpha=0.8)
        
        ax2.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_title('Business Gain Comparison', fontsize=14, fontweight='bold')
        ax2.set_xlabel('% of Population Targeted', fontsize=11)
        ax2.set_ylabel('Net Profit ($)', fontsize=11)
        ax2.legend(fontsize=10, loc='best')
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        ax3 = fig.add_subplot(gs[0, 2])
        for model_name in model_names:
            business_gain = individual_results[model_name]['business_gain']
            populations_pct = business_gain['populations_pct']
            roi_curve = individual_results[model_name]['roi_curve']['roi']
            optimal_pct = business_gain['metrics']['optimal_targeting_pct']
            optimal_roi = business_gain['metrics']['optimal_roi']
            
            ax3.plot(populations_pct, roi_curve, linewidth=3, label=model_name,
                    color=model_colors[model_name], alpha=0.8)
        
        ax3.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
        ax3.axhline(100, color='orange', linestyle=':', linewidth=2, alpha=0.7, label='100% ROI')
        ax3.set_title('ROI Curves Comparison', fontsize=14, fontweight='bold')
        ax3.set_xlabel('% of Population Targeted', fontsize=11)
        ax3.set_ylabel('ROI (%)', fontsize=11)
        ax3.legend(fontsize=10, loc='best')
        ax3.grid(True, alpha=0.3)
        
        ax4 = fig.add_subplot(gs[1, 0])
        x = np.arange(10)  # 10 deciles
        width = 0.8 / len(model_names)
        
        for i, model_name in enumerate(model_names):
            deciles_df = individual_results[model_name]['deciles']
            offset = (i - len(model_names)/2 + 0.5) * width
            ax4.bar(x + offset, deciles_df['uplift'], width, 
                   label=model_name, color=model_colors[model_name], alpha=0.7, 
                   edgecolor='black', linewidth=1)
        
        ax4.axhline(0, color='black', linewidth=1)
        ax4.set_title('Uplift by Decile Comparison', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Decile (0=highest scored)', fontsize=11)
        ax4.set_ylabel('Uplift (Treatment - Control)', fontsize=11)
        ax4.set_xticks(x)
        ax4.set_xticklabels(deciles_df['decile'])
        ax4.legend(fontsize=9, loc='best')
        ax4.grid(True, alpha=0.3, axis='y')
        
        ax5 = fig.add_subplot(gs[1, 1])
        
        if len(model_names) < 2:
            ax5.text(0.5, 0.5, 'Need at least 2 models\nfor comparison', 
                    ha='center', va='center', transform=ax5.transAxes, fontsize=12)
            ax5.set_title('Gain Advantage', fontsize=14, fontweight='bold')
        else:
            first_model_name = model_names[0]
            second_model_name = model_names[1]
            
            business_gain_first = individual_results[first_model_name]['business_gain']
            business_gain_second = individual_results[second_model_name]['business_gain']
            
            first_pct = business_gain_first['populations_pct']
            first_gain = business_gain_first['gains']
            second_pct = business_gain_second['populations_pct']
            second_gain = business_gain_second['gains']
            
            reference_pct = first_pct
            
            if not np.array_equal(second_pct, reference_pct):
                second_gain_interp = np.interp(reference_pct, second_pct, second_gain)
            else:
                second_gain_interp = second_gain
            
            gain_diff = first_gain - second_gain_interp
            
            ax5.fill_between(reference_pct, 0, gain_diff, alpha=0.6, color='green', 
                            where=(gain_diff > 0), label=f'{first_model_name} Advantage')
            ax5.fill_between(reference_pct, 0, gain_diff, alpha=0.6, color='red',
                            where=(gain_diff <= 0), label=f'{second_model_name} Advantage')
            
            ax5.plot(reference_pct, gain_diff, linewidth=3,
                    color=model_colors[first_model_name], alpha=0.8)
            
            ax5.axhline(0, color='black', linewidth=2)
            ax5.set_title(f'Gain Advantage: {first_model_name} vs {second_model_name}', 
                         fontsize=14, fontweight='bold')
            ax5.set_xlabel('% of Population Targeted', fontsize=11)
            ax5.set_ylabel('Gain Difference ($)', fontsize=11)
            ax5.legend(fontsize=10, loc='best')
            ax5.grid(True, alpha=0.3)
            ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        plt.suptitle('Comprehensive Model Comparison', 
                    fontsize=20, fontweight='bold', y=0.995)
        
        if save_plots:
            filename = f"{plot_prefix}model_comparison.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    results = {
        'individual_results': individual_results,
        'comparison_metrics': comparison_df,
        'rankings': rankings,
        'best_overall_model': best_model,
        'recommendations': {
            'for_uplift_modeling': rankings['Top Decile Uplift'][0],
            'for_business_value': rankings['Optimal Gain'][0],
            'for_calibration': rankings['Correlation'][0]
        }
    }
    
    return results


def interpretability_pipeline(
    model_t,
    model_c,
    feature_names: List[str],
    X_train: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    T_train: Optional[np.ndarray] = None,
    top_n: int = 15,
    plot_importance: bool = True,
    plot_shap: bool = False,
    shap_sample_size: int = 100
) -> Dict:
    """
    Comprehensive interpretability pipeline for uplift models.
    
    This function provides multiple interpretability analyses:
    - Feature importance analysis (treatment vs control)
    - Differential importance (uplift drivers)
    - Feature interactions
    - Model behavior analysis
    
    Parameters:
    -----------
    model_t : trained model
        Treatment group model (must have feature_importances_ attribute)
    model_c : trained model
        Control group model (must have feature_importances_ attribute)
    feature_names : list
        List of feature names
    X_train : np.ndarray, optional
        Training features (for SHAP analysis if enabled)
    y_train : np.ndarray, optional
        Training targets (for additional analysis)
    T_train : np.ndarray, optional
        Treatment assignment (for additional analysis)
    top_n : int, default=15
        Number of top features to analyze
    plot_importance : bool, default=True
        Whether to plot feature importance
    plot_shap : bool, default=False
        Whether to compute and plot SHAP values (requires shap library)
    shap_sample_size : int, default=100
        Sample size for SHAP analysis
    
    Returns:
    --------
    dict : Interpretability results including:
        - 'feature_importance': DataFrame with feature importance analysis
        - 'top_uplift_drivers': List of top features driving uplift
        - 'top_treatment_features': List of top features for treatment group
        - 'top_control_features': List of top features for control group
        - 'interpretability_summary': Dictionary with summary statistics
    """
    print("="*80)
    print("INTERPRETABILITY PIPELINE")
    print("="*80)
    
    print("\nStep 1: Analyzing Feature Importance...")
    
    if plot_importance:
        importance_df = plot_feature_importance_uplift(
            model_t, model_c, feature_names, top_n=top_n
        )
    else:
        importance_t = model_t.feature_importances_ if hasattr(model_t, 'feature_importances_') else None
        importance_c = model_c.feature_importances_ if hasattr(model_c, 'feature_importances_') else None
        
        if importance_t is None or importance_c is None:
            raise ValueError("Models must have 'feature_importances_' attribute")
        
        importance_t_norm = importance_t / importance_t.sum() if importance_t.sum() > 0 else importance_t
        importance_c_norm = importance_c / importance_c.sum() if importance_c.sum() > 0 else importance_c
        
        diff_importance = importance_t_norm - importance_c_norm
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'treatment': importance_t_norm,
            'control': importance_c_norm,
            'diff': diff_importance,
            'aggregate': (importance_t_norm + importance_c_norm) / 2
        })
    
    # Identify top features
    top_uplift_drivers = importance_df.nlargest(top_n, 'diff')['feature'].tolist()
    top_treatment_features = importance_df.nlargest(top_n, 'treatment')['feature'].tolist()
    top_control_features = importance_df.nlargest(top_n, 'control')['feature'].tolist()
    
    print(f"\nFeature Importance Analysis Complete:")
    print(f"   Top {top_n} Uplift Drivers:")
    for i, feat in enumerate(top_uplift_drivers[:5], 1):
        diff_val = importance_df[importance_df['feature'] == feat]['diff'].values[0]
        print(f"      {i}. {feat}: {diff_val:.4f}")
    
    interaction_analysis = None
    if X_train is not None and y_train is not None and T_train is not None:
        print("\nStep 2: Analyzing Feature Interactions...")
        top_features = top_uplift_drivers[:10]
        feature_indices = [feature_names.index(f) for f in top_features if f in feature_names]
        
        interactions = []
        for feat_idx in feature_indices:
            feat_name = feature_names[feat_idx]
            feat_values = X_train[:, feat_idx]
            
            treated_mask = (T_train == 1)
            if treated_mask.sum() > 0:
                corr_treated = np.corrcoef(feat_values[treated_mask], y_train[treated_mask])[0, 1]
            else:
                corr_treated = 0
            
            control_mask = (T_train == 0)
            if control_mask.sum() > 0:
                corr_control = np.corrcoef(feat_values[control_mask], y_train[control_mask])[0, 1]
            else:
                corr_control = 0
            
            interactions.append({
                'feature': feat_name,
                'corr_treated': corr_treated if not np.isnan(corr_treated) else 0,
                'corr_control': corr_control if not np.isnan(corr_control) else 0,
                'corr_diff': (corr_treated if not np.isnan(corr_treated) else 0) - 
                            (corr_control if not np.isnan(corr_control) else 0)
            })
        
        interaction_analysis = pd.DataFrame(interactions)
        print(f"   Analyzed {len(interactions)} feature interactions")
    
    shap_values_treatment = None
    shap_values_control = None
    if plot_shap and X_train is not None:
        print("\nStep 3: Computing SHAP Values...")
        try:
            import shap
            
            sample_idx = np.random.choice(len(X_train), 
                                         min(shap_sample_size, len(X_train)), 
                                         replace=False)
            X_sample = X_train[sample_idx]
            
            if hasattr(model_t, 'predict'):
                explainer_t = shap.TreeExplainer(model_t)
                shap_values_treatment = explainer_t.shap_values(X_sample)
            
            if hasattr(model_c, 'predict'):
                explainer_c = shap.TreeExplainer(model_c)
                shap_values_control = explainer_c.shap_values(X_sample)
            
            print("   SHAP values computed")
            
            if shap_values_treatment is not None:
                plt.figure(figsize=(12, 8))
                shap.summary_plot(shap_values_treatment, X_sample, feature_names=feature_names, 
                                show=False, max_display=top_n)
                plt.title(f'SHAP Summary: Treatment Model (Top {top_n} Features)', 
                         fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.show()
            
        except ImportError:
            print("   SHAP library not installed. Skipping SHAP analysis.")
            print("   Install with: pip install shap")
        except Exception as e:
            print(f"   Error computing SHAP values: {e}")
    
    interpretability_summary = {
        'n_features': len(feature_names),
        'top_n_analyzed': top_n,
        'max_differential_importance': float(importance_df['diff'].abs().max()),
        'mean_differential_importance': float(importance_df['diff'].abs().mean()),
        'n_positive_differential': int((importance_df['diff'] > 0).sum()),
        'n_negative_differential': int((importance_df['diff'] < 0).sum())
    }
    
    results = {
        'feature_importance': importance_df,
        'top_uplift_drivers': top_uplift_drivers,
        'top_treatment_features': top_treatment_features,
        'top_control_features': top_control_features,
        'interaction_analysis': interaction_analysis,
        'shap_values_treatment': shap_values_treatment,
        'shap_values_control': shap_values_control,
        'interpretability_summary': interpretability_summary
    }
    
    print("\n" + "="*80)
    print("INTERPRETABILITY PIPELINE COMPLETE")
    print("="*80)
    
    return results


if __name__ == "__main__":
    print("="*80)
    print("EVALUATION PIPELINE MODULE")
    print("="*80)
    print("\nThis module provides:")
    print("1. evaluate_model_comprehensive() - Comprehensive model evaluation")
    print("2. interpretability_pipeline() - Model interpretability analysis")
    print("\nSee docstrings for usage examples.")
    print("="*80)

