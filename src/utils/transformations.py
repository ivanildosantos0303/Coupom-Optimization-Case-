import ast
import re
import numpy as np
import pandas as pd

def parse_channels(channels):
    """
    Parse channels from various formats to a list.
    
    Handles:
    - List objects: [1, 2, 3]
    - String lists: "['web', 'email']"
    - PySpark List format: "List(web, email, mobile)"
    - Comma-separated: "web, email, mobile"
    - Single value: "web"
    - None/NaN: []
    """
    if pd.isna(channels) or channels is None:
        return []
    
    if isinstance(channels, (list, np.ndarray)):
        return list(channels)
    
    channels_str = str(channels).strip()
    
    if not channels_str or channels_str.lower() in ['none', 'nan', 'null', '[]']:
        return []
    
    try:
        parsed = ast.literal_eval(channels_str)
        if isinstance(parsed, list):
            return [str(item).strip().strip('"\'') for item in parsed if item]
    except (ValueError, SyntaxError):
        pass
    
    if channels_str.startswith('List(') and channels_str.endswith(')'):
        content = channels_str[5:-1]
        items = [item.strip() for item in content.split(',')]
        return items
    
    if ',' in channels_str:
        items = [item.strip() for item in channels_str.split(',')]
        items = [item.strip('[]()') for item in items]
        return items
    
    return [channels_str.strip('[]()')]


def encode_channels_multi_hot(df, channels_col='channels'):
    """
    Convert channels array to multi-hot encoded features.
    
    Handles channels stored as:
    - Lists/arrays: ["web", "email"]
    - String lists: "['web', 'email']"
    - PySpark format: "List(web, email, mobile)"
    - Comma-separated: "web, email, mobile"
    
    Each channel becomes a binary feature:
    - channel_web: 1 if "web" in channels, else 0
    - channel_email: 1 if "email" in channels, else 0
    - channel_mobile: 1 if "mobile" in channels, else 0
    - channel_social: 1 if "social" in channels, else 0
    
    Parameters:
    -----------
    df : DataFrame
        Input dataframe with channels column
    channels_col : str
        Name of channels column
    
    Returns:
    --------
    df_encoded : DataFrame
        Dataframe with channel_* binary features added
    """
    df_encoded = df.copy()
    
    df_encoded['_channels_parsed'] = df_encoded[channels_col].apply(parse_channels)
    
    all_channels = set()
    for channels_list in df_encoded['_channels_parsed']:
        if isinstance(channels_list, list):
            all_channels.update(channels_list)
    
    for channel in sorted(all_channels):
        feature_name = f'channel_{channel}'
        df_encoded[feature_name] = df_encoded['_channels_parsed'].apply(
            lambda x: 1 if isinstance(x, list) and channel in x else 0
        )
    
    df_encoded = df_encoded.drop(columns=['_channels_parsed'])
    
    return df_encoded

import numpy as np
import pandas as pd

def remove_outliers_iqr(df, numerical_features, iqr_multiplier=1.5, method='remove', return_outlier_info=False):
    """
    Remove or cap outliers from numerical features using IQR (Interquartile Range) method.
    
    Parameters:
    -----------
    df : DataFrame
        Input dataframe
    numerical_features : list
        List of numerical feature column names to process
    iqr_multiplier : float, default=1.5
        Multiplier for IQR to define outlier bounds
        - 1.5 = standard (detects ~5% outliers)
        - 3.0 = conservative (detects ~0.3% outliers)
    method : str, default='remove'
        - 'remove': Remove rows with outliers in any feature
        - 'cap': Cap outliers at bounds (winsorization)
        - 'remove_per_feature': Remove outliers per feature independently
    return_outlier_info : bool, default=False
        If True, returns dictionary with outlier statistics
        
    Returns:
    --------
    df_cleaned : DataFrame
        Dataframe with outliers handled
    outlier_info : dict (optional)
        Dictionary with outlier statistics per feature
    """
    df_cleaned = df.copy()
    outlier_info = {}
    
    available_features = [col for col in numerical_features if col in df.columns]
    
    if not available_features:
        print("No numerical features found in dataframe")
        return df_cleaned if not return_outlier_info else (df_cleaned, {})
    
    print(f"Processing {len(available_features)} numerical features for outlier removal...")
    
    outlier_bounds = {}
    outlier_masks = {}
    
    for col in available_features:
        if df[col].nunique() <= 1:
            continue
            
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        if IQR == 0:
            continue
        
        lower_bound = Q1 - iqr_multiplier * IQR
        upper_bound = Q3 + iqr_multiplier * IQR
        
        outliers_low = df[col] < lower_bound
        outliers_high = df[col] > upper_bound
        outliers_mask = outliers_low | outliers_high
        
        outlier_bounds[col] = {
            'Q1': Q1,
            'Q3': Q3,
            'IQR': IQR,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound
        }
        
        outlier_masks[col] = outliers_mask
        
        n_outliers = outliers_mask.sum()
        outlier_pct = (n_outliers / len(df)) * 100
        
        outlier_info[col] = {
            'n_outliers': n_outliers,
            'outlier_pct': outlier_pct,
            'outliers_low': outliers_low.sum(),
            'outliers_high': outliers_high.sum(),
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'min': df[col].min(),
            'max': df[col].max(),
            'mean': df[col].mean(),
            'median': df[col].median()
        }
    
    if method == 'remove':
        combined_outlier_mask = pd.Series(False, index=df.index)
        for col, mask in outlier_masks.items():
            combined_outlier_mask |= mask
        
        n_removed = combined_outlier_mask.sum()
        df_cleaned = df_cleaned[~combined_outlier_mask].reset_index(drop=True)
        print(f"Removed {n_removed:,} rows ({n_removed/len(df)*100:.2f}%) with outliers")
        
    elif method == 'cap':
        for col, bounds in outlier_bounds.items():
            df_cleaned[col] = df_cleaned[col].clip(
                lower=bounds['lower_bound'],
                upper=bounds['upper_bound']
            )
        print(f"Capped outliers at IQR bounds for {len(outlier_bounds)} features")
        
    elif method == 'remove_per_feature':
        for col, mask in outlier_masks.items():
            n_removed = mask.sum()
            if n_removed > 0:
                df_cleaned = df_cleaned[~mask].reset_index(drop=True)
                print(f"  {col}: Removed {n_removed:,} outliers ({n_removed/len(df)*100:.2f}%)")
    
    print("\nOutlier Summary:")
    print(f"{'Feature':<30} {'Outliers':<12} {'Outlier %':<12} {'Lower Bound':<15} {'Upper Bound':<15}")
    print("-" * 84)
    
    for col, info in sorted(outlier_info.items(), key=lambda x: x[1]['outlier_pct'], reverse=True):
        if info['n_outliers'] > 0:
            print(f"{col:<30} {info['n_outliers']:<12,} {info['outlier_pct']:<12.2f} "
                  f"{info['lower_bound']:<15.2f} {info['upper_bound']:<15.2f}")
    
    if return_outlier_info:
        return df_cleaned, outlier_info
    
    return df_cleaned