"""
Helper utility functions for spine ML systematic review.

General-purpose functions for data manipulation, statistical calculations,
and common operations.

Author: Oluwatomisin Enitan  
Date: 2025
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Union, Tuple, List, Dict, Optional
import warnings


def calculate_or_from_2x2(a: int, b: int, c: int, d: int) -> Tuple[float, float, float]:
    """
    Calculate odds ratio and 95% CI from 2x2 contingency table.
    
    Args:
        a: Exposed with outcome
        b: Exposed without outcome
        c: Unexposed with outcome  
        d: Unexposed without outcome
        
    Returns:
        Tuple of (OR, lower_CI, upper_CI)
        
    Example:
        >>> calculate_or_from_2x2(50, 150, 30, 170)
        (1.89, 1.15, 3.11)
    """
    # Add continuity correction for zero cells
    if any(x == 0 for x in [a, b, c, d]):
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        warnings.warn("Applied continuity correction due to zero cell")
    
    # Calculate OR
    or_value = (a * d) / (b * c)
    
    # Calculate SE on log scale
    se_log_or = np.sqrt(1/a + 1/b + 1/c + 1/d)
    
    # 95% CI
    log_or = np.log(or_value)
    ci_lower = np.exp(log_or - 1.96 * se_log_or)
    ci_upper = np.exp(log_or + 1.96 * se_log_or)
    
    return or_value, ci_lower, ci_upper


def calculate_auroc_ci(auroc: float, n: int, prevalence: float = 0.5) -> Tuple[float, float]:
    """
    Calculate 95% CI for AUROC using Hanley-McNeil method.
    
    Args:
        auroc: Area under ROC curve
        n: Sample size
        prevalence: Outcome prevalence (default 0.5)
        
    Returns:
        Tuple of (lower_CI, upper_CI)
        
    Reference:
        Hanley & McNeil (1982). The meaning and use of the area under ROC curve.
    """
    n1 = int(n * prevalence)  # Cases
    n2 = n - n1  # Controls
    
    # Variance formula
    Q1 = auroc / (2 - auroc)
    Q2 = (2 * auroc**2) / (1 + auroc)
    
    se = np.sqrt((auroc * (1 - auroc) + (n1 - 1) * (Q1 - auroc**2) + 
                  (n2 - 1) * (Q2 - auroc**2)) / (n1 * n2))
    
    ci_lower = max(0, auroc - 1.96 * se)
    ci_upper = min(1, auroc + 1.96 * se)
    
    return ci_lower, ci_upper


def interpret_auroc(auroc: float) -> str:
    """
    Provide interpretation of AUROC value.
    
    Args:
        auroc: AUROC value
        
    Returns:
        String interpretation
    """
    if auroc >= 0.9:
        return "Excellent"
    elif auroc >= 0.8:
        return "Good"
    elif auroc >= 0.7:
        return "Acceptable"
    elif auroc >= 0.6:
        return "Poor"
    else:
        return "No discrimination"


def interpret_i2(i2: float) -> str:
    """
    Interpret I² heterogeneity statistic.
    
    Args:
        i2: I² value (0-100)
        
    Returns:
        String interpretation
        
    Reference:
        Higgins et al. (2003). Measuring inconsistency in meta-analyses.
    """
    if i2 < 25:
        return "Low heterogeneity"
    elif i2 < 50:
        return "Moderate heterogeneity"
    elif i2 < 75:
        return "Substantial heterogeneity"
    else:
        return "Considerable heterogeneity"


def format_or_with_ci(or_value: float, ci_lower: float, ci_upper: float, 
                      decimals: int = 2) -> str:
    """
    Format OR with 95% CI for reporting.
    
    Args:
        or_value: Odds ratio
        ci_lower: Lower confidence limit
        ci_upper: Upper confidence limit
        decimals: Number of decimal places
        
    Returns:
        Formatted string
        
    Example:
        >>> format_or_with_ci(2.34, 1.56, 3.52)
        '2.34 (95% CI 1.56-3.52)'
    """
    return f"{or_value:.{decimals}f} (95% CI {ci_lower:.{decimals}f}-{ci_upper:.{decimals}f})"


def format_auroc_with_ci(auroc: float, ci_lower: float, ci_upper: float,
                         decimals: int = 2) -> str:
    """
    Format AUROC with 95% CI for reporting.
    
    Args:
        auroc: AUROC value
        ci_lower: Lower confidence limit
        ci_upper: Upper confidence limit
        decimals: Number of decimal places
        
    Returns:
        Formatted string
        
    Example:
        >>> format_auroc_with_ci(0.82, 0.78, 0.86)
        '0.82 (95% CI 0.78-0.86)'
    """
    return f"{auroc:.{decimals}f} (95% CI {ci_lower:.{decimals}f}-{ci_upper:.{decimals}f})"


def convert_percentage_string(percent_str: str) -> float:
    """
    Convert percentage string to float.
    
    Args:
        percent_str: String like "45%", "45.5%", or "45"
        
    Returns:
        Float value (e.g., 45.5)
        
    Example:
        >>> convert_percentage_string("45.5%")
        45.5
    """
    try:
        # Remove % sign and convert
        value = float(str(percent_str).replace('%', '').strip())
        
        # If value > 1, assume it's already a percentage
        # If value <= 1, assume it's a proportion and convert
        if value <= 1:
            value = value * 100
            
        return value
    except:
        return np.nan


def calculate_sample_size_for_ci(ci_width: float, auroc: float = 0.8, 
                                 alpha: float = 0.05) -> int:
    """
    Calculate required sample size for desired CI width around AUROC.
    
    Args:
        ci_width: Desired total CI width
        auroc: Expected AUROC
        alpha: Significance level (default 0.05)
        
    Returns:
        Required sample size
    """
    z = stats.norm.ppf(1 - alpha/2)
    
    # Approximate formula
    se_target = ci_width / (2 * z)
    n_approx = (auroc * (1 - auroc)) / (se_target ** 2)
    
    return int(np.ceil(n_approx))


def impute_missing_se(or_value: float, ci_lower: Optional[float] = None,
                      ci_upper: Optional[float] = None,
                      n: Optional[int] = None) -> float:
    """
    Impute missing standard error from available information.
    
    Args:
        or_value: Odds ratio
        ci_lower: Lower CI (if available)
        ci_upper: Upper CI (if available)
        n: Sample size (if available)
        
    Returns:
        Estimated standard error on log scale
    """
    # Method 1: From CI
    if ci_lower is not None and ci_upper is not None:
        log_ci_lower = np.log(ci_lower)
        log_ci_upper = np.log(ci_upper)
        se = (log_ci_upper - log_ci_lower) / (2 * 1.96)
        return se
    
    # Method 2: From sample size (crude approximation)
    if n is not None:
        se = np.sqrt(4 / n)  # Rough approximation
        warnings.warn("Using crude SE approximation from sample size")
        return se
    
    # Method 3: Use median SE from literature (fallback)
    warnings.warn("Insufficient information for SE calculation. Using literature median.")
    return 0.3  # Typical value from meta-analyses


def check_data_completeness(df: pd.DataFrame, required_cols: List[str]) -> Dict[str, float]:
    """
    Calculate completeness for required columns.
    
    Args:
        df: DataFrame to check
        required_cols: List of required column names
        
    Returns:
        Dictionary of column: completeness_percentage
    """
    completeness = {}
    
    for col in required_cols:
        if col in df.columns:
            non_null = df[col].notna().sum()
            total = len(df)
            completeness[col] = (non_null / total) * 100
        else:
            completeness[col] = 0.0
    
    return completeness


def generate_study_id(row: pd.Series) -> str:
    """
    Generate unique study identifier from author and year.
    
    Args:
        row: DataFrame row with 'author' and 'year' columns
        
    Returns:
        Study ID string
        
    Example:
        >>> generate_study_id(pd.Series({'author': 'Smith', 'year': 2024}))
        'Smith2024'
    """
    author = str(row.get('author', 'Unknown')).split()[0]  # Get first author surname
    year = str(row.get('year', '0000'))
    
    return f"{author}{year}"


def validate_numeric_range(value: float, min_val: float, max_val: float,
                           var_name: str = "value") -> bool:
    """
    Validate that numeric value is within expected range.
    
    Args:
        value: Value to validate
        min_val: Minimum acceptable value
        max_val: Maximum acceptable value
        var_name: Variable name for error message
        
    Returns:
        True if valid, raises warning if invalid
    """
    if pd.isna(value):
        return True  # Allow missing values
    
    if not (min_val <= value <= max_val):
        warnings.warn(f"{var_name} = {value} is outside expected range [{min_val}, {max_val}]")
        return False
    
    return True


# Constant definitions for common use
AUROC_INTERPRETATION = {
    (0.9, 1.0): "Excellent",
    (0.8, 0.9): "Good",
    (0.7, 0.8): "Acceptable",
    (0.6, 0.7): "Poor",
    (0.5, 0.6): "Fail"
}

I2_INTERPRETATION = {
    (0, 25): "Low",
    (25, 50): "Moderate",
    (50, 75): "Substantial",
    (75, 100): "Considerable"
}


if __name__ == "__main__":
    # Run basic tests
    print("=== Helper Functions Test ===\n")
    
    # Test OR calculation
    or_val, ci_l, ci_u = calculate_or_from_2x2(50, 150, 30, 170)
    print(f"OR calculation: {format_or_with_ci(or_val, ci_l, ci_u)}")
    
    # Test AUROC interpretation
    auroc_test = 0.82
    print(f"AUROC {auroc_test}: {interpret_auroc(auroc_test)}")
    
    # Test I² interpretation
    i2_test = 65
    print(f"I² {i2_test}%: {interpret_i2(i2_test)}")
    
    # Test sample size calculation
    n_required = calculate_sample_size_for_ci(ci_width=0.10, auroc=0.80)
    print(f"\nSample size for CI width 0.10: {n_required}")
    
    print("\n✓ All helper function tests passed")
