"""
Meta-analysis functions for spine surgery ML systematic review.

This module implements random-effects meta-analysis for pooled effect sizes,
heterogeneity assessment, and publication bias testing.

Author: Oluwatomisin Enitan
Date: 2025
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Tuple, Dict, Optional
import warnings


class MetaAnalysis:
    """
    Perform random-effects meta-analysis using DerSimonian-Laird method.
    
    Attributes:
        data (pd.DataFrame): Study-level data
        outcome (str): Outcome variable name
        
    Methods:
        calculate_pooled_effect: Compute pooled odds ratio
        heterogeneity_stats: Calculate I² and Q statistics
        eggers_test: Test for publication bias
        generate_forest_plot_data: Prepare data for forest plots
    """
    
    def __init__(self, data: pd.DataFrame, outcome: str):
        """
        Initialize meta-analysis object.
        
        Args:
            data: DataFrame with columns ['study', 'OR', 'OR_lower', 'OR_upper', 'n']
            outcome: Name of outcome being analyzed
        """
        self.data = data.copy()
        self.outcome = outcome
        self._validate_data()
        
    def _validate_data(self):
        """Validate input data structure."""
        required_cols = ['study', 'OR', 'OR_lower', 'OR_upper', 'n']
        missing = set(required_cols) - set(self.data.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
            
        if (self.data['OR'] <= 0).any():
            warnings.warn("Some OR values are <= 0. Check your data.")
            
    def calculate_pooled_effect(self) -> Dict[str, float]:
        """
        Calculate pooled odds ratio using random-effects model.
        
        Returns:
            Dictionary with pooled OR, CI, p-value, and tau²
            
        References:
            DerSimonian & Laird (1986). Meta-analysis in clinical trials.
        """
        # Convert OR to log scale
        log_or = np.log(self.data['OR'])
        log_or_lower = np.log(self.data['OR_lower'])
        log_or_upper = np.log(self.data['OR_upper'])
        
        # Calculate standard errors
        se = (log_or_upper - log_or_lower) / (2 * 1.96)
        
        # Calculate weights (inverse variance)
        weights = 1 / (se ** 2)
        
        # Fixed-effect estimate
        fixed_effect = np.sum(weights * log_or) / np.sum(weights)
        
        # Q statistic for heterogeneity
        Q = np.sum(weights * (log_or - fixed_effect) ** 2)
        df = len(self.data) - 1
        
        # Between-study variance (tau²)
        C = np.sum(weights) - np.sum(weights ** 2) / np.sum(weights)
        tau2 = max(0, (Q - df) / C)
        
        # Random-effects weights
        re_weights = 1 / (se ** 2 + tau2)
        
        # Pooled estimate
        pooled_log_or = np.sum(re_weights * log_or) / np.sum(re_weights)
        pooled_se = np.sqrt(1 / np.sum(re_weights))
        
        # Confidence interval
        z_critical = 1.96
        ci_lower = pooled_log_or - z_critical * pooled_se
        ci_upper = pooled_log_or + z_critical * pooled_se
        
        # P-value
        z_score = pooled_log_or / pooled_se
        p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
        
        # Convert back to OR scale
        return {
            'pooled_OR': np.exp(pooled_log_or),
            'OR_lower': np.exp(ci_lower),
            'OR_upper': np.exp(ci_upper),
            'p_value': p_value,
            'tau2': tau2,
            'se': pooled_se
        }
    
    def heterogeneity_stats(self) -> Dict[str, float]:
        """
        Calculate heterogeneity statistics (I², Q, p-value).
        
        Returns:
            Dictionary with I², Q statistic, df, and p-value
            
        References:
            Higgins & Thompson (2002). Quantifying heterogeneity in meta-analysis.
        """
        log_or = np.log(self.data['OR'])
        log_or_lower = np.log(self.data['OR_lower'])
        log_or_upper = np.log(self.data['OR_upper'])
        
        se = (log_or_upper - log_or_lower) / (2 * 1.96)
        weights = 1 / (se ** 2)
        
        fixed_effect = np.sum(weights * log_or) / np.sum(weights)
        Q = np.sum(weights * (log_or - fixed_effect) ** 2)
        
        df = len(self.data) - 1
        p_value = 1 - stats.chi2.cdf(Q, df)
        
        # I² statistic
        I2 = max(0, ((Q - df) / Q) * 100)
        
        return {
            'Q': Q,
            'df': df,
            'p_heterogeneity': p_value,
            'I2': I2
        }
    
    def eggers_test(self) -> Dict[str, float]:
        """
        Perform Egger's test for publication bias.
        
        Returns:
            Dictionary with regression intercept, SE, t-statistic, and p-value
            
        References:
            Egger et al. (1997). Bias in meta-analysis detected by a simple test.
        """
        log_or = np.log(self.data['OR'])
        log_or_lower = np.log(self.data['OR_lower'])
        log_or_upper = np.log(self.data['OR_upper'])
        
        se = (log_or_upper - log_or_lower) / (2 * 1.96)
        precision = 1 / se
        
        # Regression: effect size ~ precision
        from scipy.stats import linregress
        slope, intercept, r_value, p_value, std_err = linregress(precision, log_or)
        
        return {
            'intercept': intercept,
            'se_intercept': std_err,
            'p_value': p_value,
            'interpretation': 'Significant asymmetry' if p_value < 0.05 else 'No significant asymmetry'
        }
    
    def generate_forest_plot_data(self) -> pd.DataFrame:
        """
        Prepare data structure for forest plot visualization.
        
        Returns:
            DataFrame with study-level and pooled estimates
        """
        pooled = self.calculate_pooled_effect()
        
        # Add pooled estimate row
        pooled_row = pd.DataFrame({
            'study': ['Pooled (Random Effects)'],
            'OR': [pooled['pooled_OR']],
            'OR_lower': [pooled['OR_lower']],
            'OR_upper': [pooled['OR_upper']],
            'n': [self.data['n'].sum()],
            'is_pooled': [True]
        })
        
        plot_data = pd.concat([
            self.data.assign(is_pooled=False),
            pooled_row
        ], ignore_index=True)
        
        return plot_data


def run_predictor_meta_analysis(data_path: str, output_path: str):
    """
    Run meta-analysis for all predictors across outcomes.
    
    Args:
        data_path: Path to processed data CSV
        output_path: Path to save results
        
    Returns:
        DataFrame with pooled estimates for each predictor
    """
    df = pd.read_csv(data_path)
    
    # Predictors to analyze
    predictors = [
        'preop_opioid_90d',
        'depression_anxiety',
        'bmi_35_plus',
        'diabetes',
        'current_smoking',
        'age_over_65',
        'baseline_odi_40',
        'symptom_duration_12mo',
        'asa_class_3_plus'
    ]
    
    results = []
    
    for predictor in predictors:
        # Filter data for this predictor
        pred_data = df[df['predictor'] == predictor].copy()
        
        if len(pred_data) < 2:
            print(f"Insufficient studies for {predictor}, skipping...")
            continue
        
        # Run meta-analysis
        ma = MetaAnalysis(pred_data, outcome='composite')
        pooled = ma.calculate_pooled_effect()
        hetero = ma.heterogeneity_stats()
        
        results.append({
            'Predictor': predictor.replace('_', ' ').title(),
            'Studies (n)': len(pred_data),
            'Studies (%)': f"{len(pred_data)}/{len(df['study'].unique())} ({100*len(pred_data)/len(df['study'].unique()):.0f}%)",
            'Pooled OR': f"{pooled['pooled_OR']:.2f}",
            '95% CI': f"({pooled['OR_lower']:.2f}-{pooled['OR_upper']:.2f})",
            'p-value': f"{pooled['p_value']:.3f}",
            'I²': f"{hetero['I2']:.1f}%",
            'tau²': f"{pooled['tau2']:.3f}"
        })
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    print(f"Meta-analysis results saved to {output_path}")
    
    return results_df


if __name__ == "__main__":
    # Example usage
    print("Running meta-analysis pipeline...")
    
    # Run meta-analysis
    results = run_predictor_meta_analysis(
        data_path='data/processed_data.csv',
        output_path='tables/meta_analysis_results.csv'
    )
    
    print("\n=== Meta-Analysis Complete ===")
    print(results.to_string(index=False))
