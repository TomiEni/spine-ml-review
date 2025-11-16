"""
Data cleaning and preprocessing for spine ML systematic review.

This script processes raw extracted study data, validates entries,
and prepares data for meta-analysis.

Author: Oluwatomisin Enitan
Date: 2025
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import warnings
from pathlib import Path


class DataCleaner:
    """
    Clean and validate systematic review extraction data.
    
    Methods:
        load_data: Load raw CSV data
        validate_structure: Check required columns
        clean_numeric_fields: Parse and clean numeric values
        standardize_predictors: Harmonize predictor naming
        calculate_missing_values: Compute missing CIs if needed
        export_clean_data: Save processed data
    """
    
    def __init__(self, raw_data_path: str):
        """
        Initialize data cleaner.
        
        Args:
            raw_data_path: Path to raw extracted data CSV
        """
        self.raw_data_path = Path(raw_data_path)
        self.data = None
        self.cleaning_log = []
        
    def load_data(self) -> pd.DataFrame:
        """Load raw data from CSV."""
        print(f"Loading data from {self.raw_data_path}...")
        self.data = pd.read_csv(self.raw_data_path)
        self.cleaning_log.append(f"Loaded {len(self.data)} records")
        print(f"✓ Loaded {len(self.data)} records")
        return self.data
    
    def validate_structure(self) -> bool:
        """
        Validate that required columns exist.
        
        Returns:
            True if validation passes
        """
        required_cols = [
            'study', 'year', 'country', 'n', 'age_mean', 'female_pct',
            'procedure', 'outcome', 'predictor', 'OR', 'OR_lower', 'OR_upper',
            'validation_type', 'auroc', 'auroc_lower', 'auroc_upper'
        ]
        
        missing = set(required_cols) - set(self.data.columns)
        
        if missing:
            warnings.warn(f"Missing required columns: {missing}")
            self.cleaning_log.append(f"⚠ Missing columns: {missing}")
            return False
        
        print("✓ Data structure validated")
        self.cleaning_log.append("Data structure validated")
        return True
    
    def clean_numeric_fields(self):
        """Parse and clean numeric columns."""
        numeric_cols = ['n', 'age_mean', 'female_pct', 'OR', 'OR_lower', 
                       'OR_upper', 'auroc', 'auroc_lower', 'auroc_upper']
        
        for col in numeric_cols:
            if col in self.data.columns:
                # Remove any non-numeric characters except . and -
                self.data[col] = pd.to_numeric(
                    self.data[col].astype(str).str.replace(r'[^\d.-]', '', regex=True),
                    errors='coerce'
                )
        
        # Count missing values
        missing_counts = self.data[numeric_cols].isnull().sum()
        if missing_counts.any():
            print(f"⚠ Missing numeric values:\n{missing_counts[missing_counts > 0]}")
            self.cleaning_log.append(f"Missing values: {missing_counts[missing_counts > 0].to_dict()}")
        
        print("✓ Numeric fields cleaned")
    
    def standardize_predictors(self):
        """Standardize predictor variable naming."""
        predictor_mapping = {
            'opioid': 'preop_opioid_90d',
            'opioids': 'preop_opioid_90d',
            'chronic opioid': 'preop_opioid_90d',
            'depression': 'depression_anxiety',
            'anxiety': 'depression_anxiety',
            'mood disorder': 'depression_anxiety',
            'obesity': 'bmi_35_plus',
            'bmi': 'bmi_35_plus',
            'smoking': 'current_smoking',
            'tobacco': 'current_smoking',
            'age': 'age_over_65',
            'elderly': 'age_over_65',
            'odi': 'baseline_odi_40',
            'disability': 'baseline_odi_40',
            'symptom duration': 'symptom_duration_12mo',
            'chronicity': 'symptom_duration_12mo',
            'asa': 'asa_class_3_plus',
            'comorbidity': 'asa_class_3_plus'
        }
        
        # Apply mapping (case-insensitive)
        self.data['predictor_standardized'] = self.data['predictor'].str.lower()
        for old, new in predictor_mapping.items():
            mask = self.data['predictor_standardized'].str.contains(old, case=False, na=False)
            self.data.loc[mask, 'predictor_standardized'] = new
        
        # Count predictors
        predictor_counts = self.data['predictor_standardized'].value_counts()
        print(f"✓ Standardized {len(predictor_counts)} unique predictors")
        self.cleaning_log.append(f"Predictor counts: {predictor_counts.to_dict()}")
    
    def calculate_missing_values(self):
        """Calculate missing confidence intervals using standard formulas."""
        # Calculate SE from CI if available
        mask_has_ci = ~self.data['OR_lower'].isnull() & ~self.data['OR_upper'].isnull()
        
        if mask_has_ci.any():
            log_or = np.log(self.data.loc[mask_has_ci, 'OR'])
            log_or_lower = np.log(self.data.loc[mask_has_ci, 'OR_lower'])
            log_or_upper = np.log(self.data.loc[mask_has_ci, 'OR_upper'])
            
            self.data.loc[mask_has_ci, 'SE'] = (log_or_upper - log_or_lower) / (2 * 1.96)
        
        # Similar for AUROC
        mask_has_auroc_ci = ~self.data['auroc_lower'].isnull() & ~self.data['auroc_upper'].isnull()
        
        if mask_has_auroc_ci.any():
            self.data.loc[mask_has_auroc_ci, 'auroc_SE'] = (
                (self.data.loc[mask_has_auroc_ci, 'auroc_upper'] - 
                 self.data.loc[mask_has_auroc_ci, 'auroc_lower']) / (2 * 1.96)
            )
        
        print("✓ Calculated standard errors")
    
    def flag_quality_issues(self) -> pd.DataFrame:
        """
        Flag potential data quality issues.
        
        Returns:
            DataFrame of flagged records
        """
        issues = []
        
        # Check for implausible ORs
        implausible_or = (self.data['OR'] < 0.1) | (self.data['OR'] > 50)
        if implausible_or.any():
            issues.append({
                'issue': 'Implausible OR values',
                'count': implausible_or.sum(),
                'studies': self.data.loc[implausible_or, 'study'].tolist()
            })
        
        # Check for wide CIs (may indicate small samples)
        if 'SE' in self.data.columns:
            wide_ci = self.data['SE'] > 1.0
            if wide_ci.any():
                issues.append({
                    'issue': 'Very wide confidence intervals',
                    'count': wide_ci.sum(),
                    'studies': self.data.loc[wide_ci, 'study'].tolist()
                })
        
        # Check for missing key fields
        for col in ['n', 'OR', 'auroc']:
            missing = self.data[col].isnull()
            if missing.any():
                issues.append({
                    'issue': f'Missing {col}',
                    'count': missing.sum(),
                    'studies': self.data.loc[missing, 'study'].tolist()
                })
        
        issues_df = pd.DataFrame(issues)
        
        if len(issues_df) > 0:
            print(f"⚠ {len(issues)} potential quality issues identified")
            print(issues_df)
        else:
            print("✓ No major quality issues detected")
        
        return issues_df
    
    def export_clean_data(self, output_path: str):
        """
        Export cleaned data to CSV.
        
        Args:
            output_path: Path for output CSV
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.data.to_csv(output_path, index=False)
        print(f"✓ Clean data exported to {output_path}")
        
        # Export cleaning log
        log_path = output_path.parent / 'cleaning_log.txt'
        with open(log_path, 'w') as f:
            f.write("Data Cleaning Log\n")
            f.write("=" * 50 + "\n\n")
            f.write("\n".join(self.cleaning_log))
        
        print(f"✓ Cleaning log saved to {log_path}")
    
    def run_full_pipeline(self, output_path: str) -> pd.DataFrame:
        """
        Execute complete cleaning pipeline.
        
        Args:
            output_path: Path for cleaned data output
            
        Returns:
            Cleaned DataFrame
        """
        print("\n" + "="*50)
        print("DATA CLEANING PIPELINE")
        print("="*50 + "\n")
        
        # Load data
        self.load_data()
        
        # Validate structure
        if not self.validate_structure():
            raise ValueError("Data validation failed. Check required columns.")
        
        # Clean numeric fields
        self.clean_numeric_fields()
        
        # Standardize predictors
        self.standardize_predictors()
        
        # Calculate derived values
        self.calculate_missing_values()
        
        # Flag quality issues
        quality_issues = self.flag_quality_issues()
        if len(quality_issues) > 0:
            quality_issues.to_csv(
                Path(output_path).parent / 'quality_flags.csv',
                index=False
            )
        
        # Export
        self.export_clean_data(output_path)
        
        print("\n" + "="*50)
        print("CLEANING COMPLETE")
        print("="*50 + "\n")
        
        return self.data


def main():
    """Main execution function."""
    # Initialize cleaner
    cleaner = DataCleaner('data/raw_data.csv')
    
    # Run pipeline
    clean_data = cleaner.run_full_pipeline('data/processed_data.csv')
    
    # Print summary statistics
    print("\n=== SUMMARY STATISTICS ===\n")
    print(f"Total studies: {clean_data['study'].nunique()}")
    print(f"Total patients: {clean_data['n'].sum():,.0f}")
    print(f"Countries: {clean_data['country'].nunique()}")
    print(f"Year range: {clean_data['year'].min()}-{clean_data['year'].max()}")
    print(f"\nOutcome distribution:")
    print(clean_data['outcome'].value_counts())
    print(f"\nValidation types:")
    print(clean_data['validation_type'].value_counts())


if __name__ == "__main__":
    main()
