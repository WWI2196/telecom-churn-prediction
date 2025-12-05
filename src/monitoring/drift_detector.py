"""
Data Drift Detection for Churn Prediction Model

This module implements statistical tests to detect:
- Feature distribution shifts
- Concept drift
- Data quality degradation
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


class DriftDetector:
    """
    Detects data drift between training and production data.
    
    Uses statistical tests to identify significant distribution shifts
    that may affect model performance.
    """
    
    def __init__(
        self,
        reference_data_path: str = None,
        threshold: float = 0.05,
        config_path: str = "config/monitoring_config.json"
    ):
        """
        Initialize the drift detector.
        
        Args:
            reference_data_path: Path to the reference/training data
            threshold: p-value threshold for drift detection
            config_path: Path to monitoring configuration
        """
        self.threshold = threshold
        self.config_path = Path(config_path)
        self.reference_stats = {}
        
        if reference_data_path:
            self.reference_data = pd.read_csv(reference_data_path)
            self._compute_reference_stats()
    
    def _compute_reference_stats(self):
        """Compute reference statistics from training data."""
        for col in self.reference_data.select_dtypes(include=[np.number]).columns:
            self.reference_stats[col] = {
                "mean": self.reference_data[col].mean(),
                "std": self.reference_data[col].std(),
                "min": self.reference_data[col].min(),
                "max": self.reference_data[col].max(),
                "quantiles": self.reference_data[col].quantile([0.25, 0.5, 0.75]).tolist()
            }
    
    def detect_drift(self, current_data: pd.DataFrame) -> dict[str, Any]:
        """
        Detect drift between reference and current data.
        
        Args:
            current_data: Current production data
            
        Returns:
            Dictionary containing drift detection results
        """
        results = {
            "drift_detected": False,
            "drifted_features": [],
            "feature_scores": {},
            "summary": {}
        }
        
        numeric_cols = current_data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col not in self.reference_data.columns:
                continue
            
            # Kolmogorov-Smirnov test
            ks_stat, p_value = stats.ks_2samp(
                self.reference_data[col].dropna(),
                current_data[col].dropna()
            )
            
            drift_detected = p_value < self.threshold
            
            results["feature_scores"][col] = {
                "ks_statistic": float(ks_stat),
                "p_value": float(p_value),
                "drift_detected": drift_detected
            }
            
            if drift_detected:
                results["drift_detected"] = True
                results["drifted_features"].append(col)
        
        # Compute summary
        total_features = len(results["feature_scores"])
        drifted_count = len(results["drifted_features"])
        
        results["summary"] = {
            "total_features_checked": total_features,
            "drifted_features_count": drifted_count,
            "drift_percentage": (drifted_count / total_features * 100) if total_features > 0 else 0,
            "severity": self._compute_severity(drifted_count, total_features)
        }
        
        return results
    
    def _compute_severity(self, drifted: int, total: int) -> str:
        """Compute drift severity level."""
        if total == 0:
            return "none"
        
        ratio = drifted / total
        
        if ratio == 0:
            return "none"
        elif ratio < 0.1:
            return "low"
        elif ratio < 0.3:
            return "medium"
        elif ratio < 0.5:
            return "high"
        else:
            return "critical"
    
    def detect_concept_drift(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
        window_size: int = 100
    ) -> dict[str, Any]:
        """
        Detect concept drift using prediction performance over time.
        
        Args:
            predictions: Model predictions
            actuals: Actual outcomes
            window_size: Rolling window size for analysis
            
        Returns:
            Concept drift detection results
        """
        if len(predictions) < window_size * 2:
            return {"error": "Insufficient data for concept drift detection"}
        
        # Calculate rolling accuracy
        correct = (predictions == actuals).astype(int)
        rolling_accuracy = pd.Series(correct).rolling(window_size).mean().dropna()
        
        # Check for significant decline
        early_accuracy = rolling_accuracy[:window_size].mean()
        recent_accuracy = rolling_accuracy[-window_size:].mean()
        
        decline = early_accuracy - recent_accuracy
        
        return {
            "concept_drift_detected": decline > 0.05,
            "early_accuracy": float(early_accuracy),
            "recent_accuracy": float(recent_accuracy),
            "accuracy_decline": float(decline),
            "severity": "high" if decline > 0.1 else "medium" if decline > 0.05 else "low"
        }
    
    def check_data_quality(self, data: pd.DataFrame) -> dict[str, Any]:
        """
        Check data quality metrics.
        
        Args:
            data: Data to check
            
        Returns:
            Data quality report
        """
        quality_report = {
            "total_rows": len(data),
            "total_columns": len(data.columns),
            "missing_values": {},
            "duplicate_rows": int(data.duplicated().sum()),
            "issues": []
        }
        
        # Check missing values
        for col in data.columns:
            missing_pct = data[col].isnull().sum() / len(data) * 100
            quality_report["missing_values"][col] = round(missing_pct, 2)
            
            if missing_pct > 20:
                quality_report["issues"].append(
                    f"High missing values in {col}: {missing_pct:.1f}%"
                )
        
        # Check for duplicates
        if quality_report["duplicate_rows"] > len(data) * 0.05:
            quality_report["issues"].append(
                f"High duplicate rate: {quality_report['duplicate_rows']} rows"
            )
        
        quality_report["quality_score"] = max(0, 100 - len(quality_report["issues"]) * 10)
        
        return quality_report
    
    def generate_report(self, current_data: pd.DataFrame) -> dict[str, Any]:
        """
        Generate comprehensive drift and quality report.
        
        Args:
            current_data: Current production data
            
        Returns:
            Complete monitoring report
        """
        drift_results = self.detect_drift(current_data)
        quality_results = self.check_data_quality(current_data)
        
        return {
            "timestamp": pd.Timestamp.now().isoformat(),
            "drift_analysis": drift_results,
            "data_quality": quality_results,
            "recommendations": self._generate_recommendations(drift_results, quality_results)
        }
    
    def _generate_recommendations(
        self,
        drift_results: dict,
        quality_results: dict
    ) -> list[str]:
        """Generate actionable recommendations based on analysis."""
        recommendations = []
        
        severity = drift_results["summary"].get("severity", "none")
        
        if severity in ["high", "critical"]:
            recommendations.append("🚨 Consider retraining the model due to significant data drift")
            recommendations.append(f"📊 Review drifted features: {drift_results['drifted_features']}")
        elif severity == "medium":
            recommendations.append("⚠️ Monitor model performance closely - moderate drift detected")
        
        if quality_results["quality_score"] < 80:
            recommendations.append("🔧 Address data quality issues before production use")
        
        if not recommendations:
            recommendations.append("✅ No immediate action required - model operating normally")
        
        return recommendations
    
    def save_report(self, report: dict, output_path: str = "reports/monitoring"):
        """Save monitoring report to file."""
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        report_file = output_dir / f"monitoring_report_{timestamp}.json"
        
        with open(report_file, "w") as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"✅ Report saved to {report_file}")
        return report_file


if __name__ == "__main__":
    # Example usage
    print("🔍 Drift Detector Module")
    print("=" * 50)
    print("Usage:")
    print("  from monitoring.drift_detector import DriftDetector")
    print("  detector = DriftDetector('data/processed/train.csv')")
    print("  report = detector.generate_report(current_data)")
