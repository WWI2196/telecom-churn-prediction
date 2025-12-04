"""
Model Performance Tracking for Churn Prediction

This module tracks and monitors model performance metrics over time,
enabling early detection of model degradation.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class PerformanceTracker:
    """
    Tracks model performance metrics over time.
    
    Stores predictions, actual outcomes, and computed metrics
    for monitoring and alerting purposes.
    """
    
    def __init__(
        self,
        db_path: str = "data/monitoring/performance.db",
        alert_thresholds: dict = None
    ):
        """
        Initialize the performance tracker.
        
        Args:
            db_path: Path to SQLite database for storing metrics
            alert_thresholds: Dictionary of metric thresholds for alerts
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.alert_thresholds = alert_thresholds or {
            "accuracy": 0.75,
            "roc_auc": 0.70,
            "precision": 0.65,
            "recall": 0.60,
            "f1": 0.65
        }
        
        self._init_database()
    
    def _init_database(self):
        """Initialize the SQLite database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Predictions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                customer_id TEXT,
                prediction REAL,
                probability REAL,
                actual INTEGER,
                model_version TEXT
            )
        """)
        
        # Metrics table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                period_start DATETIME,
                period_end DATETIME,
                accuracy REAL,
                precision_score REAL,
                recall REAL,
                f1 REAL,
                roc_auc REAL,
                sample_size INTEGER,
                model_version TEXT
            )
        """)
        
        # Alerts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                alert_type TEXT,
                metric_name TEXT,
                current_value REAL,
                threshold REAL,
                severity TEXT,
                resolved BOOLEAN DEFAULT FALSE
            )
        """)
        
        conn.commit()
        conn.close()
    
    def log_prediction(
        self,
        customer_id: str,
        prediction: int,
        probability: float,
        actual: int = None,
        model_version: str = "latest"
    ):
        """
        Log a single prediction.
        
        Args:
            customer_id: Customer identifier
            prediction: Binary prediction (0 or 1)
            probability: Prediction probability
            actual: Actual outcome (if known)
            model_version: Model version identifier
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO predictions (customer_id, prediction, probability, actual, model_version)
            VALUES (?, ?, ?, ?, ?)
        """, (customer_id, prediction, probability, actual, model_version))
        
        conn.commit()
        conn.close()
    
    def log_batch_predictions(
        self,
        predictions_df: pd.DataFrame,
        model_version: str = "latest"
    ):
        """
        Log multiple predictions at once.
        
        Args:
            predictions_df: DataFrame with columns [customer_id, prediction, probability, actual]
            model_version: Model version identifier
        """
        conn = sqlite3.connect(self.db_path)
        
        for _, row in predictions_df.iterrows():
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO predictions (customer_id, prediction, probability, actual, model_version)
                VALUES (?, ?, ?, ?, ?)
            """, (
                str(row.get("customer_id", "")),
                int(row["prediction"]),
                float(row.get("probability", 0)),
                int(row["actual"]) if pd.notna(row.get("actual")) else None,
                model_version
            ))
        
        conn.commit()
        conn.close()
    
    def update_actuals(self, customer_id: str, actual: int):
        """
        Update the actual outcome for a prediction.
        
        Args:
            customer_id: Customer identifier
            actual: Actual outcome (0 or 1)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE predictions
            SET actual = ?
            WHERE customer_id = ? AND actual IS NULL
        """, (actual, customer_id))
        
        conn.commit()
        conn.close()
    
    def calculate_metrics(
        self,
        period_days: int = 7,
        model_version: str = None
    ) -> dict[str, Any]:
        """
        Calculate performance metrics for a time period.
        
        Args:
            period_days: Number of days to include
            model_version: Optional model version filter
            
        Returns:
            Dictionary of computed metrics
        """
        conn = sqlite3.connect(self.db_path)
        
        query = """
            SELECT prediction, probability, actual
            FROM predictions
            WHERE actual IS NOT NULL
            AND timestamp >= datetime('now', ?)
        """
        params = [f'-{period_days} days']
        
        if model_version:
            query += " AND model_version = ?"
            params.append(model_version)
        
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        
        if len(df) < 10:
            return {"error": "Insufficient data for metrics calculation", "sample_size": len(df)}
        
        metrics = {
            "period_days": period_days,
            "sample_size": len(df),
            "accuracy": accuracy_score(df["actual"], df["prediction"]),
            "precision": precision_score(df["actual"], df["prediction"], zero_division=0),
            "recall": recall_score(df["actual"], df["prediction"], zero_division=0),
            "f1": f1_score(df["actual"], df["prediction"], zero_division=0),
        }
        
        # ROC-AUC requires probability scores
        if "probability" in df.columns and df["probability"].notna().any():
            try:
                metrics["roc_auc"] = roc_auc_score(df["actual"], df["probability"])
            except:
                metrics["roc_auc"] = None
        
        # Store metrics
        self._store_metrics(metrics, model_version or "latest")
        
        # Check for alerts
        alerts = self._check_thresholds(metrics)
        if alerts:
            metrics["alerts"] = alerts
        
        return metrics
    
    def _store_metrics(self, metrics: dict, model_version: str):
        """Store calculated metrics in database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO metrics (
                period_start, period_end, accuracy, precision_score,
                recall, f1, roc_auc, sample_size, model_version
            )
            VALUES (
                datetime('now', ?), datetime('now'), ?, ?, ?, ?, ?, ?, ?
            )
        """, (
            f'-{metrics["period_days"]} days',
            metrics.get("accuracy"),
            metrics.get("precision"),
            metrics.get("recall"),
            metrics.get("f1"),
            metrics.get("roc_auc"),
            metrics.get("sample_size"),
            model_version
        ))
        
        conn.commit()
        conn.close()
    
    def _check_thresholds(self, metrics: dict) -> list[dict]:
        """Check metrics against alert thresholds."""
        alerts = []
        
        for metric_name, threshold in self.alert_thresholds.items():
            current_value = metrics.get(metric_name)
            
            if current_value is not None and current_value < threshold:
                severity = "critical" if current_value < threshold * 0.8 else "warning"
                
                alert = {
                    "metric": metric_name,
                    "current_value": current_value,
                    "threshold": threshold,
                    "severity": severity,
                    "message": f"{metric_name} ({current_value:.3f}) below threshold ({threshold})"
                }
                alerts.append(alert)
                
                # Store alert
                self._store_alert(metric_name, current_value, threshold, severity)
        
        return alerts
    
    def _store_alert(
        self,
        metric_name: str,
        current_value: float,
        threshold: float,
        severity: str
    ):
        """Store an alert in the database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO alerts (alert_type, metric_name, current_value, threshold, severity)
            VALUES (?, ?, ?, ?, ?)
        """, ("threshold_breach", metric_name, current_value, threshold, severity))
        
        conn.commit()
        conn.close()
    
    def get_metrics_history(
        self,
        days: int = 30,
        model_version: str = None
    ) -> pd.DataFrame:
        """
        Retrieve historical metrics.
        
        Args:
            days: Number of days of history
            model_version: Optional model version filter
            
        Returns:
            DataFrame with historical metrics
        """
        conn = sqlite3.connect(self.db_path)
        
        query = """
            SELECT *
            FROM metrics
            WHERE timestamp >= datetime('now', ?)
        """
        params = [f'-{days} days']
        
        if model_version:
            query += " AND model_version = ?"
            params.append(model_version)
        
        query += " ORDER BY timestamp DESC"
        
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        
        return df
    
    def get_active_alerts(self) -> list[dict]:
        """Retrieve active (unresolved) alerts."""
        conn = sqlite3.connect(self.db_path)
        
        df = pd.read_sql_query("""
            SELECT *
            FROM alerts
            WHERE resolved = FALSE
            ORDER BY timestamp DESC
        """, conn)
        
        conn.close()
        
        return df.to_dict("records")
    
    def resolve_alert(self, alert_id: int):
        """Mark an alert as resolved."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE alerts
            SET resolved = TRUE
            WHERE id = ?
        """, (alert_id,))
        
        conn.commit()
        conn.close()
    
    def generate_report(self, days: int = 7) -> dict[str, Any]:
        """
        Generate a comprehensive performance report.
        
        Args:
            days: Number of days to include
            
        Returns:
            Performance report dictionary
        """
        metrics = self.calculate_metrics(period_days=days)
        history = self.get_metrics_history(days=days)
        alerts = self.get_active_alerts()
        
        report = {
            "generated_at": datetime.now().isoformat(),
            "period_days": days,
            "current_metrics": metrics,
            "trend_analysis": self._analyze_trends(history),
            "active_alerts": alerts,
            "summary": self._generate_summary(metrics, alerts)
        }
        
        return report
    
    def _analyze_trends(self, history: pd.DataFrame) -> dict[str, Any]:
        """Analyze metric trends from historical data."""
        if len(history) < 2:
            return {"status": "insufficient_data"}
        
        trends = {}
        
        for metric in ["accuracy", "precision_score", "recall", "f1", "roc_auc"]:
            if metric in history.columns:
                values = history[metric].dropna()
                if len(values) >= 2:
                    # Simple trend: compare first half to second half
                    midpoint = len(values) // 2
                    early_mean = values.iloc[midpoint:].mean()  # older data
                    recent_mean = values.iloc[:midpoint].mean()  # newer data
                    
                    change = recent_mean - early_mean
                    trends[metric] = {
                        "direction": "improving" if change > 0.01 else "declining" if change < -0.01 else "stable",
                        "change": float(change),
                        "recent_mean": float(recent_mean)
                    }
        
        return trends
    
    def _generate_summary(self, metrics: dict, alerts: list) -> dict:
        """Generate executive summary."""
        status = "healthy"
        
        if alerts:
            critical = sum(1 for a in alerts if a.get("severity") == "critical")
            if critical > 0:
                status = "critical"
            else:
                status = "warning"
        
        return {
            "overall_status": status,
            "model_health": "good" if status == "healthy" else "needs_attention",
            "active_alert_count": len(alerts),
            "recommendations": self._get_recommendations(metrics, alerts)
        }
    
    def _get_recommendations(self, metrics: dict, alerts: list) -> list[str]:
        """Generate actionable recommendations."""
        recommendations = []
        
        if not alerts:
            recommendations.append("✅ Model performing within expected parameters")
        else:
            for alert in alerts:
                if alert.get("metric") == "accuracy":
                    recommendations.append("📊 Review recent predictions for quality issues")
                elif alert.get("metric") == "recall":
                    recommendations.append("⚠️ Model may be missing churn cases - investigate")
                elif alert.get("metric") == "precision":
                    recommendations.append("🎯 High false positive rate - review feature importance")
        
        if metrics.get("sample_size", 0) < 100:
            recommendations.append("📈 Increase monitoring data for more reliable metrics")
        
        return recommendations


if __name__ == "__main__":
    # Example usage
    print("📊 Performance Tracker Module")
    print("=" * 50)
    print("Usage:")
    print("  from monitoring.performance_tracker import PerformanceTracker")
    print("  tracker = PerformanceTracker()")
    print("  tracker.log_prediction('CUST001', 1, 0.85, actual=1)")
    print("  report = tracker.generate_report(days=7)")
