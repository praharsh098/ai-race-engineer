"""
Tire Degradation Model

This module implements models for predicting tire degradation
and its effect on lap times over time.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TireDegradationModel:
    """Models tire degradation and its effect on lap times."""
    
    def __init__(self, model_type: str = 'polynomial'):
        """
        Initialize the tire degradation model.
        
        Args:
            model_type: Type of model to use ('linear', 'polynomial', 'random_forest')
        """
        self.model_type = model_type
        self.model = None
        self.poly_features = None
        self.is_trained = False
        self.degradation_curves = {}
        
        # Model parameters
        self.model_params = {
            'linear': {},
            'polynomial': {'degree': 3},
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 10,
                'random_state': 42
            }
        }
    
    def prepare_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare data for tire degradation modeling.
        
        Args:
            data: Training data with lap information
            
        Returns:
            Features and target variables
        """
        logger.info("Preparing data for tire degradation modeling...")
        
        # Filter data for tire degradation analysis
        tire_data = data[
            (data['tire_age'].notna()) & 
            (data['lap_time_seconds'].notna()) &
            (data['tire_compound_encoded'].notna())
        ].copy()
        
        if tire_data.empty:
            logger.error("No valid tire data found")
            return pd.DataFrame(), pd.Series()
        
        # Create features for tire degradation
        features = pd.DataFrame({
            'tire_age': tire_data['tire_age'],
            'tire_compound_encoded': tire_data['tire_compound_encoded'],
            'tire_age_squared': tire_data['tire_age'] ** 2,
            'tire_age_cubed': tire_data['tire_age'] ** 3,
            'compound_age_interaction': tire_data['tire_compound_encoded'] * tire_data['tire_age']
        })
        
        # Add weather effects if available
        if 'weather_effect' in tire_data.columns:
            features['weather_effect'] = tire_data['weather_effect']
        
        # Add track temperature effect if available
        if 'track_temp' in tire_data.columns:
            features['track_temp'] = tire_data['track_temp']
        
        target = tire_data['lap_time_seconds']
        
        logger.info(f"Prepared {len(features)} samples for tire degradation modeling")
        
        return features, target
    
    def train(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Train the tire degradation model.
        
        Args:
            data: Training data
            
        Returns:
            Dictionary containing training metrics
        """
        logger.info(f"Training {self.model_type} tire degradation model...")
        
        # Prepare data
        X, y = self.prepare_data(data)
        
        if X.empty:
            logger.error("No valid data for training")
            return {}
        
        # Initialize model
        if self.model_type == 'linear':
            self.model = LinearRegression()
        elif self.model_type == 'polynomial':
            self.poly_features = PolynomialFeatures(degree=self.model_params['polynomial']['degree'])
            X_poly = self.poly_features.fit_transform(X)
            self.model = LinearRegression()
            self.model.fit(X_poly, y)
        elif self.model_type == 'random_forest':
            self.model = RandomForestRegressor(**self.model_params['random_forest'])
            self.model.fit(X, y)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Train model
        if self.model_type == 'polynomial':
            # Already fitted above
            pass
        else:
            self.model.fit(X, y)
        
        # Make predictions
        if self.model_type == 'polynomial':
            X_poly = self.poly_features.transform(X)
            y_pred = self.model.predict(X_poly)
        else:
            y_pred = self.model.predict(X)
        
        # Calculate metrics
        metrics = {
            'mse': mean_squared_error(y, y_pred),
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'r2': r2_score(y, y_pred)
        }
        
        self.is_trained = True
        
        logger.info(f"Training completed. R²: {metrics['r2']:.4f}")
        
        return metrics
    
    def predict_degradation(self, tire_age: int, tire_compound: str, 
                           weather_effect: float = 0.0, track_temp: float = 25.0) -> float:
        """
        Predict lap time degradation for given tire conditions.
        
        Args:
            tire_age: Age of tires in laps
            tire_compound: Tire compound ('SOFT', 'MEDIUM', 'HARD')
            weather_effect: Weather effect on degradation
            track_temp: Track temperature in Celsius
            
        Returns:
            Predicted lap time degradation in seconds
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Encode tire compound
        compound_map = {'SOFT': 1, 'MEDIUM': 2, 'HARD': 3, 'INTERMEDIATE': 4, 'WET': 5}
        tire_compound_encoded = compound_map.get(tire_compound.upper(), 2)
        
        # Create feature vector
        features = pd.DataFrame({
            'tire_age': [tire_age],
            'tire_compound_encoded': [tire_compound_encoded],
            'tire_age_squared': [tire_age ** 2],
            'tire_age_cubed': [tire_age ** 3],
            'compound_age_interaction': [tire_compound_encoded * tire_age],
            'weather_effect': [weather_effect],
            'track_temp': [track_temp]
        })
        
        # Make prediction
        if self.model_type == 'polynomial':
            features_poly = self.poly_features.transform(features)
            degradation = self.model.predict(features_poly)[0]
        else:
            degradation = self.model.predict(features)[0]
        
        return degradation
    
    def get_degradation_curve(self, tire_compound: str, max_laps: int = 50,
                            weather_effect: float = 0.0, track_temp: float = 25.0) -> pd.DataFrame:
        """
        Get degradation curve for a specific tire compound.
        
        Args:
            tire_compound: Tire compound
            max_laps: Maximum number of laps to simulate
            weather_effect: Weather effect on degradation
            track_temp: Track temperature in Celsius
            
        Returns:
            DataFrame with degradation curve
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before generating degradation curves")
        
        # Generate degradation curve
        laps = range(1, max_laps + 1)
        degradations = []
        
        for lap in laps:
            degradation = self.predict_degradation(
                lap, tire_compound, weather_effect, track_temp
            )
            degradations.append(degradation)
        
        curve_data = pd.DataFrame({
            'lap': laps,
            'tire_age': laps,
            'degradation': degradations,
            'tire_compound': tire_compound
        })
        
        return curve_data
    
    def compare_compounds(self, compounds: List[str], max_laps: int = 50,
                         weather_effect: float = 0.0, track_temp: float = 25.0) -> pd.DataFrame:
        """
        Compare degradation curves for different tire compounds.
        
        Args:
            compounds: List of tire compounds to compare
            max_laps: Maximum number of laps to simulate
            weather_effect: Weather effect on degradation
            track_temp: Track temperature in Celsius
            
        Returns:
            DataFrame with comparison data
        """
        comparison_data = []
        
        for compound in compounds:
            curve = self.get_degradation_curve(compound, max_laps, weather_effect, track_temp)
            comparison_data.append(curve)
        
        return pd.concat(comparison_data, ignore_index=True)
    
    def find_optimal_pit_window(self, tire_compound: str, max_laps: int = 50,
                              degradation_threshold: float = 0.5) -> Dict[str, Any]:
        """
        Find optimal pit window based on tire degradation.
        
        Args:
            tire_compound: Tire compound to analyze
            max_laps: Maximum number of laps to simulate
            degradation_threshold: Degradation threshold for pit stop
            
        Returns:
            Dictionary with optimal pit window information
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before finding optimal pit windows")
        
        # Get degradation curve
        curve = self.get_degradation_curve(tire_compound, max_laps)
        
        # Find laps where degradation exceeds threshold
        critical_laps = curve[curve['degradation'] > degradation_threshold]
        
        if critical_laps.empty:
            optimal_window = {
                'optimal_pit_lap': max_laps,
                'degradation_at_pit': curve['degradation'].iloc[-1],
                'recommendation': 'Tire can last full race distance'
            }
        else:
            optimal_pit_lap = critical_laps['lap'].iloc[0]
            degradation_at_pit = critical_laps['degradation'].iloc[0]
            
            optimal_window = {
                'optimal_pit_lap': optimal_pit_lap,
                'degradation_at_pit': degradation_at_pit,
                'recommendation': f'Pit around lap {optimal_pit_lap}'
            }
        
        return optimal_window
    
    def analyze_tire_performance(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze tire performance across different conditions.
        
        Args:
            data: Race data with tire information
            
        Returns:
            Dictionary with tire performance analysis
        """
        logger.info("Analyzing tire performance...")
        
        # Group by tire compound
        compound_analysis = data.groupby('tire_compound_encoded').agg({
            'lap_time_seconds': ['mean', 'std', 'min', 'max'],
            'tire_age': ['mean', 'max'],
            'tire_degradation': ['mean', 'std']
        }).round(3)
        
        # Calculate degradation rates
        degradation_rates = {}
        for compound in data['tire_compound_encoded'].unique():
            compound_data = data[data['tire_compound_encoded'] == compound]
            if len(compound_data) > 1:
                # Calculate degradation rate (seconds per lap)
                degradation_rate = compound_data['tire_degradation'].mean()
                degradation_rates[compound] = degradation_rate
        
        # Find best performing compound
        best_compound = min(degradation_rates.items(), key=lambda x: x[1])
        
        analysis = {
            'compound_analysis': compound_analysis,
            'degradation_rates': degradation_rates,
            'best_compound': best_compound[0],
            'best_degradation_rate': best_compound[1]
        }
        
        return analysis
    
    def plot_degradation_curves(self, compounds: List[str], max_laps: int = 50,
                               weather_effect: float = 0.0, track_temp: float = 25.0,
                               save_path: Optional[str] = None) -> None:
        """
        Plot degradation curves for different tire compounds.
        
        Args:
            compounds: List of tire compounds to plot
            max_laps: Maximum number of laps to simulate
            weather_effect: Weather effect on degradation
            track_temp: Track temperature in Celsius
            save_path: Path to save the plot
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before plotting degradation curves")
        
        # Get comparison data
        comparison_data = self.compare_compounds(compounds, max_laps, weather_effect, track_temp)
        
        # Create plot
        plt.figure(figsize=(12, 8))
        
        for compound in compounds:
            compound_data = comparison_data[comparison_data['tire_compound'] == compound]
            plt.plot(compound_data['lap'], compound_data['degradation'], 
                    label=f'{compound} Compound', linewidth=2, marker='o', markersize=4)
        
        plt.xlabel('Lap Number')
        plt.ylabel('Lap Time Degradation (seconds)')
        plt.title('Tire Degradation Curves by Compound')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Degradation curves plot saved to {save_path}")
        
        plt.show()
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model to file."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'poly_features': self.poly_features,
            'model_type': self.model_type,
            'model_params': self.model_params[self.model_type]
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Tire degradation model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load a trained model from file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.poly_features = model_data['poly_features']
        self.model_type = model_data['model_type']
        self.is_trained = True
        
        logger.info(f"Tire degradation model loaded from {filepath}")
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the trained model.
        
        Returns:
            DataFrame with feature importance
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importance = np.abs(self.model.coef_)
        else:
            logger.warning("Model does not support feature importance")
            return pd.DataFrame()
        
        # Feature names for tire degradation
        feature_names = [
            'tire_age', 'tire_compound_encoded', 'tire_age_squared', 
            'tire_age_cubed', 'compound_age_interaction', 'weather_effect', 'track_temp'
        ]
        
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance
