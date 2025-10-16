"""
Lap Time Predictor

This module implements machine learning models for predicting lap times
based on various factors like tire condition, weather, and track variables.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import joblib
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LapTimePredictor:
    """Predicts lap times using various ML models."""
    
    def __init__(self, model_type: str = 'xgboost'):
        """
        Initialize the lap time predictor.
        
        Args:
            model_type: Type of model to use ('random_forest', 'xgboost', 'lightgbm')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.is_trained = False
        
        # Model parameters
        self.model_params = {
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': 42
            },
            'xgboost': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            },
            'lightgbm': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            }
        }
    
    def prepare_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare data for training.
        
        Args:
            data: Training data
            
        Returns:
            Features and target variables
        """
        logger.info("Preparing data for training...")
        
        # Define feature columns
        feature_columns = [
            'tire_compound_encoded',
            'tire_age',
            'fuel_effect',
            'track_position',
            'lap_time_delta',
            'tire_degradation',
            'fuel_load_effect',
            'position_effect',
            'drs_effect',
            'total_effect'
        ]
        
        # Filter to available columns
        available_features = [col for col in feature_columns if col in data.columns]
        self.feature_columns = available_features
        
        # Prepare features and target
        X = data[available_features].copy()
        y = data['target_lap_time'].copy()
        
        # Remove rows with missing values
        mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[mask]
        y = y[mask]
        
        logger.info(f"Prepared {len(X)} samples with {len(available_features)} features")
        
        return X, y
    
    def train(self, data: pd.DataFrame, test_size: float = 0.2) -> Dict[str, float]:
        """
        Train the lap time prediction model.
        
        Args:
            data: Training data
            test_size: Fraction of data to use for testing
            
        Returns:
            Dictionary containing training metrics
        """
        logger.info(f"Training {self.model_type} model...")
        
        # Prepare data
        X, y = self.prepare_data(data)
        
        if X.empty:
            logger.error("No valid data for training")
            return {}
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Initialize model
        if self.model_type == 'random_forest':
            self.model = RandomForestRegressor(**self.model_params['random_forest'])
        elif self.model_type == 'xgboost':
            self.model = xgb.XGBRegressor(**self.model_params['xgboost'])
        elif self.model_type == 'lightgbm':
            self.model = lgb.LGBMRegressor(**self.model_params['lightgbm'])
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        metrics = {
            'train_mse': mean_squared_error(y_train, y_pred_train),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'train_r2': r2_score(y_train, y_pred_train),
            'test_mse': mean_squared_error(y_test, y_pred_test),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'test_mae': mean_absolute_error(y_test, y_pred_test),
            'test_r2': r2_score(y_test, y_pred_test)
        }
        
        self.is_trained = True
        
        logger.info(f"Training completed. Test R2: {metrics['test_r2']:.4f}")
        
        return metrics
    
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """
        Predict lap times for given features.
        
        Args:
            features: Feature data for prediction
            
        Returns:
            Predicted lap times
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Ensure features match training features
        if not all(col in features.columns for col in self.feature_columns):
            missing_cols = set(self.feature_columns) - set(features.columns)
            raise ValueError(f"Missing features: {missing_cols}")
        
        # Select and scale features
        X = features[self.feature_columns].copy()
        X_scaled = self.scaler.transform(X)
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        
        return predictions
    
    def predict_single_lap(self, tire_compound: str, tire_age: int, 
                          fuel_effect: float = 1.0, track_position: int = 1,
                          **kwargs) -> float:
        """
        Predict lap time for a single lap with given conditions.
        
        Args:
            tire_compound: Tire compound ('SOFT', 'MEDIUM', 'HARD')
            tire_age: Age of tires in laps
            fuel_effect: Fuel load effect (0-1)
            track_position: Position on track
            **kwargs: Additional features
            
        Returns:
            Predicted lap time in seconds
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Create feature vector
        features = pd.DataFrame({
            'tire_compound_encoded': [self._encode_tire_compound(tire_compound)],
            'tire_age': [tire_age],
            'fuel_effect': [fuel_effect],
            'track_position': [track_position],
            'lap_time_delta': [0.0],  # Default value
            'tire_degradation': [0.0],  # Default value
            'fuel_load_effect': [fuel_effect * 0.1],
            'position_effect': [self._calculate_position_effect(track_position)],
            'drs_effect': [self._calculate_drs_effect(track_position)],
            'total_effect': [0.0]  # Will be calculated
        })
        
        # Add any additional features
        for key, value in kwargs.items():
            if key in self.feature_columns:
                features[key] = [value]
        
        # Calculate total effect
        features['total_effect'] = (
            features['fuel_load_effect'] + 
            features['position_effect'] + 
            features['drs_effect']
        )
        
        # Make prediction
        prediction = self.predict(features)[0]
        
        return prediction
    
    def _encode_tire_compound(self, compound: str) -> int:
        """Encode tire compound to numeric value."""
        compound_map = {
            'SOFT': 1,
            'MEDIUM': 2,
            'HARD': 3,
            'INTERMEDIATE': 4,
            'WET': 5
        }
        return compound_map.get(compound.upper(), 0)
    
    def _calculate_position_effect(self, position: int) -> float:
        """Calculate position effect on lap time."""
        if position <= 3:
            return -0.1
        elif position <= 10:
            return 0.0
        else:
            return 0.05
    
    def _calculate_drs_effect(self, position: int) -> float:
        """Calculate DRS effect on lap time."""
        if position > 1:
            return -0.2
        return 0.0
    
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
        
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance
    
    def optimize_hyperparameters(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Optimize hyperparameters using grid search.
        
        Args:
            data: Training data
            
        Returns:
            Best parameters found
        """
        logger.info("Optimizing hyperparameters...")
        
        X, y = self.prepare_data(data)
        
        if X.empty:
            logger.error("No valid data for hyperparameter optimization")
            return {}
        
        # Define parameter grids
        param_grids = {
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15],
                'min_samples_split': [2, 5, 10]
            },
            'xgboost': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.05, 0.1, 0.2]
            },
            'lightgbm': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.05, 0.1, 0.2]
            }
        }
        
        if self.model_type not in param_grids:
            logger.warning(f"No parameter grid defined for {self.model_type}")
            return {}
        
        # Initialize model
        if self.model_type == 'random_forest':
            model = RandomForestRegressor(random_state=42)
        elif self.model_type == 'xgboost':
            model = xgb.XGBRegressor(random_state=42)
        elif self.model_type == 'lightgbm':
            model = lgb.LGBMRegressor(random_state=42)
        
        # Perform grid search
        grid_search = GridSearchCV(
            model, param_grids[self.model_type], 
            cv=5, scoring='neg_mean_squared_error', n_jobs=-1
        )
        
        grid_search.fit(X, y)
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best score: {grid_search.best_score_}")
        
        return grid_search.best_params_
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model to file."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'model_type': self.model_type,
            'model_params': self.model_params[self.model_type]
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load a trained model from file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.model_type = model_data['model_type']
        self.is_trained = True
        
        logger.info(f"Model loaded from {filepath}")
    
    def cross_validate(self, data: pd.DataFrame, cv_folds: int = 5) -> Dict[str, float]:
        """
        Perform cross-validation on the model.
        
        Args:
            data: Training data
            cv_folds: Number of cross-validation folds
            
        Returns:
            Cross-validation metrics
        """
        logger.info(f"Performing {cv_folds}-fold cross-validation...")
        
        X, y = self.prepare_data(data)
        
        if X.empty:
            logger.error("No valid data for cross-validation")
            return {}
        
        # Initialize model
        if self.model_type == 'random_forest':
            model = RandomForestRegressor(**self.model_params['random_forest'])
        elif self.model_type == 'xgboost':
            model = xgb.XGBRegressor(**self.model_params['xgboost'])
        elif self.model_type == 'lightgbm':
            model = lgb.LGBMRegressor(**self.model_params['lightgbm'])
        
        # Perform cross-validation
        cv_scores = cross_val_score(model, X, y, cv=cv_folds, scoring='neg_mean_squared_error')
        
        metrics = {
            'cv_mean_rmse': np.sqrt(-cv_scores.mean()),
            'cv_std_rmse': np.sqrt(cv_scores.std()),
            'cv_scores': cv_scores.tolist()
        }
        
        logger.info(f"Cross-validation RMSE: {metrics['cv_mean_rmse']:.4f} ± {metrics['cv_std_rmse']:.4f}")
        
        return metrics
