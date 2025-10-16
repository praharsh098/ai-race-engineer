"""
Data Preprocessor

This module handles cleaning, merging, and feature engineering
for F1 data from multiple sources.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Preprocesses and engineers features from F1 data."""
    
    def __init__(self):
        """Initialize the data preprocessor."""
        self.tire_compounds = {
            'SOFT': 1,
            'MEDIUM': 2,
            'HARD': 3,
            'INTERMEDIATE': 4,
            'WET': 5
        }
        
        self.weather_conditions = {
            'DRY': 0,
            'CLOUDY': 1,
            'RAIN': 2,
            'HEAVY_RAIN': 3
        }
    
    def clean_lap_data(self, laps_df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess lap data.
        
        Args:
            laps_df: Raw lap data from FastF1
            
        Returns:
            Cleaned lap data
        """
        if laps_df.empty:
            return pd.DataFrame()
        
        logger.info("Cleaning lap data...")
        
        # Create a copy to avoid modifying original
        laps = laps_df.copy()
        
        # Remove invalid lap times
        laps = laps[laps['LapTime'].notna()]
        laps = laps[laps['LapTime'] < pd.Timedelta('2:00.000')]  # Remove unrealistic lap times
        laps = laps[laps['LapTime'] > pd.Timedelta('0:45.000')]  # Remove too fast lap times
        
        # Convert lap time to seconds
        laps['lap_time_seconds'] = laps['LapTime'].dt.total_seconds()
        
        # Clean tire compound data
        if 'Compound' in laps.columns:
            laps['tire_compound'] = laps['Compound'].str.upper()
            laps['tire_compound_encoded'] = laps['tire_compound'].map(self.tire_compounds).fillna(0)
        
        # Clean tire age
        if 'tire_age' not in laps.columns:
            laps['tire_age'] = laps.groupby(['DriverNumber', 'Stint'])['LapNumber'].transform(lambda x: x - x.min() + 1)
        
        # Clean stint data
        if 'Stint' not in laps.columns:
            laps['Stint'] = 1
        
        # Add fuel effect (approximate)
        if 'FuelInTank' in laps.columns:
            laps['fuel_effect'] = laps['FuelInTank'] / laps['FuelInTank'].max()
        else:
            # Approximate fuel effect based on lap number
            laps['fuel_effect'] = 1 - (laps['LapNumber'] / laps['LapNumber'].max()) * 0.1
        
        # Add track position
        if 'Position' in laps.columns:
            laps['track_position'] = laps['Position']
        
        # Add sector times if available
        if all(col in laps.columns for col in ['Sector1Time', 'Sector2Time', 'Sector3Time']):
            laps['sector1_seconds'] = laps['Sector1Time'].dt.total_seconds()
            laps['sector2_seconds'] = laps['Sector2Time'].dt.total_seconds()
            laps['sector3_seconds'] = laps['Sector3Time'].dt.total_seconds()
        
        # Add lap time delta (difference from previous lap)
        laps['lap_time_delta'] = laps.groupby('DriverNumber')['lap_time_seconds'].diff()
        
        # Add rolling averages
        laps['lap_time_rolling_avg'] = (
            laps.groupby('DriverNumber')['lap_time_seconds']
            .rolling(window=5, min_periods=1)
            .mean()
            .reset_index(0, drop=True)
        )
        
        return laps
    
    def clean_weather_data(self, weather_df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess weather data.
        
        Args:
            weather_df: Raw weather data from FastF1
            
        Returns:
            Cleaned weather data
        """
        if weather_df.empty:
            return pd.DataFrame()
        
        logger.info("Cleaning weather data...")
        
        weather = weather_df.copy()
        
        # Fill missing values
        weather['AirTemp'] = weather['AirTemp'].fillna(method='ffill').fillna(method='bfill')
        weather['TrackTemp'] = weather['TrackTemp'].fillna(weather['AirTemp'])
        weather['Humidity'] = weather['Humidity'].fillna(50)  # Default humidity
        weather['Pressure'] = weather['Pressure'].fillna(1013)  # Default pressure
        weather['WindSpeed'] = weather['WindSpeed'].fillna(0)
        weather['WindDirection'] = weather['WindDirection'].fillna(0)
        weather['Rainfall'] = weather['Rainfall'].fillna(0)
        
        # Add derived weather features
        weather['temp_difference'] = weather['TrackTemp'] - weather['AirTemp']
        weather['rain_intensity'] = weather['Rainfall'].apply(self._categorize_rain)
        weather['weather_condition'] = weather.apply(self._determine_weather_condition, axis=1)
        
        return weather
    
    def _categorize_rain(self, rainfall: float) -> int:
        """Categorize rainfall intensity."""
        if rainfall == 0:
            return 0  # No rain
        elif rainfall < 1:
            return 1  # Light rain
        elif rainfall < 3:
            return 2  # Moderate rain
        else:
            return 3  # Heavy rain
    
    def _determine_weather_condition(self, row: pd.Series) -> int:
        """Determine overall weather condition."""
        if row['Rainfall'] > 0:
            return self.weather_conditions['RAIN']
        elif row['temp_difference'] > 10:
            return self.weather_conditions['DRY']
        else:
            return self.weather_conditions['CLOUDY']
    
    def clean_pit_stop_data(self, pit_stops_df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess pit stop data.
        
        Args:
            pit_stops_df: Raw pit stop data
            
        Returns:
            Cleaned pit stop data
        """
        if pit_stops_df.empty:
            return pd.DataFrame()
        
        logger.info("Cleaning pit stop data...")
        
        pit_stops = pit_stops_df.copy()
        
        # Convert time to seconds
        if 'Time' in pit_stops.columns:
            pit_stops['pit_time_seconds'] = pd.to_timedelta(pit_stops['Time']).dt.total_seconds()
        
        # Convert duration to seconds
        if 'Duration' in pit_stops.columns:
            pit_stops['pit_duration_seconds'] = pd.to_timedelta(pit_stops['Duration']).dt.total_seconds()
        
        # Add pit stop number in race
        pit_stops['pit_stop_number'] = pit_stops.groupby('DriverNumber').cumcount() + 1
        
        # Add time since last pit stop
        pit_stops['time_since_last_pit'] = pit_stops.groupby('DriverNumber')['pit_time_seconds'].diff()
        
        return pit_stops
    
    def engineer_features(self, laps_df: pd.DataFrame, weather_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Engineer additional features for lap data.
        
        Args:
            laps_df: Cleaned lap data
            weather_df: Weather data (optional)
            
        Returns:
            Lap data with engineered features
        """
        if laps_df.empty:
            return pd.DataFrame()
        
        logger.info("Engineering features...")
        
        laps = laps_df.copy()
        
        # Tire degradation features
        laps['tire_degradation'] = laps.groupby(['DriverNumber', 'Stint'])['lap_time_seconds'].diff()
        laps['tire_degradation_rolling'] = laps.groupby(['DriverNumber', 'Stint'])['tire_degradation'].rolling(window=3, min_periods=1).mean().reset_index(0, drop=True)
        
        # Fuel load effect (approximate)
        laps['fuel_load_effect'] = laps['fuel_effect'] * 0.1  # 0.1 seconds per lap per 10% fuel
        
        # Track position effect
        if 'track_position' in laps.columns:
            laps['position_effect'] = laps['track_position'].apply(self._calculate_position_effect)
        
        # Weather effects (if weather data available)
        if weather_df is not None and not weather_df.empty:
            laps = self._add_weather_effects(laps, weather_df)
        
        # Safety car effects (simplified)
        laps['safety_car_effect'] = 0  # Placeholder for safety car detection
        
        # DRS effect (simplified)
        laps['drs_effect'] = laps.apply(self._calculate_drs_effect, axis=1)
        
        # Combined effects
        laps['total_effect'] = laps['fuel_load_effect'] + laps['position_effect'] + laps['safety_car_effect'] + laps['drs_effect']
        
        return laps
    
    def _calculate_position_effect(self, position: int) -> float:
        """Calculate position effect on lap time."""
        if position <= 3:
            return -0.1  # Slight advantage for top positions
        elif position <= 10:
            return 0.0  # No effect for top 10
        else:
            return 0.05  # Slight disadvantage for lower positions
    
    def _calculate_drs_effect(self, row: pd.Series) -> float:
        """Calculate DRS effect on lap time."""
        if 'track_position' in row and row['track_position'] > 1:
            return -0.2  # DRS advantage
        return 0.0
    
    def _add_weather_effects(self, laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
        """Add weather effects to lap data."""
        # This is a simplified implementation
        # In practice, you'd need to match weather data to specific laps
        
        laps['weather_effect'] = 0.0  # Placeholder
        
        return laps
    
    def merge_datasets(self, fastf1_data: Dict, ergast_data: Dict) -> pd.DataFrame:
        """
        Merge data from FastF1 and Ergast sources.
        
        Args:
            fastf1_data: Data from FastF1 collector
            ergast_data: Data from Ergast collector
            
        Returns:
            Merged dataset
        """
        logger.info("Merging datasets...")
        
        # Start with FastF1 lap data
        if 'laps' in fastf1_data and not fastf1_data['laps'].empty:
            merged_data = fastf1_data['laps'].copy()
        else:
            logger.warning("No FastF1 lap data available")
            return pd.DataFrame()
        
        # Add weather data if available
        if 'weather' in fastf1_data and not fastf1_data['weather'].empty:
            # This would require more sophisticated matching
            pass
        
        # Add pit stop data if available
        if 'pit_stops' in fastf1_data and not fastf1_data['pit_stops'].empty:
            # This would require more sophisticated matching
            pass
        
        return merged_data
    
    def create_training_dataset(self, merged_data: pd.DataFrame) -> pd.DataFrame:
        """
        Create final training dataset with all features.
        
        Args:
            merged_data: Merged dataset from multiple sources
            
        Returns:
            Training dataset ready for ML models
        """
        if merged_data.empty:
            return pd.DataFrame()
        
        logger.info("Creating training dataset...")
        
        # Select relevant features for training
        feature_columns = [
            'lap_time_seconds',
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
        available_columns = [col for col in feature_columns if col in merged_data.columns]
        
        if not available_columns:
            logger.warning("No relevant features found")
            return pd.DataFrame()
        
        training_data = merged_data[available_columns].copy()
        
        # Remove rows with missing values
        training_data = training_data.dropna()
        
        # Add target variable (next lap time prediction)
        training_data['target_lap_time'] = training_data['lap_time_seconds'].shift(-1)
        
        # Remove last row (no target)
        training_data = training_data[:-1]
        
        logger.info(f"Created training dataset with {len(training_data)} samples and {len(available_columns)} features")
        
        return training_data
    
    def save_processed_data(self, data: pd.DataFrame, filename: str) -> None:
        """Save processed data to file."""
        filepath = os.path.join("data/processed", filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        data.to_csv(filepath, index=False)
        logger.info(f"Saved processed data to {filepath}")
    
    def load_processed_data(self, filename: str) -> pd.DataFrame:
        """Load processed data from file."""
        filepath = os.path.join("data/processed", filename)
        
        if os.path.exists(filepath):
            return pd.read_csv(filepath)
        else:
            logger.warning(f"File {filepath} not found")
            return pd.DataFrame()
