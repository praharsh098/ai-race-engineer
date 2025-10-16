"""
FastF1 Data Collector

This module handles data collection from the FastF1 library,
including telemetry, lap times, pit stops, and weather data.
"""

import fastf1
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import os
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FastF1Collector:
    """Collects F1 data using the FastF1 library."""
    
    def __init__(self, cache_dir: str = "data/raw/fastf1_cache"):
        """
        Initialize the FastF1 collector.
        
        Args:
            cache_dir: Directory to store cached data
        """
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        fastf1.Cache.enable_cache(cache_dir)
        
    def get_available_seasons(self) -> List[int]:
        """Get list of available seasons."""
        return fastf1.get_seasons()
    
    def get_available_events(self, year: int) -> List[str]:
        """Get list of available events for a given year."""
        try:
            schedule = fastf1.get_event_schedule(year)
            return schedule['LocationName'].tolist()
        except Exception as e:
            logger.error(f"Error getting events for {year}: {e}")
            return []
    
    def get_race_data(self, year: int, event: str, session: str = 'R') -> Dict:
        """
        Collect comprehensive race data for a specific event.
        
        Args:
            year: Race year
            event: Event name (e.g., 'Monaco', 'Silverstone')
            session: Session type ('R' for race, 'Q' for qualifying)
            
        Returns:
            Dictionary containing all collected data
        """
        try:
            logger.info(f"Collecting data for {year} {event} {session}")
            
            # Load session
            session_obj = fastf1.get_session(year, event, session)
            session_obj.load()
            
            data = {
                'session_info': {
                    'year': year,
                    'event': event,
                    'session': session,
                    'date': session_obj.date,
                    'track_length': session_obj.track_status['TrackLength'].iloc[0] if not session_obj.track_status.empty else None
                },
                'laps': self._process_laps(session_obj),
                'telemetry': self._process_telemetry(session_obj),
                'pit_stops': self._process_pit_stops(session_obj),
                'weather': self._process_weather(session_obj),
                'track_status': self._process_track_status(session_obj)
            }
            
            return data
            
        except Exception as e:
            logger.error(f"Error collecting data for {year} {event}: {e}")
            return {}
    
    def _process_laps(self, session) -> pd.DataFrame:
        """Process lap data."""
        if session.laps.empty:
            return pd.DataFrame()
            
        laps = session.laps.copy()
        
        # Add derived features
        laps['tire_age'] = laps.groupby(['DriverNumber', 'Stint'])['LapNumber'].transform(lambda x: x - x.min() + 1)
        laps['fuel_effect'] = laps['FuelInTank'] / laps['FuelInTank'].max() if 'FuelInTank' in laps.columns else 1.0
        
        # Clean lap times
        laps = laps[laps['LapTime'].notna()]
        laps = laps[laps['LapTime'] < pd.Timedelta('2:00.000')]  # Remove unrealistic lap times
        
        return laps
    
    def _process_telemetry(self, session) -> Dict[str, pd.DataFrame]:
        """Process telemetry data for each driver."""
        telemetry_data = {}
        
        for driver in session.drivers:
            try:
                driver_laps = session.laps[session.laps['DriverNumber'] == driver]
                if driver_laps.empty:
                    continue
                    
                # Get telemetry for first lap as example
                first_lap = driver_laps.iloc[0]
                tel = session.get_driver(driver).get_car_data().add_distance()
                
                if not tel.empty:
                    telemetry_data[driver] = tel
                    
            except Exception as e:
                logger.warning(f"Could not get telemetry for driver {driver}: {e}")
                continue
                
        return telemetry_data
    
    def _process_pit_stops(self, session) -> pd.DataFrame:
        """Process pit stop data."""
        if session.pit_stops.empty:
            return pd.DataFrame()
            
        pit_stops = session.pit_stops.copy()
        
        # Add derived features
        pit_stops['pit_duration'] = (pit_stops['Time'] - pit_stops['Time']).dt.total_seconds()
        
        return pit_stops
    
    def _process_weather(self, session) -> pd.DataFrame:
        """Process weather data."""
        if session.weather_data.empty:
            return pd.DataFrame()
            
        weather = session.weather_data.copy()
        
        # Add derived features
        weather['rain_intensity'] = weather['Rainfall'].fillna(0)
        weather['track_temp'] = weather['TrackTemp'].fillna(weather['AirTemp'])
        
        return weather
    
    def _process_track_status(self, session) -> pd.DataFrame:
        """Process track status data."""
        if session.track_status.empty:
            return pd.DataFrame()
            
        return session.track_status.copy()
    
    def collect_season_data(self, year: int, sessions: List[str] = ['R']) -> Dict:
        """
        Collect data for all events in a season.
        
        Args:
            year: Season year
            sessions: List of session types to collect
            
        Returns:
            Dictionary containing data for all events
        """
        season_data = {}
        events = self.get_available_events(year)
        
        for event in events:
            logger.info(f"Collecting data for {year} {event}")
            event_data = {}
            
            for session in sessions:
                try:
                    event_data[session] = self.get_race_data(year, event, session)
                except Exception as e:
                    logger.error(f"Error collecting {session} data for {year} {event}: {e}")
                    event_data[session] = {}
            
            season_data[event] = event_data
            
        return season_data
    
    def save_data(self, data: Dict, filename: str) -> None:
        """Save collected data to file."""
        filepath = os.path.join(self.cache_dir, filename)
        
        if filename.endswith('.csv'):
            # Save main dataframes as CSV
            for key, value in data.items():
                if isinstance(value, pd.DataFrame) and not value.empty:
                    value.to_csv(f"{filepath}_{key}.csv", index=False)
        else:
            # Save as pickle for complex data structures
            import pickle
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
        
        logger.info(f"Data saved to {filepath}")
    
    def load_data(self, filename: str) -> Dict:
        """Load previously saved data."""
        filepath = os.path.join(self.cache_dir, filename)
        
        if filename.endswith('.pkl'):
            import pickle
            with open(filepath, 'rb') as f:
                return pickle.load(f)
        else:
            logger.warning("CSV loading not implemented for complex data structures")
            return {}
