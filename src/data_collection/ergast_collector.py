"""
Ergast API Data Collector

This module handles data collection from the Ergast API,
providing historical F1 data from 1950 to present.
"""

import requests
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import time
import logging
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ErgastCollector:
    """Collects historical F1 data using the Ergast API."""
    
    def __init__(self, base_url: str = "http://ergast.com/api/f1"):
        """
        Initialize the Ergast collector.
        
        Args:
            base_url: Base URL for the Ergast API
        """
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'AI-Race-Engineer/1.0'
        })
        
    def _make_request(self, endpoint: str, params: Dict = None) -> Dict:
        """Make a request to the Ergast API with rate limiting."""
        url = f"{self.base_url}/{endpoint}.json"
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            # Rate limiting - Ergast API has a limit of 4 calls per second
            time.sleep(0.25)
            
            return response.json()
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error making request to {url}: {e}")
            return {}
    
    def get_seasons(self) -> pd.DataFrame:
        """Get all available seasons."""
        data = self._make_request("seasons")
        
        if 'MRData' in data and 'SeasonTable' in data['MRData']:
            seasons = data['MRData']['SeasonTable']['Seasons']
            return pd.DataFrame(seasons)
        
        return pd.DataFrame()
    
    def get_races(self, year: int) -> pd.DataFrame:
        """Get all races for a specific year."""
        data = self._make_request(f"{year}")
        
        if 'MRData' in data and 'RaceTable' in data['MRData']:
            races = data['MRData']['RaceTable']['Races']
            return pd.DataFrame(races)
        
        return pd.DataFrame()
    
    def get_race_results(self, year: int, round_num: int) -> pd.DataFrame:
        """Get race results for a specific race."""
        data = self._make_request(f"{year}/{round_num}/results")
        
        if 'MRData' in data and 'RaceTable' in data['MRData']:
            race = data['MRData']['RaceTable']['Races'][0]
            results = race['Results']
            
            # Flatten the results data
            flattened_results = []
            for result in results:
                flat_result = {
                    'year': year,
                    'round': round_num,
                    'race_name': race['raceName'],
                    'circuit': race['Circuit']['circuitName'],
                    'date': race['date'],
                    'position': result['position'],
                    'driver_id': result['Driver']['driverId'],
                    'driver_name': f"{result['Driver']['givenName']} {result['Driver']['familyName']}",
                    'constructor_id': result['Constructor']['constructorId'],
                    'constructor_name': result['Constructor']['name'],
                    'grid': result['grid'],
                    'laps': result['laps'],
                    'status': result['status'],
                    'points': result['points']
                }
                
                # Add time information if available
                if 'Time' in result:
                    flat_result['time'] = result['Time']['time']
                if 'FastestLap' in result:
                    flat_result['fastest_lap_time'] = result['FastestLap']['time']
                    flat_result['fastest_lap_rank'] = result['FastestLap']['rank']
                
                flattened_results.append(flat_result)
            
            return pd.DataFrame(flattened_results)
        
        return pd.DataFrame()
    
    def get_qualifying_results(self, year: int, round_num: int) -> pd.DataFrame:
        """Get qualifying results for a specific race."""
        data = self._make_request(f"{year}/{round_num}/qualifying")
        
        if 'MRData' in data and 'RaceTable' in data['MRData']:
            race = data['MRData']['RaceTable']['Races'][0]
            qualifying = race['Qualifying']
            
            # Flatten the qualifying data
            flattened_qualifying = []
            for result in qualifying:
                flat_result = {
                    'year': year,
                    'round': round_num,
                    'race_name': race['raceName'],
                    'circuit': race['Circuit']['circuitName'],
                    'date': race['date'],
                    'position': result['position'],
                    'driver_id': result['Driver']['driverId'],
                    'driver_name': f"{result['Driver']['givenName']} {result['Driver']['familyName']}",
                    'constructor_id': result['Constructor']['constructorId'],
                    'constructor_name': result['Constructor']['name']
                }
                
                # Add Q1, Q2, Q3 times if available
                for q_session in ['Q1', 'Q2', 'Q3']:
                    if q_session in result:
                        flat_result[f'{q_session.lower()}_time'] = result[q_session]['time']
                
                flattened_qualifying.append(flat_result)
            
            return pd.DataFrame(flattened_qualifying)
        
        return pd.DataFrame()
    
    def get_pit_stops(self, year: int, round_num: int) -> pd.DataFrame:
        """Get pit stop data for a specific race."""
        data = self._make_request(f"{year}/{round_num}/pitstops")
        
        if 'MRData' in data and 'RaceTable' in data['MRData']:
            race = data['MRData']['RaceTable']['Races'][0]
            pit_stops = race['PitStops']
            
            # Flatten the pit stop data
            flattened_pit_stops = []
            for pit_stop in pit_stops:
                flat_pit_stop = {
                    'year': year,
                    'round': round_num,
                    'race_name': race['raceName'],
                    'circuit': race['Circuit']['circuitName'],
                    'date': race['date'],
                    'driver_id': pit_stop['driverId'],
                    'lap': pit_stop['lap'],
                    'stop': pit_stop['stop'],
                    'time': pit_stop['time'],
                    'duration': pit_stop['duration']
                }
                
                flattened_pit_stops.append(flat_pit_stop)
            
            return pd.DataFrame(flattened_pit_stops)
        
        return pd.DataFrame()
    
    def get_constructor_standings(self, year: int) -> pd.DataFrame:
        """Get constructor standings for a specific year."""
        data = self._make_request(f"{year}/constructorStandings")
        
        if 'MRData' in data and 'StandingsTable' in data['MRData']:
            standings = data['MRData']['StandingsTable']['StandingsLists'][0]['ConstructorStandings']
            
            # Flatten the standings data
            flattened_standings = []
            for standing in standings:
                flat_standing = {
                    'year': year,
                    'position': standing['position'],
                    'constructor_id': standing['Constructor']['constructorId'],
                    'constructor_name': standing['Constructor']['name'],
                    'points': standing['points'],
                    'wins': standing['wins']
                }
                
                flattened_standings.append(flat_standing)
            
            return pd.DataFrame(flattened_standings)
        
        return pd.DataFrame()
    
    def get_driver_standings(self, year: int) -> pd.DataFrame:
        """Get driver standings for a specific year."""
        data = self._make_request(f"{year}/driverStandings")
        
        if 'MRData' in data and 'StandingsTable' in data['MRData']:
            standings = data['MRData']['StandingsTable']['StandingsLists'][0]['DriverStandings']
            
            # Flatten the standings data
            flattened_standings = []
            for standing in standings:
                flat_standing = {
                    'year': year,
                    'position': standing['position'],
                    'driver_id': standing['Driver']['driverId'],
                    'driver_name': f"{standing['Driver']['givenName']} {standing['Driver']['familyName']}",
                    'constructor_id': standing['Constructors'][0]['constructorId'],
                    'constructor_name': standing['Constructors'][0]['name'],
                    'points': standing['points'],
                    'wins': standing['wins']
                }
                
                flattened_standings.append(flat_standing)
            
            return pd.DataFrame(flattened_standings)
        
        return pd.DataFrame()
    
    def collect_season_data(self, year: int) -> Dict[str, pd.DataFrame]:
        """
        Collect comprehensive data for a specific season.
        
        Args:
            year: Season year
            
        Returns:
            Dictionary containing all collected data
        """
        logger.info(f"Collecting data for season {year}")
        
        season_data = {
            'races': self.get_races(year),
            'constructor_standings': self.get_constructor_standings(year),
            'driver_standings': self.get_driver_standings(year)
        }
        
        # Get race results for each race
        races = season_data['races']
        if not races.empty:
            race_results = []
            qualifying_results = []
            pit_stops = []
            
            for _, race in races.iterrows():
                round_num = race['round']
                logger.info(f"Collecting data for {year} Round {round_num}: {race['raceName']}")
                
                # Get race results
                results = self.get_race_results(year, round_num)
                if not results.empty:
                    race_results.append(results)
                
                # Get qualifying results
                qualifying = self.get_qualifying_results(year, round_num)
                if not qualifying.empty:
                    qualifying_results.append(qualifying)
                
                # Get pit stops
                pits = self.get_pit_stops(year, round_num)
                if not pits.empty:
                    pit_stops.append(pits)
            
            # Combine all race data
            if race_results:
                season_data['race_results'] = pd.concat(race_results, ignore_index=True)
            if qualifying_results:
                season_data['qualifying_results'] = pd.concat(qualifying_results, ignore_index=True)
            if pit_stops:
                season_data['pit_stops'] = pd.concat(pit_stops, ignore_index=True)
        
        return season_data
    
    def save_data(self, data: Dict[str, pd.DataFrame], year: int) -> None:
        """Save collected data to CSV files."""
        import os
        
        # Create directory for the year
        year_dir = f"data/raw/ergast/{year}"
        os.makedirs(year_dir, exist_ok=True)
        
        # Save each dataframe
        for key, df in data.items():
            if not df.empty:
                filepath = os.path.join(year_dir, f"{key}.csv")
                df.to_csv(filepath, index=False)
                logger.info(f"Saved {key} data to {filepath}")
    
    def load_data(self, year: int) -> Dict[str, pd.DataFrame]:
        """Load previously saved data."""
        import os
        
        year_dir = f"data/raw/ergast/{year}"
        data = {}
        
        if os.path.exists(year_dir):
            for filename in os.listdir(year_dir):
                if filename.endswith('.csv'):
                    key = filename.replace('.csv', '')
                    filepath = os.path.join(year_dir, filename)
                    data[key] = pd.read_csv(filepath)
        
        return data
