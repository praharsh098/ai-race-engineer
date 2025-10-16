"""
Strategy Optimizer

This module implements Monte Carlo simulation and optimization
for F1 pit stop strategies.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from dataclasses import dataclass
from enum import Enum
import itertools
from concurrent.futures import ThreadPoolExecutor
import time

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TireCompound(Enum):
    """Tire compound options."""
    SOFT = "SOFT"
    MEDIUM = "MEDIUM"
    HARD = "HARD"
    INTERMEDIATE = "INTERMEDIATE"
    WET = "WET"

@dataclass
class PitStop:
    """Represents a pit stop."""
    lap: int
    tire_compound: TireCompound
    duration: float = 20.0  # Standard pit stop time in seconds

@dataclass
class Strategy:
    """Represents a pit stop strategy."""
    pit_stops: List[PitStop]
    total_laps: int
    starting_compound: TireCompound
    
    def __post_init__(self):
        """Validate strategy after initialization."""
        if not self.pit_stops:
            self.pit_stops = []
        
        # Sort pit stops by lap
        self.pit_stops.sort(key=lambda x: x.lap)
        
        # Validate pit stop order
        for i, pit_stop in enumerate(self.pit_stops):
            if pit_stop.lap <= 0 or pit_stop.lap > self.total_laps:
                raise ValueError(f"Invalid pit stop lap: {pit_stop.lap}")
            
            if i > 0 and pit_stop.lap <= self.pit_stops[i-1].lap:
                raise ValueError(f"Pit stops must be in chronological order")

@dataclass
class RaceConditions:
    """Represents race conditions."""
    total_laps: int
    track_length: float  # in km
    pit_lane_loss: float = 20.0  # seconds lost in pit lane
    weather_condition: str = "DRY"
    temperature: float = 25.0
    safety_car_probability: float = 0.1
    red_flag_probability: float = 0.01

class StrategyOptimizer:
    """Optimizes pit stop strategies using Monte Carlo simulation."""
    
    def __init__(self, lap_time_predictor=None, tire_degradation_model=None):
        """
        Initialize the strategy optimizer.
        
        Args:
            lap_time_predictor: Trained lap time prediction model
            tire_degradation_model: Trained tire degradation model
        """
        self.lap_time_predictor = lap_time_predictor
        self.tire_degradation_model = tire_degradation_model
        
        # Default tire performance characteristics
        self.tire_performance = {
            TireCompound.SOFT: {
                'base_lap_time': 90.0,  # Base lap time in seconds
                'degradation_rate': 0.1,  # Seconds per lap degradation
                'max_laps': 25
            },
            TireCompound.MEDIUM: {
                'base_lap_time': 91.0,
                'degradation_rate': 0.08,
                'max_laps': 35
            },
            TireCompound.HARD: {
                'base_lap_time': 92.0,
                'degradation_rate': 0.06,
                'max_laps': 50
            },
            TireCompound.INTERMEDIATE: {
                'base_lap_time': 95.0,
                'degradation_rate': 0.12,
                'max_laps': 20
            },
            TireCompound.WET: {
                'base_lap_time': 100.0,
                'degradation_rate': 0.15,
                'max_laps': 15
            }
        }
    
    def generate_strategies(self, race_conditions: RaceConditions, 
                          max_pit_stops: int = 3,
                          pit_lap_step: int = 5,
                          max_strategies: int = 2000) -> List[Strategy]:
        """
        Generate all possible pit stop strategies.
        
        Args:
            race_conditions: Race conditions
            max_pit_stops: Maximum number of pit stops
            
        Returns:
            List of possible strategies
        """
        logger.info(f"Generating strategies for {race_conditions.total_laps} lap race...")
        
        strategies = []
        
        # Generate strategies with different numbers of pit stops
        for num_pits in range(max_pit_stops + 1):
            if num_pits == 0:
                # No pit stops - one compound for entire race
                for compound in TireCompound:
                    if self._is_compound_suitable(compound, race_conditions.total_laps):
                        strategy = Strategy(
                            pit_stops=[],
                            total_laps=race_conditions.total_laps,
                            starting_compound=compound
                        )
                        strategies.append(strategy)
            else:
                # Generate pit stop combinations
                pit_combinations = self._generate_pit_combinations(
                    race_conditions.total_laps, num_pits, pit_lap_step
                )
                
                for pit_laps in pit_combinations:
                    for compound_sequence in self._generate_compound_sequences(num_pits + 1):
                        pit_stops = []
                        for i, lap in enumerate(pit_laps):
                            pit_stops.append(PitStop(
                                lap=lap,
                                tire_compound=compound_sequence[i + 1]
                            ))
                        
                        strategy = Strategy(
                            pit_stops=pit_stops,
                            total_laps=race_conditions.total_laps,
                            starting_compound=compound_sequence[0]
                        )
                        strategies.append(strategy)
        
        # Subsample if too many strategies
        if max_strategies is not None and len(strategies) > max_strategies:
            rng = np.random.default_rng(42)
            indices = rng.choice(len(strategies), size=max_strategies, replace=False)
            strategies = [strategies[i] for i in indices]
        logger.info(f"Generated {len(strategies)} strategies")
        return strategies
    
    def _is_compound_suitable(self, compound: TireCompound, total_laps: int) -> bool:
        """Check if a compound is suitable for the race distance."""
        return self.tire_performance[compound]['max_laps'] >= total_laps
    
    def _generate_pit_combinations(self, total_laps: int, num_pits: int, step: int = 5) -> List[List[int]]:
        """Generate pit stop lap combinations with configurable step size."""
        # Generate combinations of pit stop laps
        min_lap = 5  # Minimum lap for first pit stop
        max_lap = total_laps - 5  # Maximum lap for last pit stop
        
        if num_pits == 0:
            return [[]]
        
        # Generate all combinations of pit stop laps
        pit_laps = list(range(min_lap, max_lap + 1, step))
        combinations = list(itertools.combinations(pit_laps, num_pits))
        
        # Filter out invalid combinations (too close together)
        valid_combinations = []
        for combo in combinations:
            if all(combo[i+1] - combo[i] >= 5 for i in range(len(combo) - 1)):
                valid_combinations.append(list(combo))
        
        return valid_combinations
    
    def _generate_compound_sequences(self, length: int) -> List[List[TireCompound]]:
        """Generate all possible tire compound sequences."""
        compounds = [TireCompound.SOFT, TireCompound.MEDIUM, TireCompound.HARD]
        sequences = list(itertools.product(compounds, repeat=length))
        return [list(seq) for seq in sequences]
    
    def simulate_strategy(self, strategy: Strategy, race_conditions: RaceConditions,
                         num_simulations: int = 1000) -> Dict[str, Any]:
        """
        Simulate a strategy using Monte Carlo methods.
        
        Args:
            strategy: Strategy to simulate
            race_conditions: Race conditions
            num_simulations: Number of Monte Carlo simulations
            
        Returns:
            Simulation results
        """
        logger.info(f"Simulating strategy with {len(strategy.pit_stops)} pit stops...")
        
        simulation_results = []
        
        for sim in range(num_simulations):
            # Simulate race with random events
            race_time = self._simulate_single_race(strategy, race_conditions)
            simulation_results.append(race_time)
        
        # Calculate statistics
        results = {
            'mean_time': np.mean(simulation_results),
            'std_time': np.std(simulation_results),
            'min_time': np.min(simulation_results),
            'max_time': np.max(simulation_results),
            'percentile_25': np.percentile(simulation_results, 25),
            'percentile_75': np.percentile(simulation_results, 75),
            'simulation_results': simulation_results
        }
        
        return results
    
    def _simulate_single_race(self, strategy: Strategy, 
                             race_conditions: RaceConditions) -> float:
        """Simulate a single race with the given strategy."""
        total_time = 0.0
        current_compound = strategy.starting_compound
        tire_age = 0
        
        for lap in range(1, race_conditions.total_laps + 1):
            # Check if pit stop occurs this lap
            pit_stop = None
            for pit in strategy.pit_stops:
                if pit.lap == lap:
                    pit_stop = pit
                    break
            
            if pit_stop:
                # Perform pit stop
                total_time += race_conditions.pit_lane_loss
                current_compound = pit_stop.tire_compound
                tire_age = 0
            
            # Calculate lap time
            lap_time = self._calculate_lap_time(
                current_compound, tire_age, race_conditions
            )
            
            total_time += lap_time
            tire_age += 1
            
            # Apply random events
            if np.random.random() < race_conditions.safety_car_probability:
                total_time += 5.0  # Safety car adds time
            
            if np.random.random() < race_conditions.red_flag_probability:
                total_time += 30.0  # Red flag adds time
        
        return total_time
    
    def _calculate_lap_time(self, compound: TireCompound, tire_age: int,
                           race_conditions: RaceConditions) -> float:
        """Calculate lap time for given conditions."""
        if self.lap_time_predictor and self.tire_degradation_model:
            # Use ML models if available
            try:
                base_time = self.lap_time_predictor.predict_single_lap(
                    tire_compound=compound.value,
                    tire_age=tire_age,
                    fuel_effect=1.0 - (tire_age / race_conditions.total_laps) * 0.1,
                    track_position=1
                )
                return base_time
            except:
                pass
        
        # Fallback to rule-based calculation
        base_time = self.tire_performance[compound]['base_lap_time']
        degradation_rate = self.tire_performance[compound]['degradation_rate']
        
        # Apply tire degradation
        degradation = degradation_rate * tire_age
        
        # Apply weather effects
        weather_multiplier = self._get_weather_multiplier(race_conditions.weather_condition)
        
        # Apply temperature effects
        temp_effect = self._get_temperature_effect(race_conditions.temperature)
        
        lap_time = (base_time + degradation) * weather_multiplier * temp_effect
        
        return lap_time
    
    def _get_weather_multiplier(self, weather_condition: str) -> float:
        """Get weather multiplier for lap time."""
        weather_multipliers = {
            'DRY': 1.0,
            'CLOUDY': 1.02,
            'RAIN': 1.15,
            'HEAVY_RAIN': 1.25
        }
        return weather_multipliers.get(weather_condition, 1.0)
    
    def _get_temperature_effect(self, temperature: float) -> float:
        """Get temperature effect on lap time."""
        # Optimal temperature is around 25°C
        optimal_temp = 25.0
        temp_diff = abs(temperature - optimal_temp)
        return 1.0 + (temp_diff / 100.0)  # 1% per degree difference
    
    def optimize_strategy(self, race_conditions: RaceConditions,
                         num_simulations: int = 1000) -> Dict[str, Any]:
        """
        Find the optimal strategy for given race conditions.
        
        Args:
            race_conditions: Race conditions
            num_simulations: Number of Monte Carlo simulations
            
        Returns:
            Optimal strategy and results
        """
        logger.info("Optimizing strategy...")
        
        # Generate all possible strategies
        strategies = self.generate_strategies(race_conditions)
        
        # Simulate each strategy
        strategy_results = []
        
        for i, strategy in enumerate(strategies):
            logger.info(f"Simulating strategy {i+1}/{len(strategies)}")
            
            try:
                results = self.simulate_strategy(strategy, race_conditions, num_simulations)
                strategy_results.append({
                    'strategy': strategy,
                    'results': results
                })
            except Exception as e:
                logger.warning(f"Error simulating strategy {i+1}: {e}")
                continue
        
        if not strategy_results:
            logger.error("No valid strategies found")
            return {}
        
        # Find optimal strategy (lowest mean time)
        optimal_strategy = min(strategy_results, key=lambda x: x['results']['mean_time'])
        
        # Sort strategies by performance
        sorted_strategies = sorted(strategy_results, key=lambda x: x['results']['mean_time'])
        
        optimization_results = {
            'optimal_strategy': optimal_strategy,
            'all_strategies': sorted_strategies,
            'race_conditions': race_conditions,
            'num_simulations': num_simulations
        }
        
        logger.info(f"Optimal strategy found with mean time: {optimal_strategy['results']['mean_time']:.2f}s")
        
        return optimization_results
    
    def compare_strategies(self, strategies: List[Strategy], 
                          race_conditions: RaceConditions,
                          num_simulations: int = 1000) -> pd.DataFrame:
        """
        Compare multiple strategies.
        
        Args:
            strategies: List of strategies to compare
            race_conditions: Race conditions
            num_simulations: Number of Monte Carlo simulations
            
        Returns:
            DataFrame with comparison results
        """
        logger.info(f"Comparing {len(strategies)} strategies...")
        
        comparison_data = []
        
        for i, strategy in enumerate(strategies):
            logger.info(f"Simulating strategy {i+1}/{len(strategies)}")
            
            try:
                results = self.simulate_strategy(strategy, race_conditions, num_simulations)
                
                comparison_data.append({
                    'strategy_id': i,
                    'num_pit_stops': len(strategy.pit_stops),
                    'starting_compound': strategy.starting_compound.value,
                    'pit_stops': [f"Lap {p.lap}: {p.tire_compound.value}" for p in strategy.pit_stops],
                    'mean_time': results['mean_time'],
                    'std_time': results['std_time'],
                    'min_time': results['min_time'],
                    'max_time': results['max_time'],
                    'percentile_25': results['percentile_25'],
                    'percentile_75': results['percentile_75']
                })
            except Exception as e:
                logger.warning(f"Error simulating strategy {i+1}: {e}")
                continue
        
        return pd.DataFrame(comparison_data)
    
    def analyze_strategy_robustness(self, strategy: Strategy, 
                                  race_conditions: RaceConditions,
                                  num_simulations: int = 1000) -> Dict[str, Any]:
        """
        Analyze strategy robustness under different conditions.
        
        Args:
            strategy: Strategy to analyze
            race_conditions: Base race conditions
            num_simulations: Number of Monte Carlo simulations
            
        Returns:
            Robustness analysis results
        """
        logger.info("Analyzing strategy robustness...")
        
        # Test under different weather conditions
        weather_conditions = ['DRY', 'CLOUDY', 'RAIN', 'HEAVY_RAIN']
        weather_results = {}
        
        for weather in weather_conditions:
            test_conditions = RaceConditions(
                total_laps=race_conditions.total_laps,
                track_length=race_conditions.track_length,
                pit_lane_loss=race_conditions.pit_lane_loss,
                weather_condition=weather,
                temperature=race_conditions.temperature,
                safety_car_probability=race_conditions.safety_car_probability,
                red_flag_probability=race_conditions.red_flag_probability
            )
            
            results = self.simulate_strategy(strategy, test_conditions, num_simulations)
            weather_results[weather] = results
        
        # Test under different temperatures
        temperatures = [15, 20, 25, 30, 35]
        temperature_results = {}
        
        for temp in temperatures:
            test_conditions = RaceConditions(
                total_laps=race_conditions.total_laps,
                track_length=race_conditions.track_length,
                pit_lane_loss=race_conditions.pit_lane_loss,
                weather_condition=race_conditions.weather_condition,
                temperature=temp,
                safety_car_probability=race_conditions.safety_car_probability,
                red_flag_probability=race_conditions.red_flag_probability
            )
            
            results = self.simulate_strategy(strategy, test_conditions, num_simulations)
            temperature_results[temp] = results
        
        robustness_analysis = {
            'weather_robustness': weather_results,
            'temperature_robustness': temperature_results,
            'strategy': strategy,
            'base_conditions': race_conditions
        }
        
        return robustness_analysis
    
    def save_optimization_results(self, results: Dict[str, Any], filepath: str) -> None:
        """Save optimization results to file."""
        import pickle
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(results, f)
        
        logger.info(f"Optimization results saved to {filepath}")
    
    def load_optimization_results(self, filepath: str) -> Dict[str, Any]:
        """Load optimization results from file."""
        import pickle
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Results file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            results = pickle.load(f)
        
        logger.info(f"Optimization results loaded from {filepath}")
        return results
