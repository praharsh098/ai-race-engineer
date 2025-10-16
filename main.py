"""
AI Race Engineer - Main Script

This script demonstrates the complete workflow of the AI Race Engineer system:
1. Data collection from FastF1 and Ergast API
2. Data preprocessing and feature engineering
3. Model training for lap time prediction and tire degradation
4. Strategy optimization using Monte Carlo simulation
"""

import os
import sys
import logging
from datetime import datetime
import argparse

# Add src to path
sys.path.append('src')

from src.data_collection.fastf1_collector import FastF1Collector
from src.data_collection.ergast_collector import ErgastCollector
from src.data_collection.data_preprocessor import DataPreprocessor
from src.models.lap_time_predictor import LapTimePredictor
from src.models.tire_degradation_model import TireDegradationModel
from src.simulation.strategy_optimizer import StrategyOptimizer, RaceConditions
from src.data_collection.synthetic_data_generator import build_and_save

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ai_race_engineer.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    """Main execution function."""
    
    parser = argparse.ArgumentParser(description="AI Race Engineer")
    parser.add_argument("--demo", action="store_true", help="Run in demo mode with synthetic data")
    parser.add_argument("--samples", type=int, default=100000, help="Synthetic samples to generate in demo mode")
    args = parser.parse_args()

    logger.info("Starting AI Race Engineer workflow...")
    
    # Create necessary directories
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    try:
        if args.demo:
            logger.info("Demo mode enabled: generating synthetic dataset...")
            df, path = build_and_save(num_samples=args.samples)
            logger.info(f"Synthetic training data saved to {path} with {len(df)} rows")
        else:
            # Step 1: Data Collection
            logger.info("Step 1: Data Collection")
            collect_data()
            
            # Step 2: Data Preprocessing
            logger.info("Step 2: Data Preprocessing")
            preprocess_data()
        
        # Step 3: Model Training
        logger.info("Step 3: Model Training")
        train_models()
        
        # Step 4: Strategy Optimization
        logger.info("Step 4: Strategy Optimization")
        optimize_strategies()
        
        # Step 5: Generate Report
        logger.info("Step 5: Generating Report")
        generate_report()
        
        logger.info("AI Race Engineer workflow completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in main workflow: {e}")
        raise

def collect_data():
    """Collect data from various sources."""
    
    logger.info("Collecting data from FastF1...")
    
    # FastF1 data collection
    fastf1_collector = FastF1Collector()
    
    # Collect data for recent races
    recent_races = [
        (2023, 'Monaco'),
        (2023, 'Silverstone'),
        (2023, 'Spa'),
        (2023, 'Monza'),
        (2023, 'Suzuka')
    ]
    
    fastf1_data = {}
    for year, event in recent_races:
        try:
            logger.info(f"Collecting data for {year} {event}")
            race_data = fastf1_collector.get_race_data(year, event, 'R')
            if race_data:
                fastf1_data[f"{year}_{event}"] = race_data
        except Exception as e:
            logger.warning(f"Could not collect data for {year} {event}: {e}")
    
    # Save FastF1 data
    if fastf1_data:
        fastf1_collector.save_data(fastf1_data, 'fastf1_data.pkl')
        logger.info(f"Saved FastF1 data for {len(fastf1_data)} races")
    
    # Ergast data collection
    logger.info("Collecting historical data from Ergast API...")
    
    ergast_collector = ErgastCollector()
    
    # Collect recent season data
    try:
        season_data = ergast_collector.collect_season_data(2023)
        if season_data:
            ergast_collector.save_data(season_data, 2023)
            logger.info("Saved Ergast data for 2023 season")
    except Exception as e:
        logger.warning(f"Could not collect Ergast data: {e}")

def preprocess_data():
    """Preprocess and clean collected data."""
    
    logger.info("Preprocessing data...")
    
    preprocessor = DataPreprocessor()
    
    # Load FastF1 data
    fastf1_collector = FastF1Collector()
    try:
        fastf1_data = fastf1_collector.load_data('fastf1_data.pkl')
        if fastf1_data:
            logger.info("Loaded FastF1 data for preprocessing")
            
            # Process each race
            processed_races = []
            for race_key, race_data in fastf1_data.items():
                if 'laps' in race_data and not race_data['laps'].empty:
                    # Clean lap data
                    cleaned_laps = preprocessor.clean_lap_data(race_data['laps'])
                    
                    # Clean weather data
                    weather_data = None
                    if 'weather' in race_data and not race_data['weather'].empty:
                        weather_data = preprocessor.clean_weather_data(race_data['weather'])
                    
                    # Engineer features
                    if not cleaned_laps.empty:
                        engineered_laps = preprocessor.engineer_features(cleaned_laps, weather_data)
                        processed_races.append(engineered_laps)
            
            # Combine all processed data
            if processed_races:
                combined_data = pd.concat(processed_races, ignore_index=True)
                
                # Create training dataset
                training_data = preprocessor.create_training_dataset(combined_data)
                
                # Save processed data
                preprocessor.save_processed_data(training_data, 'training_data.csv')
                logger.info(f"Saved processed training data with {len(training_data)} samples")
            else:
                logger.warning("No valid data for preprocessing")
        else:
            logger.warning("No FastF1 data available for preprocessing")
    except Exception as e:
        logger.warning(f"Error preprocessing data: {e}")

def train_models():
    """Train machine learning models."""
    
    logger.info("Training machine learning models...")
    
    # Load processed data
    preprocessor = DataPreprocessor()
    training_data = preprocessor.load_processed_data('training_data.csv')
    
    if training_data.empty:
        logger.warning("No training data available, using sample data")
        # Generate sample data for demonstration
        training_data = generate_sample_data()
    
    # Train lap time predictor
    logger.info("Training lap time predictor...")
    
    lap_time_predictor = LapTimePredictor(model_type='xgboost')
    
    try:
        metrics = lap_time_predictor.train(training_data)
        logger.info(f"Lap time predictor trained - R2: {metrics['test_r2']:.4f}")
        
        # Save model
        lap_time_predictor.save_model('models/lap_time_predictor.pkl')
        logger.info("Lap time predictor saved")
        
    except Exception as e:
        logger.error(f"Error training lap time predictor: {e}")
    
    # Train tire degradation model
    logger.info("Training tire degradation model...")
    
    tire_degradation_model = TireDegradationModel(model_type='polynomial')
    
    try:
        metrics = tire_degradation_model.train(training_data)
        logger.info(f"Tire degradation model trained - R2: {metrics['r2']:.4f}")
        
        # Save model
        tire_degradation_model.save_model('models/tire_degradation_model.pkl')
        logger.info("Tire degradation model saved")
        
    except Exception as e:
        logger.error(f"Error training tire degradation model: {e}")

def optimize_strategies():
    """Optimize pit stop strategies."""
    
    logger.info("Optimizing pit stop strategies...")
    
    # Load trained models
    lap_time_predictor = LapTimePredictor()
    tire_degradation_model = TireDegradationModel()
    
    try:
        lap_time_predictor.load_model('models/lap_time_predictor.pkl')
        tire_degradation_model.load_model('models/tire_degradation_model.pkl')
        logger.info("Loaded trained models")
    except Exception as e:
        logger.warning(f"Could not load models: {e}")
        # Use default models
        lap_time_predictor = None
        tire_degradation_model = None
    
    # Create strategy optimizer
    optimizer = StrategyOptimizer(lap_time_predictor, tire_degradation_model)
    
    # Define race conditions
    race_conditions = RaceConditions(
        total_laps=50,
        track_length=5.0,
        pit_lane_loss=20.0,
        weather_condition='DRY',
        temperature=25.0,
        safety_car_probability=0.1,
        red_flag_probability=0.01
    )
    
    # Optimize strategy
    try:
        results = optimizer.optimize_strategy(race_conditions, num_simulations=1000)
        
        if results:
            # Save optimization results
            optimizer.save_optimization_results(results, 'results/optimization_results.pkl')
            
            # Display results
            optimal_strategy = results['optimal_strategy']
            strategy = optimal_strategy['strategy']
            strategy_results = optimal_strategy['results']
            
            logger.info(f"Optimal strategy found:")
            logger.info(f"  Starting compound: {strategy.starting_compound.value}")
            logger.info(f"  Pit stops: {len(strategy.pit_stops)}")
            logger.info(f"  Mean race time: {strategy_results['mean_time']:.2f}s")
            
            if strategy.pit_stops:
                for i, pit_stop in enumerate(strategy.pit_stops):
                    logger.info(f"  Pit stop {i+1}: Lap {pit_stop.lap} - {pit_stop.tire_compound.value}")
        else:
            logger.warning("No optimal strategy found")
            
    except Exception as e:
        logger.error(f"Error optimizing strategies: {e}")

def generate_report():
    """Generate analysis report."""
    
    logger.info("Generating analysis report...")
    
    report = f"""
# AI Race Engineer Analysis Report
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Overview
This report summarizes the analysis performed by the AI Race Engineer system.

## Data Collection
- FastF1 data collected for recent races
- Historical data collected from Ergast API
- Data cleaned and preprocessed for analysis

## Model Performance
- Lap time prediction model trained
- Tire degradation model trained
- Models saved for future use

## Strategy Optimization
- Monte Carlo simulation performed
- Optimal strategy identified
- Results saved for analysis

## Next Steps
1. Run the Streamlit dashboard: `streamlit run src/dashboard/app.py`
2. Analyze results in the interactive interface
3. Compare different strategies
4. Export recommendations

## Files Generated
- `data/processed/training_data.csv` - Processed training data
- `models/lap_time_predictor.pkl` - Trained lap time predictor
- `models/tire_degradation_model.pkl` - Trained tire degradation model
- `results/optimization_results.pkl` - Strategy optimization results
- `ai_race_engineer.log` - Execution log

## Usage
To start the interactive dashboard:
```bash
streamlit run src/dashboard/app.py
```

To run the complete workflow again:
```bash
python main.py
```
"""
    
    with open('results/analysis_report.md', 'w') as f:
        f.write(report)
    
    logger.info("Analysis report generated: results/analysis_report.md")

def generate_sample_data():
    """Generate sample data for demonstration."""
    
    import pandas as pd
    import numpy as np
    
    logger.info("Generating sample data for demonstration...")
    
    # Generate sample lap data
    n_samples = 5000
    
    sample_data = pd.DataFrame({
        'tire_compound_encoded': np.random.choice([1, 2, 3], n_samples),
        'tire_age': np.random.randint(1, 30, n_samples),
        'fuel_effect': np.random.uniform(0.5, 1.0, n_samples),
        'track_position': np.random.randint(1, 20, n_samples),
        'lap_time_delta': np.random.normal(0, 0.5, n_samples),
        'tire_degradation': np.random.normal(0.1, 0.05, n_samples),
        'fuel_load_effect': np.random.normal(0.05, 0.02, n_samples),
        'position_effect': np.random.normal(0, 0.1, n_samples),
        'drs_effect': np.random.choice([-0.2, 0], n_samples),
        'total_effect': np.random.normal(0, 0.1, n_samples),
        'target_lap_time': np.random.normal(90, 5, n_samples)
    })
    
    return sample_data

if __name__ == "__main__":
    main()
