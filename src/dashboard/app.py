"""
AI Race Engineer Dashboard

Interactive Streamlit dashboard for F1 strategy analysis and optimization.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
import argparse

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.lap_time_predictor import LapTimePredictor
from src.models.tire_degradation_model import TireDegradationModel
from src.simulation.strategy_optimizer import StrategyOptimizer, RaceConditions, TireCompound
from src.data_collection.fastf1_collector import FastF1Collector
from src.data_collection.ergast_collector import ErgastCollector
from src.data_collection.data_preprocessor import DataPreprocessor
from src.data_collection.synthetic_data_generator import build_and_save, generate_synthetic_training_data

# Page configuration
st.set_page_config(
    page_title="AI Race Engineer",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .strategy-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main dashboard application."""
    
    # Header
    st.markdown('<h1 class="main-header">🏎️ AI Race Engineer</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Home", "📊 Data Collection", "🤖 ML Models", "🎯 Strategy Optimization", "📈 Analysis", "⚙️ Settings"]
    )
    
    # Page routing
    if page == "🏠 Home":
        show_home_page()
    elif page == "📊 Data Collection":
        show_data_collection_page()
    elif page == "🤖 ML Models":
        show_ml_models_page()
    elif page == "🎯 Strategy Optimization":
        show_strategy_optimization_page()
    elif page == "📈 Analysis":
        show_analysis_page()
    elif page == "⚙️ Settings":
        show_settings_page()

def show_home_page():
    """Display the home page."""
    
    st.markdown("## Welcome to AI Race Engineer")
    st.markdown("""
    This dashboard provides comprehensive F1 race analysis and strategy optimization using machine learning.
    
    ### Features:
    - **Data Collection**: Automated F1 data gathering from FastF1 and Ergast API
    - **ML Models**: Lap time prediction and tire degradation modeling
    - **Strategy Optimization**: Monte Carlo simulation for pit stop strategies
    - **Interactive Analysis**: Real-time insights and recommendations
    """)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Data Sources", "2", "FastF1 + Ergast")
    
    with col2:
        st.metric("ML Models", "3", "Lap Time + Tire Degradation")
    
    with col3:
        st.metric("Strategy Types", "5+", "Pit Stop Combinations")
    
    with col4:
        st.metric("Simulations", "1000+", "Monte Carlo per Strategy")
    
    # Quick start
    st.markdown("## Quick Start")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🚀 Get Started")
        st.markdown("""
        1. **Collect Data**: Use the Data Collection page to gather F1 data
        2. **Train Models**: Use the ML Models page to train prediction models
        3. **Optimize Strategy**: Use the Strategy Optimization page to find optimal strategies
        4. **Analyze Results**: Use the Analysis page to visualize and compare strategies
        """)
    
    with col2:
        st.markdown("### 📊 Recent Activity")
        st.info("No recent activity. Start by collecting data!")
    
    # Sample data preview
    st.markdown("## Sample Data Preview")
    
    # Create sample data for demonstration
    sample_data = pd.DataFrame({
        'Lap': range(1, 21),
        'Lap Time': np.random.normal(90, 2, 20),
        'Tire Compound': ['SOFT'] * 10 + ['MEDIUM'] * 10,
        'Tire Age': list(range(1, 11)) + list(range(1, 11)),
        'Position': [1] * 20
    })
    
    st.dataframe(sample_data.head(10))
    
    # Sample visualization
    fig = px.line(sample_data, x='Lap', y='Lap Time', 
                  color='Tire Compound', title='Sample Lap Time Progression')
    st.plotly_chart(fig, use_container_width=True)

def show_data_collection_page():
    """Display the data collection page."""
    
    st.markdown("## 📊 Data Collection")
    st.markdown("Collect F1 data from FastF1 and Ergast API sources.")
    
    # Data source selection
    data_source = st.selectbox("Select Data Source:", ["FastF1", "Ergast API"])
    
    if data_source == "FastF1":
        st.markdown("### FastF1 Data Collection")
        
        col1, col2 = st.columns(2)
        
        with col1:
            year = st.selectbox("Year:", [2023, 2022, 2021, 2020, 2019, 2018])
        
        with col2:
            session = st.selectbox("Session:", ["R", "Q", "FP1", "FP2", "FP3"])
        
        # Event selection
        if st.button("Get Available Events"):
            with st.spinner("Fetching events..."):
                try:
                    collector = FastF1Collector()
                    events = collector.get_available_events(year)
                    st.success(f"Found {len(events)} events for {year}")
                    st.write(events)
                except Exception as e:
                    st.error(f"Error fetching events: {e}")
        
        # Data collection
        event = st.text_input("Event Name (e.g., Monaco, Silverstone):")
        
        if st.button("Collect Data"):
            if event:
                with st.spinner("Collecting data..."):
                    try:
                        collector = FastF1Collector()
                        data = collector.get_race_data(year, event, session)
                        
                        if data:
                            st.success("Data collected successfully!")
                            
                            # Display data summary
                            st.markdown("### Data Summary")
                            
                            if 'laps' in data and not data['laps'].empty:
                                st.write(f"**Laps**: {len(data['laps'])}")
                                st.write(f"**Drivers**: {data['laps']['DriverNumber'].nunique()}")
                                st.write(f"**Tire Compounds**: {data['laps']['Compound'].nunique()}")
                                
                                # Show sample data
                                st.markdown("### Sample Lap Data")
                                st.dataframe(data['laps'].head(10))
                            
                            if 'weather' in data and not data['weather'].empty:
                                st.write(f"**Weather Data Points**: {len(data['weather'])}")
                                
                                # Weather visualization
                                fig = px.line(data['weather'], x='Time', y='AirTemp', 
                                            title='Air Temperature Over Time')
                                st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.error("No data collected")
                    except Exception as e:
                        st.error(f"Error collecting data: {e}")
            else:
                st.warning("Please enter an event name")
    
    else:  # Ergast API
        st.markdown("### Ergast API Data Collection")
        
        col1, col2 = st.columns(2)
        
        with col1:
            year = st.selectbox("Year:", list(range(1950, 2024)))
        
        with col2:
            data_type = st.selectbox("Data Type:", 
                                   ["Race Results", "Qualifying", "Pit Stops", "Standings"])
        
        if st.button("Collect Historical Data"):
            with st.spinner("Collecting historical data..."):
                try:
                    collector = ErgastCollector()
                    
                    if data_type == "Race Results":
                        races = collector.get_races(year)
                        if not races.empty:
                            st.success(f"Found {len(races)} races for {year}")
                            st.dataframe(races)
                    elif data_type == "Standings":
                        standings = collector.get_driver_standings(year)
                        if not standings.empty:
                            st.success(f"Found driver standings for {year}")
                            st.dataframe(standings)
                    else:
                        st.info("Feature coming soon!")
                        
                except Exception as e:
                    st.error(f"Error collecting data: {e}")

def show_ml_models_page():
    """Display the ML models page."""
    
    st.markdown("## 🤖 ML Models")
    st.markdown("Train and use machine learning models for lap time prediction and tire degradation.")
    
    # Model selection
    model_type = st.selectbox("Select Model Type:", 
                             ["Lap Time Predictor", "Tire Degradation Model"])
    
    if model_type == "Lap Time Predictor":
        st.markdown("### Lap Time Predictor")
        
        # Model configuration
        col1, col2 = st.columns(2)
        
        with col1:
            algorithm = st.selectbox("Algorithm:", ["XGBoost", "Random Forest", "LightGBM"])
        
        with col2:
            test_size = st.slider("Test Size:", 0.1, 0.5, 0.2)
        
        # Training data
        st.markdown("#### Training Data")
        
        # Sample data for demonstration
        if st.button("Generate Sample Data"):
            sample_data = pd.DataFrame({
                'tire_compound_encoded': np.random.choice([1, 2, 3], 1000),
                'tire_age': np.random.randint(1, 30, 1000),
                'fuel_effect': np.random.uniform(0.5, 1.0, 1000),
                'track_position': np.random.randint(1, 20, 1000),
                'lap_time_delta': np.random.normal(0, 0.5, 1000),
                'tire_degradation': np.random.normal(0.1, 0.05, 1000),
                'fuel_load_effect': np.random.normal(0.05, 0.02, 1000),
                'position_effect': np.random.normal(0, 0.1, 1000),
                'drs_effect': np.random.choice([-0.2, 0], 1000),
                'total_effect': np.random.normal(0, 0.1, 1000),
                'target_lap_time': np.random.normal(90, 5, 1000)
            })
            
            st.session_state.sample_data = sample_data
            st.success("Sample data generated!")
        
        if 'sample_data' in st.session_state:
            st.dataframe(st.session_state.sample_data.head(10))
            
            # Train model
            if st.button("Train Model"):
                with st.spinner("Training model..."):
                    try:
                        predictor = LapTimePredictor(model_type=algorithm.lower().replace(' ', '_'))
                        metrics = predictor.train(st.session_state.sample_data, test_size=test_size)
                        
                        st.success("Model trained successfully!")
                        
                        # Display metrics
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Test R²", f"{metrics['test_r2']:.4f}")
                        
                        with col2:
                            st.metric("Test RMSE", f"{metrics['test_rmse']:.4f}")
                        
                        with col3:
                            st.metric("Test MAE", f"{metrics['test_mae']:.4f}")
                        
                        with col4:
                            st.metric("Train R²", f"{metrics['train_r2']:.4f}")
                        
                        # Feature importance
                        if st.button("Show Feature Importance"):
                            importance = predictor.get_feature_importance()
                            
                            fig = px.bar(importance, x='importance', y='feature', 
                                       orientation='h', title='Feature Importance')
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Save model
                        st.session_state.lap_time_predictor = predictor
                        
                    except Exception as e:
                        st.error(f"Error training model: {e}")
        
        # Prediction interface
        st.markdown("#### Make Predictions")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            tire_compound = st.selectbox("Tire Compound:", ["SOFT", "MEDIUM", "HARD"])
            tire_age = st.slider("Tire Age (laps):", 1, 50, 10)
        
        with col2:
            fuel_effect = st.slider("Fuel Effect:", 0.0, 1.0, 0.8)
            track_position = st.slider("Track Position:", 1, 20, 1)
        
        with col3:
            weather_effect = st.slider("Weather Effect:", -0.5, 0.5, 0.0)
            drs_effect = st.selectbox("DRS Effect:", ["Yes", "No"])
        
        if st.button("Predict Lap Time"):
            if 'lap_time_predictor' in st.session_state:
                try:
                    drs_effect_value = -0.2 if drs_effect == "Yes" else 0.0
                    
                    prediction = st.session_state.lap_time_predictor.predict_single_lap(
                        tire_compound=tire_compound,
                        tire_age=tire_age,
                        fuel_effect=fuel_effect,
                        track_position=track_position,
                        weather_effect=weather_effect,
                        drs_effect=drs_effect_value
                    )
                    
                    st.success(f"Predicted Lap Time: {prediction:.2f} seconds")
                    
                except Exception as e:
                    st.error(f"Error making prediction: {e}")
            else:
                st.warning("Please train a model first")
    
    else:  # Tire Degradation Model
        st.markdown("### Tire Degradation Model")
        
        # Model configuration
        col1, col2 = st.columns(2)
        
        with col1:
            algorithm = st.selectbox("Algorithm:", ["Polynomial", "Random Forest", "Linear"])
        
        with col2:
            max_laps = st.slider("Max Laps:", 10, 100, 50)
        
        # Generate sample data
        if st.button("Generate Tire Degradation Data"):
            sample_data = pd.DataFrame({
                'tire_age': np.random.randint(1, 30, 1000),
                'tire_compound_encoded': np.random.choice([1, 2, 3], 1000),
                'tire_age_squared': np.random.randint(1, 30, 1000) ** 2,
                'tire_age_cubed': np.random.randint(1, 30, 1000) ** 3,
                'compound_age_interaction': np.random.randint(1, 30, 1000) * np.random.choice([1, 2, 3], 1000),
                'weather_effect': np.random.normal(0, 0.1, 1000),
                'track_temp': np.random.normal(25, 5, 1000),
                'lap_time_seconds': np.random.normal(90, 5, 1000)
            })
            
            st.session_state.tire_data = sample_data
            st.success("Tire degradation data generated!")
        
        if 'tire_data' in st.session_state:
            st.dataframe(st.session_state.tire_data.head(10))
            
            # Train model
            if st.button("Train Tire Model"):
                with st.spinner("Training tire degradation model..."):
                    try:
                        degradation_model = TireDegradationModel(model_type=algorithm.lower())
                        metrics = degradation_model.train(st.session_state.tire_data)
                        
                        st.success("Tire degradation model trained successfully!")
                        
                        # Display metrics
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("R²", f"{metrics['r2']:.4f}")
                        
                        with col2:
                            st.metric("RMSE", f"{metrics['rmse']:.4f}")
                        
                        with col3:
                            st.metric("MSE", f"{metrics['mse']:.4f}")
                        
                        # Generate degradation curves
                        if st.button("Generate Degradation Curves"):
                            compounds = ["SOFT", "MEDIUM", "HARD"]
                            comparison_data = degradation_model.compare_compounds(compounds, max_laps)
                            
                            fig = px.line(comparison_data, x='lap', y='degradation', 
                                        color='tire_compound', title='Tire Degradation Curves')
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Save model
                        st.session_state.tire_degradation_model = degradation_model
                        
                    except Exception as e:
                        st.error(f"Error training model: {e}")

def show_strategy_optimization_page():
    """Display the strategy optimization page."""
    
    st.markdown("## 🎯 Strategy Optimization")
    st.markdown("Optimize pit stop strategies using Monte Carlo simulation.")
    
    # Race conditions
    st.markdown("### Race Conditions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        total_laps = st.slider("Total Laps:", 20, 80, 50)
        track_length = st.slider("Track Length (km):", 3.0, 7.0, 5.0)
    
    with col2:
        pit_lane_loss = st.slider("Pit Lane Loss (s):", 15.0, 30.0, 20.0)
        weather_condition = st.selectbox("Weather:", ["DRY", "CLOUDY", "RAIN", "HEAVY_RAIN"])
    
    with col3:
        temperature = st.slider("Temperature (°C):", 15, 40, 25)
        safety_car_prob = st.slider("Safety Car Probability:", 0.0, 0.3, 0.1)
    
    # Strategy parameters
    st.markdown("### Strategy Parameters")
    
    col1, col2 = st.columns(2)
    
    with col1:
        max_pit_stops = st.slider("Max Pit Stops:", 0, 3, 2)
        num_simulations = st.slider("Monte Carlo Simulations:", 100, 5000, 1000)
    
    with col2:
        starting_compound = st.selectbox("Starting Compound:", ["SOFT", "MEDIUM", "HARD"])
        pit_window_min = st.slider("Min Pit Window (laps):", 5, 20, 10)
    
    # Create race conditions
    race_conditions = RaceConditions(
        total_laps=total_laps,
        track_length=track_length,
        pit_lane_loss=pit_lane_loss,
        weather_condition=weather_condition,
        temperature=temperature,
        safety_car_probability=safety_car_prob,
        red_flag_probability=0.01
    )
    
    # Optimize strategy
    if st.button("Optimize Strategy"):
        with st.spinner("Optimizing strategy..."):
            try:
                optimizer = StrategyOptimizer()
                results = optimizer.optimize_strategy(race_conditions, num_simulations)
                
                if results:
                    st.success("Strategy optimization completed!")
                    
                    # Display optimal strategy
                    optimal = results['optimal_strategy']
                    strategy = optimal['strategy']
                    strategy_results = optimal['results']
                    
                    st.markdown("### Optimal Strategy")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Mean Race Time", f"{strategy_results['mean_time']:.2f}s")
                    
                    with col2:
                        st.metric("Standard Deviation", f"{strategy_results['std_time']:.2f}s")
                    
                    with col3:
                        st.metric("Pit Stops", len(strategy.pit_stops))
                    
                    # Strategy details
                    st.markdown("#### Strategy Details")
                    
                    strategy_info = {
                        'Starting Compound': strategy.starting_compound.value,
                        'Total Laps': strategy.total_laps,
                        'Pit Stops': len(strategy.pit_stops)
                    }
                    
                    if strategy.pit_stops:
                        for i, pit_stop in enumerate(strategy.pit_stops):
                            strategy_info[f'Pit Stop {i+1}'] = f"Lap {pit_stop.lap}: {pit_stop.tire_compound.value}"
                    
                    st.json(strategy_info)
                    
                    # Performance distribution
                    fig = px.histogram(
                        x=strategy_results['simulation_results'],
                        title='Race Time Distribution',
                        labels={'x': 'Race Time (seconds)', 'y': 'Frequency'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Save results
                    st.session_state.optimization_results = results
                    
                else:
                    st.error("No valid strategies found")
                    
            except Exception as e:
                st.error(f"Error optimizing strategy: {e}")
    
    # Compare strategies
    if st.button("Compare All Strategies"):
        with st.spinner("Comparing strategies..."):
            try:
                optimizer = StrategyOptimizer()
                strategies = optimizer.generate_strategies(race_conditions, max_pit_stops)
                
                # Limit to top 10 strategies for performance
                top_strategies = strategies[:10]
                
                comparison_results = optimizer.compare_strategies(
                    top_strategies, race_conditions, num_simulations
                )
                
                st.success("Strategy comparison completed!")
                
                # Display comparison table
                st.markdown("### Strategy Comparison")
                st.dataframe(comparison_results)
                
                # Visualization
                fig = px.bar(comparison_results, x='strategy_id', y='mean_time',
                           title='Strategy Performance Comparison')
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error comparing strategies: {e}")

def show_analysis_page():
    """Display the analysis page."""
    
    st.markdown("## 📈 Analysis")
    st.markdown("Analyze and visualize strategy performance.")
    
    # Analysis type
    analysis_type = st.selectbox("Select Analysis Type:", 
                               ["Strategy Performance", "Tire Degradation", "Weather Impact", "Risk Analysis"])
    
    if analysis_type == "Strategy Performance":
        st.markdown("### Strategy Performance Analysis")
        
        # Sample data for demonstration
        if st.button("Generate Sample Performance Data"):
            sample_data = pd.DataFrame({
                'Strategy': [f'Strategy {i+1}' for i in range(10)],
                'Mean Time': np.random.normal(4500, 100, 10),
                'Std Dev': np.random.normal(50, 10, 10),
                'Min Time': np.random.normal(4400, 100, 10),
                'Max Time': np.random.normal(4600, 100, 10),
                'Pit Stops': np.random.choice([0, 1, 2, 3], 10)
            })
            
            st.session_state.performance_data = sample_data
            st.success("Sample performance data generated!")
        
        if 'performance_data' in st.session_state:
            data = st.session_state.performance_data
            
            # Performance comparison
            fig = px.bar(data, x='Strategy', y='Mean Time', 
                        title='Strategy Performance Comparison')
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk analysis
            fig = px.scatter(data, x='Mean Time', y='Std Dev', 
                           size='Pit Stops', hover_name='Strategy',
                           title='Risk vs Performance Analysis')
            st.plotly_chart(fig, use_container_width=True)
    
    elif analysis_type == "Tire Degradation":
        st.markdown("### Tire Degradation Analysis")
        
        # Generate sample degradation data
        if st.button("Generate Degradation Analysis"):
            compounds = ['SOFT', 'MEDIUM', 'HARD']
            degradation_data = []
            
            for compound in compounds:
                for lap in range(1, 51):
                    if compound == 'SOFT':
                        degradation = 0.1 * lap + 0.01 * lap**2
                    elif compound == 'MEDIUM':
                        degradation = 0.08 * lap + 0.005 * lap**2
                    else:  # HARD
                        degradation = 0.06 * lap + 0.003 * lap**2
                    
                    degradation_data.append({
                        'Compound': compound,
                        'Lap': lap,
                        'Degradation': degradation
                    })
            
            st.session_state.degradation_data = pd.DataFrame(degradation_data)
            st.success("Degradation analysis data generated!")
        
        if 'degradation_data' in st.session_state:
            data = st.session_state.degradation_data
            
            # Degradation curves
            fig = px.line(data, x='Lap', y='Degradation', color='Compound',
                         title='Tire Degradation Curves by Compound')
            st.plotly_chart(fig, use_container_width=True)
            
            # Optimal pit windows
            st.markdown("#### Optimal Pit Windows")
            
            pit_windows = []
            for compound in compounds:
                compound_data = data[data['Compound'] == compound]
                # Find lap where degradation exceeds threshold
                threshold = 2.0
                critical_laps = compound_data[compound_data['Degradation'] > threshold]
                
                if not critical_laps.empty:
                    optimal_lap = critical_laps['Lap'].iloc[0]
                else:
                    optimal_lap = 50
                
                pit_windows.append({
                    'Compound': compound,
                    'Optimal Pit Lap': optimal_lap,
                    'Degradation at Pit': compound_data[compound_data['Lap'] == optimal_lap]['Degradation'].iloc[0]
                })
            
            pit_windows_df = pd.DataFrame(pit_windows)
            st.dataframe(pit_windows_df)
    
    elif analysis_type == "Weather Impact":
        st.markdown("### Weather Impact Analysis")
        
        # Generate sample weather impact data
        if st.button("Generate Weather Impact Data"):
            weather_conditions = ['DRY', 'CLOUDY', 'RAIN', 'HEAVY_RAIN']
            impact_data = []
            
            for weather in weather_conditions:
                for lap in range(1, 51):
                    if weather == 'DRY':
                        impact = 0
                    elif weather == 'CLOUDY':
                        impact = 0.5
                    elif weather == 'RAIN':
                        impact = 2.0 + 0.1 * lap
                    else:  # HEAVY_RAIN
                        impact = 5.0 + 0.2 * lap
                    
                    impact_data.append({
                        'Weather': weather,
                        'Lap': lap,
                        'Time Impact': impact
                    })
            
            st.session_state.weather_data = pd.DataFrame(impact_data)
            st.success("Weather impact data generated!")
        
        if 'weather_data' in st.session_state:
            data = st.session_state.weather_data
            
            # Weather impact visualization
            fig = px.line(data, x='Lap', y='Time Impact', color='Weather',
                         title='Weather Impact on Lap Times')
            st.plotly_chart(fig, use_container_width=True)
    
    elif analysis_type == "Risk Analysis":
        st.markdown("### Risk Analysis")
        
        # Generate sample risk data
        if st.button("Generate Risk Analysis Data"):
            strategies = [f'Strategy {i+1}' for i in range(5)]
            risk_data = []
            
            for strategy in strategies:
                for simulation in range(1000):
                    base_time = np.random.normal(4500, 100)
                    risk_factor = np.random.exponential(1.0)
                    total_time = base_time * risk_factor
                    
                    risk_data.append({
                        'Strategy': strategy,
                        'Simulation': simulation,
                        'Race Time': total_time,
                        'Risk Factor': risk_factor
                    })
            
            st.session_state.risk_data = pd.DataFrame(risk_data)
            st.success("Risk analysis data generated!")
        
        if 'risk_data' in st.session_state:
            data = st.session_state.risk_data
            
            # Risk distribution
            fig = px.histogram(data, x='Race Time', color='Strategy',
                             title='Race Time Distribution by Strategy',
                             nbins=50)
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk metrics
            risk_metrics = data.groupby('Strategy').agg({
                'Race Time': ['mean', 'std', 'min', 'max'],
                'Risk Factor': ['mean', 'std']
            }).round(2)
            
            st.markdown("#### Risk Metrics")
            st.dataframe(risk_metrics)

def show_settings_page():
    """Display the settings page."""
    
    st.markdown("## ⚙️ Settings")
    st.markdown("Configure application settings and preferences.")
    
    # General settings
    st.markdown("### General Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Data Collection")
        cache_enabled = st.checkbox("Enable Data Caching", value=True)
        cache_size = st.slider("Cache Size (MB):", 100, 1000, 500)
        
        st.markdown("#### Visualization")
        default_theme = st.selectbox("Default Theme:", ["Light", "Dark", "Auto"])
        chart_style = st.selectbox("Chart Style:", ["Plotly", "Matplotlib", "Seaborn"])
    
    with col2:
        st.markdown("#### ML Models")
        default_algorithm = st.selectbox("Default Algorithm:", ["XGBoost", "Random Forest", "LightGBM"])
        cross_validation_folds = st.slider("CV Folds:", 3, 10, 5)
        
        st.markdown("#### Simulation")
        default_simulations = st.slider("Default Simulations:", 100, 5000, 1000)
        parallel_processing = st.checkbox("Enable Parallel Processing", value=True)
    
    # Advanced settings
    st.markdown("### Advanced Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### API Settings")
        fastf1_cache_dir = st.text_input("FastF1 Cache Directory:", "data/raw/fastf1_cache")
        ergast_base_url = st.text_input("Ergast Base URL:", "http://ergast.com/api/f1")
        
        st.markdown("#### Model Settings")
        model_save_path = st.text_input("Model Save Path:", "models/")
        auto_save_models = st.checkbox("Auto Save Models", value=True)
    
    with col2:
        st.markdown("#### Performance Settings")
        max_memory_usage = st.slider("Max Memory Usage (GB):", 1, 16, 8)
        timeout_seconds = st.slider("Timeout (seconds):", 30, 300, 120)
        
        st.markdown("#### Logging")
        log_level = st.selectbox("Log Level:", ["DEBUG", "INFO", "WARNING", "ERROR"])
        log_to_file = st.checkbox("Log to File", value=True)
    
    # Save settings
    if st.button("Save Settings"):
        settings = {
            'cache_enabled': cache_enabled,
            'cache_size': cache_size,
            'default_theme': default_theme,
            'chart_style': chart_style,
            'default_algorithm': default_algorithm,
            'cross_validation_folds': cross_validation_folds,
            'default_simulations': default_simulations,
            'parallel_processing': parallel_processing,
            'fastf1_cache_dir': fastf1_cache_dir,
            'ergast_base_url': ergast_base_url,
            'model_save_path': model_save_path,
            'auto_save_models': auto_save_models,
            'max_memory_usage': max_memory_usage,
            'timeout_seconds': timeout_seconds,
            'log_level': log_level,
            'log_to_file': log_to_file
        }
        
        st.session_state.settings = settings
        st.success("Settings saved successfully!")
    
    # Reset settings
    if st.button("Reset to Defaults"):
        st.session_state.settings = {}
        st.success("Settings reset to defaults!")

if __name__ == "__main__":
    main()
