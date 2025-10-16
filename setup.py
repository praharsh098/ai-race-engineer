"""
Setup script for AI Race Engineer

This script helps set up the AI Race Engineer system.
"""

import os
import sys
import subprocess
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def install_requirements():
    """Install required packages."""
    
    logger.info("Installing required packages...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        logger.info("Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Error installing requirements: {e}")
        return False

def create_directories():
    """Create necessary directories."""
    
    logger.info("Creating directories...")
    
    directories = [
        "data",
        "data/raw",
        "data/processed",
        "models",
        "results",
        "logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Created directory: {directory}")

def test_installation():
    """Test the installation."""
    
    logger.info("Testing installation...")
    
    try:
        # Run the test script
        result = subprocess.run([sys.executable, "test_installation.py"], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("Installation test passed!")
            return True
        else:
            logger.error(f"Installation test failed: {result.stderr}")
            return False
    except Exception as e:
        logger.error(f"Error running installation test: {e}")
        return False

def main():
    """Main setup function."""
    
    logger.info("Setting up AI Race Engineer...")
    
    # Step 1: Create directories
    create_directories()
    
    # Step 2: Install requirements
    if not install_requirements():
        logger.error("Failed to install requirements")
        return False
    
    # Step 3: Test installation
    if not test_installation():
        logger.error("Installation test failed")
        return False
    
    logger.info("Setup completed successfully!")
    
    print("\n" + "="*50)
    print("AI Race Engineer Setup Complete!")
    print("="*50)
    print("\nNext steps:")
    print("1. Run the main script: python main.py")
    print("2. Start the dashboard: streamlit run src/dashboard/app.py")
    print("3. Open the example notebook: jupyter notebook notebooks/example_usage.ipynb")
    print("\nFor more information, see the README.md file.")
    
    return True

if __name__ == "__main__":
    main()
