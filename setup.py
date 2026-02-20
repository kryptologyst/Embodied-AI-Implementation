#!/usr/bin/env python3
"""Setup script for the embodied AI implementation."""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status.
    
    Args:
        command: Command to run
        description: Description of what the command does
        
    Returns:
        True if command succeeded, False otherwise
    """
    print(f"📦 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"   ✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ❌ {description} failed: {e}")
        if e.stdout:
            print(f"   stdout: {e.stdout}")
        if e.stderr:
            print(f"   stderr: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print(f"   ❌ Python 3.10+ required, found {version.major}.{version.minor}")
        return False
    else:
        print(f"   ✓ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True


def install_dependencies():
    """Install required dependencies."""
    print("📚 Installing dependencies...")
    
    # Check if requirements.txt exists
    if not Path("requirements.txt").exists():
        print("   ❌ requirements.txt not found")
        return False
    
    # Install dependencies
    success = run_command(
        f"{sys.executable} -m pip install -r requirements.txt",
        "Installing Python packages"
    )
    
    return success


def create_directories():
    """Create necessary directories."""
    print("📁 Creating directory structure...")
    
    directories = [
        "logs",
        "data",
        "models",
        "checkpoints",
        "assets",
        "assets/generated",
        "assets/visualizations",
        "config",
        "launch",
        "robots/urdf",
        "robots/config",
        "tests",
        "notebooks",
        "scripts"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("   ✓ Directory structure created")
    return True


def run_basic_test():
    """Run basic functionality test."""
    print("🧪 Running basic functionality test...")
    
    if not Path("test_basic.py").exists():
        print("   ❌ test_basic.py not found")
        return False
    
    success = run_command(
        f"{sys.executable} test_basic.py",
        "Basic functionality test"
    )
    
    return success


def main():
    """Main setup function."""
    print("=" * 60)
    print("EMBODIED AI IMPLEMENTATION - SETUP")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        print("\n❌ Setup failed: Incompatible Python version")
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        print("\n❌ Setup failed: Could not create directories")
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("\n❌ Setup failed: Could not install dependencies")
        sys.exit(1)
    
    # Run basic test
    if not run_basic_test():
        print("\n⚠️  Setup completed with warnings: Basic test failed")
        print("   You may need to install additional dependencies manually")
    else:
        print("\n🎉 Setup completed successfully!")
    
    print("\n" + "=" * 60)
    print("NEXT STEPS")
    print("=" * 60)
    print("1. Run training: python src/main.py --algorithm qlearning --episodes 100")
    print("2. Launch demo: streamlit run demo/app.py")
    print("3. Run evaluation: python evaluate.py")
    print("4. Check README.md for more information")
    print("\n⚠️  Remember: This software is for research/education only!")
    print("   See DISCLAIMER.md for important safety information.")


if __name__ == "__main__":
    main()
