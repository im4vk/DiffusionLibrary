#!/usr/bin/env python3
"""
Setup script for the Simple AI Diffusion Library

This script helps you set up the environment and run initial tests.
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"   Command: {command}")
        print(f"   Error: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is suitable."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python {version.major}.{version.minor} is too old")
        print("   This library requires Python 3.8 or newer")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is suitable")
    return True

def install_dependencies():
    """Install required dependencies."""
    print("📦 Installing dependencies...")
    
    # Check if we're in a virtual environment
    in_venv = hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    
    if not in_venv:
        print("⚠️  Warning: You're not in a virtual environment")
        response = input("   Continue anyway? (y/N): ").lower().strip()
        if response != 'y':
            print("   Please create a virtual environment first:")
            print("   python -m venv diffusion_env")
            print("   source diffusion_env/bin/activate  # On Windows: diffusion_env\\Scripts\\activate")
            return False
    
    # Install PyTorch first (CPU version for compatibility)
    commands = [
        ("pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu", "Installing PyTorch (CPU)"),
        ("pip install numpy matplotlib Pillow tqdm", "Installing other dependencies")
    ]
    
    for command, description in commands:
        if not run_command(command, description):
            return False
    
    return True

def run_tests():
    """Run the quick test suite."""
    print("🧪 Running tests...")
    
    try:
        # Import and run the test
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from quick_test import main as test_main
        
        result = test_main()
        return result == 0
    except ImportError as e:
        print(f"❌ Failed to import test module: {e}")
        return False
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def main():
    """Main setup function."""
    print("🎨 Simple AI Diffusion Library Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return 1
    
    # Install dependencies
    if not install_dependencies():
        print("\n❌ Setup failed during dependency installation")
        return 1
    
    # Run tests
    if not run_tests():
        print("\n❌ Setup completed but tests failed")
        print("   You may need to debug the installation")
        return 1
    
    print("\n" + "=" * 50)
    print("🎉 SETUP COMPLETED SUCCESSFULLY!")
    print("\n🚀 What's next?")
    print("1. Run the interactive demo:")
    print("   python demo.py")
    print("")
    print("2. Read the documentation:")
    print("   cat README.md")
    print("")
    print("3. Start experimenting:")
    print("   python -c \"from diffusion_model import SimpleDiffusionModel; print('Ready to go!')\"")
    print("")
    print("Happy learning! 🎊")
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)