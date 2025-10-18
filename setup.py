from setuptools import setup, find_packages

setup(
    name="photonic-ai-simulator",
    version="0.1.0",
    description="AI Accelerator Simulator inspired by photonic computing",
    author="Your Name",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24.0",
        "torch>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "scipy>=1.10.0",
        "pytest>=7.4.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "pandas>=2.0.0",
    ],
    python_requires=">=3.8",
)
