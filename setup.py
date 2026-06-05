from setuptools import setup, find_packages

setup(
    name="hybrid-qcnn-traffic",
    version="1.0.0",
    description="Hybrid Quantum-Classical CNN for Traffic Sign Recognition",
    author="IIT Research Group",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "pennylane>=0.35.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
    ],
)
