from setuptools import setup, find_packages

setup(
    name="neuro_edge_drive",
    version="0.1.0",
    description="Deadline-constrained autonomy runtime for EV edge inference",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
    ],
    extras_require={
        "dl": ["torch>=2.0.0"],
        "dev": ["pytest>=7.4.0", "scipy>=1.11.0"],
    },
    entry_points={
        "console_scripts": [
            "ev-edge-drive=neuro_edge_drive.main:main",
        ]
    },
)
