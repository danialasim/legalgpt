"""
LegalGPT Setup Configuration
"""

from setuptools import setup, find_packages
import os

# Read the README file
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="legalgpt",
    version="1.0.0",
    author="Danial Asim",
    author_email="danialasimbashir@gmail.com",
    description="AI-Powered Legal Research Platform with Groq Integration",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/danialasim/legalgpt",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Legal Industry",
        "Intended Audience :: Education",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.9.0",
            "flake8>=6.1.0",
            "mypy>=1.5.0",
            "pre-commit>=3.4.0",
        ],
        "gpu": [
            "faiss-gpu>=1.7.4",
            "torch>=2.0.0+cu118",
        ],
        "api": [
            "fastapi>=0.104.0",
            "uvicorn>=0.24.0",
            "redis>=5.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "legalgpt-serve=frontend.launch_app:main",
            "legalgpt-groq=frontend.launch_groq_app:main",
            "legalgpt-evaluate=evaluation.evaluate_legalgpt:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.md", "*.txt", "*.yml", "*.yaml"],
        "frontend": ["*.py"],
        "src": ["**/*.py"],
    },
    project_urls={
        "Bug Reports": "https://github.com/danialasim/legalgpt/issues",
        "Documentation": "https://github.com/danialasim/legalgpt/tree/main/docs",
        "Source": "https://github.com/danialasim/legalgpt",
        "Evaluation": "https://github.com/danialasim/legalgpt/tree/main/evaluation",
    },
)
