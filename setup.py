from setuptools import setup, find_packages

setup(
    name='ae-precursor-pipeline',
    version='1.0.0',
    author='Shubham Nehate',
    description='AE precursor detection pipeline for mechanical failure in rock deformation experiments',
    packages=find_packages(),
    install_requires=[
        'numpy>=1.24',
        'scipy>=1.10',
        'pandas>=2.0',
        'matplotlib>=3.7',
        'streamlit>=1.32',
        'openpyxl>=3.1',
    ],
    python_requires='>=3.9',
)
