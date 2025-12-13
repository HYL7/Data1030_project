# Data 1030 Final Project

## Environment

This project is developed using **Python 3.12.10** with the following package versions:

- pandas: 2.2.3  
- numpy: 2.2.5  
- scikit-learn: 1.6.1  
- matplotlib: 3.10.1  
- joblib: 1.5.2  

## Repository Structure

The repository contains the following folders:

├── data/
│ ├── raw/
│ └── processed/
├── figures/
├── results/
├── report/
└── src/


### data/
Contains datasets used in the project:  
- `raw/`: original/raw datasets  
- `processed/`: preprocessed datasets ready for modeling  

### figures/
Contains all figures generated in the project.  

### results/
Contains models built using four algorithms.  
**Note:** The Random Forest model file is too large to include here. It can be downloaded from:  
[Random Forest model](https://drive.google.com/file/d/1zjJKo6q-jd51ESHy0g1-1bIOwi1M1lku/view?usp=drive_link)  

### report/
Contains the project report in PDF format.  

### src/
Contains all code used in the project. Structure:

- `EDA and preprocessing/`: Exploratory Data Analysis and preprocessing scripts  
- `results_agg/`: Scripts for aggregated results like baseline accuracy calculations  
- `train_linear/`, `train_elasticnet/`, `train_RF/`, `train_XGboost/`: Scripts to train each model  
- `helper_function/`: Contains helper functions used during training (see docstrings for usage)
