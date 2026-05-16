# \# Name: Mendoza, Jed Zachary  

# \# Course \& Section: BSECE-1A  

# \# Topic ID: ENV-03 – Diurnal Ozone Cycles

# 

# \---

# 

# \# Automated Diurnal Ozone Cycle Analytics and Hierarchical Air Quality Clustering Using Python-Based Environmental Data Pipelines

# 

# \## Project Description

# 

# This project implements a Python-based environmental engineering analytics pipeline for analyzing diurnal ozone cycles and atmospheric pollution behavior using hourly air quality telemetry datasets. The system processes environmental telemetry data to evaluate atmospheric variability, identify pollutant relationships, perform hierarchical clustering analysis, and generate statistical and graphical engineering outputs.

# 

# The proposed analytics pipeline automates:

# 

# \- Raw environmental telemetry ingestion

# \- Dataset preprocessing and cleaning

# \- Statistical computation and analysis

# \- Correlation mapping

# \- Agglomerative hierarchical clustering

# \- Comparative atmospheric analysis

# \- Static scientific visualizations

# \- Animated environmental telemetry visualizations

# \- Outlier detection using Z-score analysis

# 

# \---

# 

# \# Dataset

# 

# Hourly Air Quality Telemetry Dataset  

# Source: Kaggle

# 

# \---

# 

# \# Features

# 

# \- Automated data cleaning

# \- Duplicate and null-value removal

# \- Feature engineering

# \- Ozone proxy computation

# \- NumPy statistical analytics

# \- Correlation heatmap analysis

# \- Agglomerative hierarchical clustering

# \- Comparative atmospheric analysis

# \- Static visualizations

# \- Animated telemetry visualizations

# \- Outlier detection using Z-score analysis

# \- Environmental filtering logic for dataset uniqueness

# 

# \---

# 

# \# Unique Filter Logic

# 

# To ensure mathematical uniqueness of the environmental telemetry dataset, the analytics pipeline applied the following filtering condition:

# 

# ```python

# df = df\[

# &#x20;   (df\['humidity\_percent'] > 55) \&

# &#x20;   (df\['wind\_speed\_kmph'] > 10)

# ]

