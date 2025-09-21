# Let's start by creating a comprehensive NBA predictive model framework
# First, I'll set up the necessary imports and create sample data structures

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Create sample NBA team statistics data based on the real 2024-25 season data
nba_teams_data = {
    'Team': ['Oklahoma City', 'Cleveland', 'Boston', 'Houston', 'New York', 'Denver', 
             'Indiana', 'LA Clippers', 'LA Lakers', 'Minnesota', 'Golden State', 
             'Memphis', 'Milwaukee', 'Detroit', 'Orlando', 'Atlanta'],
    'WIN_PCT': [0.829, 0.78, 0.744, 0.634, 0.622, 0.61, 0.61, 0.61, 0.61, 0.598, 
                0.585, 0.585, 0.585, 0.537, 0.5, 0.488],
    'W': [68, 64, 61, 52, 51, 50, 50, 50, 50, 49, 48, 48, 48, 44, 41, 40],
    'L': [14, 18, 21, 30, 31, 32, 32, 32, 32, 33, 34, 34, 34, 38, 41, 42],
    'PACE': [100, 99.8, 95.7, 98.7, 96.7, 99.8, 99.9, 97.4, 97.6, 97.3, 
             98.7, 103.1, 99.3, 99.8, 96.1, 102.6],
    'OFF_EFF': [120.4, 121.8, 120.6, 115.3, 118.5, 119.9, 116.5, 115.1, 115.9, 116.6,
                115.0, 117.9, 115.9, 115.0, 109.4, 114.6],
    'DEF_EFF': [107.5, 112.2, 111.2, 110.7, 114.3, 116.1, 114.3, 110.3, 114.7, 111.5,
                111.7, 113.2, 113.5, 113.1, 109.5, 115.7],
    'NET_RTG': [12.9, 9.6, 9.4, 4.6, 4.2, 3.8, 2.2, 4.8, 1.2, 5.1, 3.3, 4.7, 2.4, 1.9, -0.1, -1.1]
}

# Create sample injury data structure
injury_impact_data = {
    'Team': ['Oklahoma City', 'Cleveland', 'Boston', 'Houston', 'New York', 'Denver'],
    'Key_Player_Games_Missed': [5, 12, 8, 15, 20, 10],
    'Star_Player_Available': [1, 1, 1, 0.8, 0.7, 0.9],  # Availability rate
    'Injury_Severity_Score': [2, 4, 3, 6, 8, 4],  # 1-10 scale
    'Days_Since_Return': [10, 5, 15, 0, 3, 7]
}

# Historical playoff matchup data structure
historical_matchups = {
    'Team_A': ['Boston', 'Lakers', 'Golden State', 'Miami', 'San Antonio', 'Cleveland'],
    'Team_B': ['Lakers', 'Boston', 'Cleveland', 'San Antonio', 'Miami', 'Golden State'],
    'Historical_Win_Rate': [0.52, 0.48, 0.65, 0.45, 0.58, 0.35],
    'Head_to_Head_Last_5': [3, 2, 4, 1, 3, 2],
    'Playoff_Experience': [0.9, 0.85, 0.8, 0.75, 0.88, 0.6],
    'Home_Court_Advantage': [0.65, 0.68, 0.62, 0.70, 0.63, 0.58]
}

# Create DataFrames
teams_df = pd.DataFrame(nba_teams_data)
injury_df = pd.DataFrame(injury_impact_data)
matchup_df = pd.DataFrame(historical_matchups)

print("NBA Team Statistics (2024-25 Season)")
print("="*50)
print(teams_df)
print("\nInjury Impact Data")
print("="*30)
print(injury_df)
print("\nHistorical Matchup Data")
print("="*30)
print(matchup_df)