import pandas as pd
import numpy as np
import os
from datetime import timedelta

# ==========================================
# 1. DATA LOADING AND CLEANING
# ==========================================
file_path = 'Sendy_Train.csv'

if os.path.exists(file_path):
    df = pd.read_csv(file_path)
else:
    print("⚠️ 'Sendy_Train.csv' not found. Generating a synthetic dataset reflecting Zindi logistics data...\n")
    np.random.seed(42)
    n = 15000
    
    # Generate realistic base datetimes
    base_times = pd.to_datetime('2026-04-01 08:00:00') + pd.to_timedelta(np.random.randint(0, 30*24*60, n), unit='m')
    
    df = pd.DataFrame({
        'Order_No': [f'Order_{i}' for i in range(n)],
        'Personal_or_Business': np.random.choice(['Personal', 'Business'], n, p=[0.2, 0.8]),
        'Platform_Type': np.random.choice([1, 2, 3, 4], n, p=[0.1, 0.05, 0.8, 0.05]),
        'Distance_KM': np.random.gamma(shape=2.5, scale=3.0, size=n).clip(1, 40),
        'Pickup_Time': base_times
    })
    
    # Synthetic target logic: Time = baseline + (distance * pace) + traffic_delay + random_noise
    # Traffic delay spikes during rush hour (16:00 - 18:00)
    hours = df['Pickup_Time'].dt.hour
    rush_hour_penalty = np.where((hours >= 16) & (hours <= 18), 1200, 0)
    business_efficiency = np.where(df['Personal_or_Business'] == 'Business', -300, 0)
    
    # Target variable: Time from Pickup to Arrival (in seconds)
    df['Time_from_Pickup_to_Arrival'] = (
        600 + # Base prep time
        (df['Distance_KM'] * 150) + # 150 seconds per km
        rush_hour_penalty + 
        business_efficiency + 
        np.random.normal(0, 300, n)
    ).clip(300, 10000).astype(int)

print("--- ADVANCED ANALYTICAL PIPELINE START ---\n")

# ==========================================
# TECHNIQUE 1: Time-Based Patterns 
# ==========================================
print("1. TIME-BASED PATTERNS: Hour of Day Analysis")
# Extract temporal features to understand traffic/demand cycles
df['Pickup_Hour'] = df['Pickup_Time'].dt.hour
df['Is_Rush_Hour'] = df['Pickup_Hour'].isin([7, 8, 16, 17, 18]).astype(int)

time_analysis = df.groupby('Pickup_Hour')['Time_from_Pickup_to_Arrival'].agg(['mean', 'count']).astype(int)
print(time_analysis.loc[14:19]) # Show subset around evening rush hour
print("-" * 60)

# ==========================================
# TECHNIQUE 2: Ratio & Derived Metrics
# ==========================================
print("2. DERIVED METRICS: Operational Speed (KM/H)")
# Raw time hides efficiency. We derive actual speed to normalize distance.
# Speed = Distance / (Time in Hours)
df['Time_in_Hours'] = df['Time_from_Pickup_to_Arrival'] / 3600
df['Speed_KMH'] = (df['Distance_KM'] / df['Time_in_Hours']).round(2)

print(df[['Distance_KM', 'Time_from_Pickup_to_Arrival', 'Speed_KMH']].head(5))
print("-" * 60)

# ==========================================
# TECHNIQUE 3: Multi-dimensional Cross-Tabulation
# ==========================================
print("3. CROSS-TABULATION: Client Type vs Platform vs Speed")
# How does average speed vary by client type and platform architecture?
crosstab_speed = pd.crosstab(
    index=df['Personal_or_Business'], 
    columns=df['Platform_Type'], 
    values=df['Speed_KMH'], 
    aggfunc='mean'
).round(1).fillna('N/A')
print(crosstab_speed)
print("-" * 60)

# ==========================================
# TECHNIQUE 4: Cohort Analysis
# ==========================================
print("4. COHORT ANALYSIS: Distance Segmentation")
# Segmenting trips to see if short trips suffer disproportionately from fixed delays
df['Route_Type'] = pd.cut(
    df['Distance_KM'], 
    bins=[0, 3, 10, 20, 50], 
    labels=['Sprint (0-3km)', 'Short (3-10km)', 'Medium (10-20km)', 'Long-Haul (20+km)']
)
cohort_analysis = df.groupby('Route_Type', observed=True).agg(
    Avg_Time_Sec=('Time_from_Pickup_to_Arrival', 'mean'),
    Avg_Speed_KMH=('Speed_KMH', 'mean'),
    Order_Volume=('Order_No', 'count')
).round(1)
print(cohort_analysis)
print("-" * 60)

# ==========================================
# TECHNIQUE 5: Percentiles & Outlier Investigation
# ==========================================
print("5. PERCENTILES & OUTLIERS: The 'Long Tail' of Delays")
# Means are easily skewed by nightmare traffic jams. Percentiles reveal true reliability.
percentiles = df.groupby('Route_Type', observed=True)['Time_from_Pickup_to_Arrival'].quantile([0.5, 0.75, 0.9, 0.99]).unstack().astype(int)
percentiles.columns =['Median', '75th Pct', '90th Pct', '99th Pct (Outliers)']
print(percentiles)

# Outlier characteristic check
sprint_extreme = df[(df['Route_Type'] == 'Sprint (0-3km)') & (df['Time_from_Pickup_to_Arrival'] > percentiles.loc['Sprint (0-3km)', '99th Pct (Outliers)'])]
print(f"\nInvestigation: 99th Percentile 'Sprint' orders average a speed of just {sprint_extreme['Speed_KMH'].mean():.1f} km/h.")

print("\n--- PIPELINE COMPLETE ---")