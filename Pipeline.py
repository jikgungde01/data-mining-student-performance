# ============================================================
# DATA MINING - STUDENT PERFORMANCE DATASET
# FASE UTS: IMPORT, EDA, FEATURE ENGINEERING, PREPROCESSING
# NIM: 2313231030 | I Dewa Agung Gede Kartika Jagaddhita
# ============================================================
 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
 
# Load Dataset
df = pd.read_csv('StudentsPerformance.csv')
print('=== 5 Data Awal ==='); print(df.head())
print('\n=== Info Dataset ==='); print(df.info())
print('\n=== Statistik Deskriptif ==='); print(df.describe())
 
# Feature Engineering
df['avg_score'] = (df['math score'] + df['reading score'] + df['writing score']) / 3
df['label_lulus'] = df['avg_score'].apply(
    lambda x: 'Lulus' if x >= 60 else 'Tidak Lulus')
print('\n=== Distribusi Label ==='); print(df['label_lulus'].value_counts())
 
# Visualisasi 1: Histogram
plt.figure()
df['avg_score'].hist(bins=20, color='steelblue', edgecolor='white')
plt.title('Distribusi Average Score')
plt.xlabel('Nilai'); plt.ylabel('Jumlah')
plt.savefig('avg_score_hist.png', dpi=150); plt.show()
 
# Visualisasi 2: Heatmap Korelasi
plt.figure(figsize=(8, 6))
corr = df[['math score','reading score','writing score','avg_score']].corr()
sns.heatmap(corr, annot=True, cmap='Blues', fmt='.2f')
plt.title('Heatmap Korelasi Fitur Numerik')
plt.savefig('heatmap_korelasi.png', dpi=150); plt.show()
 
# Preprocessing: One-Hot Encoding
df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop('label_lulus_Lulus', axis=1)
y = df_encoded['label_lulus_Lulus']
 
# Normalisasi Min-Max
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
 
# SMOTE — Penyeimbangan Kelas
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
print('\n=== Distribusi Setelah SMOTE ===',
      pd.Series(y_resampled).value_counts())
 
# Split Data 80:20
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42)
print('Train:', X_train.shape)  # (1299, 16)
print('Test :', X_test.shape)   # (325, 16)
