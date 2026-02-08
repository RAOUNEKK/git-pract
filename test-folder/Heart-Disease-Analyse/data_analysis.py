"""
Heart Disease Dataset ; Comprehensive Data Analysis

"""

# IMPORT LIBRARIES (MUST BE FIRST!)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 70)
print("HEART DISEASE DATASET - COMPREHENSIVE ANALYSIS")
print("=" * 70)

# 1. LOAD THE DATASET

print("\n[1] Loading Dataset...")



df = pd.read_csv('Heart_Disease_Prediction.csv')  

print("✓ Dataset loaded successfully!")


# 2. BASIC INFORMATION

print("\n" + "=" * 70)
print("[2] BASIC DATASET INFORMATION")
print("=" * 70)

print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\nColumn Names and Data Types:")
print(df.dtypes)

print("\n\nFirst 10 Rows:")
print(df.head(10))

print("\n\nLast 5 Rows:")
print(df.tail())

print("\n\nDataset Information:")
print(df.info())


# 3. STATISTICAL SUMMARY

print("\n" + "=" * 70)
print("[3] STATISTICAL SUMMARY")
print("=" * 70)

print("\nNumerical Variables Summary:")
print(df.describe())

print("\n\nDetailed Statistics for Each Numerical Column:")
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    print(f"\n{col}:")
    print(f"  Mean: {df[col].mean():.2f}")
    print(f"  Median: {df[col].median():.2f}")
    print(f"  Std Dev: {df[col].std():.2f}")
    print(f"  Min: {df[col].min():.2f}")
    print(f"  Max: {df[col].max():.2f}")
    print(f"  Range: {df[col].max() - df[col].min():.2f}")

# 4. DATA QUALITY CHECK

print("\n" + "=" * 70)
print("[4] DATA QUALITY ANALYSIS")
print("=" * 70)

print("\nMissing Values Count:")
missing_values = df.isnull().sum()
print(missing_values)

if missing_values.sum() == 0:
    print("\n✓ No missing values detected! Dataset is complete.")
else:
    print(f"\n⚠ Total missing values: {missing_values.sum()}")
    print(f"Percentage of missing data: {(missing_values.sum() / (df.shape[0] * df.shape[1]) * 100):.2f}%")

print("\nDuplicate Rows:")
duplicates = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")
if duplicates == 0:
    print("✓ No duplicate rows found!")
else:
    print(f"⚠ {duplicates} duplicate rows detected")


# 5. TARGET VARIABLE ANALYSIS

print("\n" + "=" * 70)
print("[5] TARGET VARIABLE ANALYSIS (Heart Disease)")
print("=" * 70)

target_col = 'Heart Disease'
if target_col in df.columns:
    print(f"\nTarget Variable: {target_col}")
    print("\nDistribution:")
    print(df[target_col].value_counts())
    print("\nPercentage Distribution:")
    value_counts_pct = df[target_col].value_counts(normalize=True) * 100
    print(value_counts_pct)
    
    # Check if dataset is balanced
    balance_ratio = value_counts_pct.min() / value_counts_pct.max()
    if balance_ratio > 0.4:
        print(f"\n✓ Dataset is relatively balanced (ratio: {balance_ratio:.2f})")
    else:
        print(f"\n⚠ Dataset is imbalanced (ratio: {balance_ratio:.2f})")


# 6. CATEGORICAL VARIABLES ANALYSIS

print("\n" + "=" * 70)
print("[6] CATEGORICAL VARIABLES ANALYSIS")
print("=" * 70)

categorical_cols = ['Sex', 'Chest pain type', 'FBS over 120', 'EKG results', 
                   'Exercise angina', 'Slope of ST', 'Thallium']

for col in categorical_cols:
    if col in df.columns:
        print(f"\n{col}:")
        print(df[col].value_counts())
        print(f"Unique values: {df[col].nunique()}")

# 7. VISUALIZATIONS

print("\n" + "=" * 70)
print("[7] GENERATING VISUALIZATIONS")
print("=" * 70)

# Visualization 1: Overview Dashboard (2x2 grid)
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: Target Variable Distribution
if target_col in df.columns:
    value_counts = df[target_col].value_counts()
    axes[0, 0].bar(value_counts.index, value_counts.values, color=['#FF6B6B', '#4ECDC4'])
    axes[0, 0].set_title('Heart Disease Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Heart Disease', fontsize=12)
    axes[0, 0].set_ylabel('Count', fontsize=12)
    axes[0, 0].set_xticks([0, 1])
    axes[0, 0].set_xticklabels(['Absence', 'Presence'])
    for i, v in enumerate(value_counts.values):
        axes[0, 0].text(i, v + 2, str(v), ha='center', fontweight='bold')

# Plot 2: Age Distribution
if 'Age' in df.columns:
    axes[0, 1].hist(df['Age'], bins=20, color='#95E1D3', edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(df['Age'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["Age"].mean():.1f}')
    axes[0, 1].axvline(df['Age'].median(), color='blue', linestyle='--', linewidth=2, label=f'Median: {df["Age"].median():.1f}')
    axes[0, 1].set_title('Age Distribution', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Age (years)', fontsize=12)
    axes[0, 1].set_ylabel('Frequency', fontsize=12)
    axes[0, 1].legend()

# Plot 3: Gender Distribution
if 'Sex' in df.columns:
    sex_counts = df['Sex'].value_counts()
    colors = ['#3498DB', '#E74C3C']
    labels = ['Male' if idx == 1 else 'Female' for idx in sex_counts.index]
    axes[1, 0].pie(sex_counts.values, labels=labels, autopct='%1.1f%%', 
                   colors=colors, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    axes[1, 0].set_title('Gender Distribution', fontsize=14, fontweight='bold')

# Plot 4: Chest Pain Type Distribution
if 'Chest pain type' in df.columns:
    cp_counts = df['Chest pain type'].value_counts().sort_index()
    axes[1, 1].bar(cp_counts.index, cp_counts.values, color='#F39C12', edgecolor='black', alpha=0.7)
    axes[1, 1].set_title('Chest Pain Type Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Chest Pain Type', fontsize=12)
    axes[1, 1].set_ylabel('Count', fontsize=12)
    for i, v in enumerate(cp_counts.values):
        axes[1, 1].text(cp_counts.index[i], v + 2, str(v), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('heart_disease_overview.png', dpi=300, bbox_inches='tight')
print("\n✓ Overview visualization saved as 'heart_disease_overview.png'")
plt.show()

# Visualization 2: Correlation Heatmap
print("\nGenerating correlation heatmap...")
numeric_cols = df.select_dtypes(include=[np.number]).columns

if len(numeric_cols) > 1:
    correlation_matrix = df[numeric_cols].corr()
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                fmt='.2f', square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Heatmap - Heart Disease Dataset', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ Correlation heatmap saved as 'correlation_heatmap.png'")
    plt.show()

# Visualization 3: Box plots for numerical variables
print("\nGenerating box plots for outlier detection...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()

numerical_features = ['Age', 'BP', 'Cholesterol', 'Max HR', 'ST depression']
for idx, col in enumerate(numerical_features):
    if col in df.columns:
        axes[idx].boxplot(df[col].dropna(), vert=True, patch_artist=True,
                         boxprops=dict(facecolor='lightblue', alpha=0.7),
                         medianprops=dict(color='red', linewidth=2))
        axes[idx].set_title(f'{col} Distribution', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel(col, fontsize=10)
        axes[idx].grid(axis='y', alpha=0.3)

# Remove empty subplot
if len(numerical_features) < 6:
    fig.delaxes(axes[5])

plt.tight_layout()
plt.savefig('boxplots_outlier_detection.png', dpi=300, bbox_inches='tight')
print("✓ Box plots saved as 'boxplots_outlier_detection.png'")
plt.show()

# Visualization 4: Heart Disease by Gender
print("\nGenerating comparative analysis plots...")
if 'Sex' in df.columns and target_col in df.columns:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Stacked bar chart
    cross_tab = pd.crosstab(df['Sex'], df[target_col])
    cross_tab.index = ['Female', 'Male']
    cross_tab.plot(kind='bar', stacked=True, ax=axes[0], color=['#4ECDC4', '#FF6B6B'])
    axes[0].set_title('Heart Disease by Gender (Stacked)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Gender', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].legend(title='Heart Disease', labels=['Absence', 'Presence'])
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
    
    # Grouped bar chart
    cross_tab.plot(kind='bar', ax=axes[1], color=['#4ECDC4', '#FF6B6B'])
    axes[1].set_title('Heart Disease by Gender (Grouped)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Gender', fontsize=12)
    axes[1].set_ylabel('Count', fontsize=12)
    axes[1].legend(title='Heart Disease', labels=['Absence', 'Presence'])
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
    
    plt.tight_layout()
    plt.savefig('heart_disease_by_gender.png', dpi=300, bbox_inches='tight')
    print("✓ Gender analysis saved as 'heart_disease_by_gender.png'")
    plt.show()

# 8. CORRELATION ANALYSIS

print("\n" + "=" * 70)
print("[8] CORRELATION ANALYSIS")
print("=" * 70)

if len(numeric_cols) > 1:
    print("\nTop 10 Strongest Correlations:")
    corr_matrix = df[numeric_cols].corr()
    
    # Get upper triangle of correlation matrix
    corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_pairs.append({
                'Variable 1': corr_matrix.columns[i],
                'Variable 2': corr_matrix.columns[j],
                'Correlation': corr_matrix.iloc[i, j]
            })
    
    corr_df = pd.DataFrame(corr_pairs)
    corr_df['Abs_Correlation'] = corr_df['Correlation'].abs()
    corr_df = corr_df.sort_values('Abs_Correlation', ascending=False).head(10)
    
    print(corr_df[['Variable 1', 'Variable 2', 'Correlation']].to_string(index=False))

# 9. KEY INSIGHTS

print("\n" + "=" * 70)
print("[9] KEY INSIGHTS FROM THE DATA")
print("=" * 70)

if 'Age' in df.columns:
    print(f"\n📊 AGE STATISTICS:")
    print(f"   • Average Age: {df['Age'].mean():.1f} years")
    print(f"   • Age Range: {df['Age'].min():.0f} - {df['Age'].max():.0f} years")
    print(f"   • Median Age: {df['Age'].median():.1f} years")
    print(f"   • Age Std Dev: {df['Age'].std():.1f} years")

if 'Sex' in df.columns:
    male_count = df['Sex'].sum()
    male_percentage = (male_count / len(df)) * 100
    print(f"\n👥 GENDER DISTRIBUTION:")
    print(f"   • Male Patients: {male_count} ({male_percentage:.1f}%)")
    print(f"   • Female Patients: {len(df) - male_count} ({100 - male_percentage:.1f}%)")

if target_col in df.columns:
    disease_count = (df[target_col] == 'Presence').sum()
    disease_percentage = (disease_count / len(df)) * 100
    print(f"\n❤️ HEART DISEASE PREVALENCE:")
    print(f"   • Patients with Heart Disease: {disease_count} ({disease_percentage:.1f}%)")
    print(f"   • Healthy Patients: {len(df) - disease_count} ({100 - disease_percentage:.1f}%)")

if 'BP' in df.columns:
    print(f"\n🩺 BLOOD PRESSURE STATISTICS:")
    print(f"   • Average BP: {df['BP'].mean():.1f} mm Hg")
    print(f"   • BP Range: {df['BP'].min():.0f} - {df['BP'].max():.0f} mm Hg")
    high_bp_count = (df['BP'] > 140).sum()
    print(f"   • Patients with High BP (>140): {high_bp_count} ({(high_bp_count/len(df)*100):.1f}%)")

if 'Cholesterol' in df.columns:
    print(f"\n🧪 CHOLESTEROL STATISTICS:")
    print(f"   • Average Cholesterol: {df['Cholesterol'].mean():.1f} mg/dl")
    print(f"   • Cholesterol Range: {df['Cholesterol'].min():.0f} - {df['Cholesterol'].max():.0f} mg/dl")
    high_chol_count = (df['Cholesterol'] > 240).sum()
    print(f"   • Patients with High Cholesterol (>240): {high_chol_count} ({(high_chol_count/len(df)*100):.1f}%)")


# 10. CONCLUSION

print("\n" + "=" * 70)
print("[10] ANALYSIS COMPLETE")
print("=" * 70)
print("\n✓ All analyses completed successfully!")
print("✓ Visualizations have been saved in the current folder")
print("\nGenerated Files:")
print("  1. heart_disease_overview.png - Main visualizations (4 plots)")
print("  2. correlation_heatmap.png - Correlation analysis")
print("  3. boxplots_outlier_detection.png - Box plots for outlier detection")
print("  4. heart_disease_by_gender.png - Comparative gender analysis")
print("\n" + "=" * 70)
print("Thank you for using the Heart Disease Analysis Script!")
print("=" * 70)
