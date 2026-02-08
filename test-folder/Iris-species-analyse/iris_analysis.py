"""
Iris Dataset - Comprehensive Data Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 70)
print("IRIS DATASET - COMPREHENSIVE ANALYSIS")
print("=" * 70)

print("\n[1] Loading Dataset...")

df = pd.read_csv('Iris.csv')  
print("✓ Dataset loaded successfully!")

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

print("\n" + "=" * 70)
print("[3] STATISTICAL SUMMARY")
print("=" * 70)

print("\nNumerical Variables Summary:")
print(df.describe())

print("\n\nDetailed Statistics for Each Numerical Column:")
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']:
    if col in df.columns:
        print(f"\n{col}:")
        print(f"  Mean: {df[col].mean():.2f}")
        print(f"  Median: {df[col].median():.2f}")
        print(f"  Std Dev: {df[col].std():.2f}")
        print(f"  Min: {df[col].min():.2f}")
        print(f"  Max: {df[col].max():.2f}")
        print(f"  Range: {df[col].max() - df[col].min():.2f}")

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

print("\nDuplicate Rows:")
duplicates = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")
if duplicates == 0:
    print("✓ No duplicate rows found!")
else:
    print(f"⚠ {duplicates} duplicate rows detected")

print("\n" + "=" * 70)
print("[5] SPECIES ANALYSIS")
print("=" * 70)

if 'Species' in df.columns:
    print("\nSpecies Distribution:")
    print(df['Species'].value_counts())
    print("\nPercentage Distribution:")
    print(df['Species'].value_counts(normalize=True) * 100)

print("\n" + "=" * 70)
print("[6] STATISTICS BY SPECIES")
print("=" * 70)

if 'Species' in df.columns:
    print("\nMean measurements by Species:")
    print(df.groupby('Species')[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].mean())

print("\n" + "=" * 70)
print("[7] GENERATING VISUALIZATIONS")
print("=" * 70)

# Visualization 1: Overview Dashboard
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: Species Distribution
if 'Species' in df.columns:
    species_counts = df['Species'].value_counts()
    axes[0, 0].bar(range(len(species_counts)), species_counts.values, color=['#FF6B6B', '#4ECDC4', '#95E1D3'])
    axes[0, 0].set_title('Species Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Species', fontsize=12)
    axes[0, 0].set_ylabel('Count', fontsize=12)
    axes[0, 0].set_xticks(range(len(species_counts)))
    axes[0, 0].set_xticklabels(species_counts.index, rotation=45, ha='right')
    for i, v in enumerate(species_counts.values):
        axes[0, 0].text(i, v + 1, str(v), ha='center', fontweight='bold')

# Plot 2: Sepal Length Distribution
if 'SepalLengthCm' in df.columns:
    axes[0, 1].hist(df['SepalLengthCm'], bins=20, color='#95E1D3', edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(df['SepalLengthCm'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["SepalLengthCm"].mean():.2f}')
    axes[0, 1].set_title('Sepal Length Distribution', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Sepal Length (cm)', fontsize=12)
    axes[0, 1].set_ylabel('Frequency', fontsize=12)
    axes[0, 1].legend()

# Plot 3: Petal Length Distribution
if 'PetalLengthCm' in df.columns:
    axes[1, 0].hist(df['PetalLengthCm'], bins=20, color='#FF6B6B', edgecolor='black', alpha=0.7)
    axes[1, 0].axvline(df['PetalLengthCm'].mean(), color='blue', linestyle='--', linewidth=2, label=f'Mean: {df["PetalLengthCm"].mean():.2f}')
    axes[1, 0].set_title('Petal Length Distribution', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Petal Length (cm)', fontsize=12)
    axes[1, 0].set_ylabel('Frequency', fontsize=12)
    axes[1, 0].legend()

# Plot 4: Sepal Length by Species
if 'Species' in df.columns and 'SepalLengthCm' in df.columns:
    df.boxplot(column='SepalLengthCm', by='Species', ax=axes[1, 1])
    axes[1, 1].set_title('Sepal Length by Species', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Species', fontsize=12)
    axes[1, 1].set_ylabel('Sepal Length (cm)', fontsize=12)
    plt.sca(axes[1, 1])
    plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.savefig('iris_overview.png', dpi=300, bbox_inches='tight')
print("\n✓ Overview visualization saved as 'iris_overview.png'")
plt.show()

# Visualization 2: Correlation Heatmap
print("\nGenerating correlation heatmap...")
numeric_cols = df.select_dtypes(include=[np.number]).columns

if len(numeric_cols) > 1:
    correlation_matrix = df[numeric_cols].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                fmt='.2f', square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Heatmap - Iris Dataset', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('iris_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ Correlation heatmap saved as 'iris_correlation_heatmap.png'")
    plt.show()

# Visualization 3: Scatter Plot Matrix
print("\nGenerating scatter plot matrix...")
if 'Species' in df.columns:
    measurements = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
    if all(col in df.columns for col in measurements):
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Sepal Length vs Sepal Width
        for species in df['Species'].unique():
            species_data = df[df['Species'] == species]
            axes[0, 0].scatter(species_data['SepalLengthCm'], species_data['SepalWidthCm'], 
                             label=species, alpha=0.6, s=50)
        axes[0, 0].set_xlabel('Sepal Length (cm)')
        axes[0, 0].set_ylabel('Sepal Width (cm)')
        axes[0, 0].set_title('Sepal Length vs Sepal Width')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # Petal Length vs Petal Width
        for species in df['Species'].unique():
            species_data = df[df['Species'] == species]
            axes[0, 1].scatter(species_data['PetalLengthCm'], species_data['PetalWidthCm'], 
                             label=species, alpha=0.6, s=50)
        axes[0, 1].set_xlabel('Petal Length (cm)')
        axes[0, 1].set_ylabel('Petal Width (cm)')
        axes[0, 1].set_title('Petal Length vs Petal Width')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # Sepal Length vs Petal Length
        for species in df['Species'].unique():
            species_data = df[df['Species'] == species]
            axes[1, 0].scatter(species_data['SepalLengthCm'], species_data['PetalLengthCm'], 
                             label=species, alpha=0.6, s=50)
        axes[1, 0].set_xlabel('Sepal Length (cm)')
        axes[1, 0].set_ylabel('Petal Length (cm)')
        axes[1, 0].set_title('Sepal Length vs Petal Length')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        
        # Sepal Width vs Petal Width
        for species in df['Species'].unique():
            species_data = df[df['Species'] == species]
            axes[1, 1].scatter(species_data['SepalWidthCm'], species_data['PetalWidthCm'], 
                             label=species, alpha=0.6, s=50)
        axes[1, 1].set_xlabel('Sepal Width (cm)')
        axes[1, 1].set_ylabel('Petal Width (cm)')
        axes[1, 1].set_title('Sepal Width vs Petal Width')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('iris_scatter_plots.png', dpi=300, bbox_inches='tight')
        print("✓ Scatter plots saved as 'iris_scatter_plots.png'")
        plt.show()

# Visualization 4: Box Plots by Species
print("\nGenerating box plots by species...")
if 'Species' in df.columns:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    df.boxplot(column='SepalLengthCm', by='Species', ax=axes[0, 0])
    axes[0, 0].set_title('Sepal Length by Species')
    axes[0, 0].set_ylabel('Sepal Length (cm)')
    
    df.boxplot(column='SepalWidthCm', by='Species', ax=axes[0, 1])
    axes[0, 1].set_title('Sepal Width by Species')
    axes[0, 1].set_ylabel('Sepal Width (cm)')
    
    df.boxplot(column='PetalLengthCm', by='Species', ax=axes[1, 0])
    axes[1, 0].set_title('Petal Length by Species')
    axes[1, 0].set_ylabel('Petal Length (cm)')
    
    df.boxplot(column='PetalWidthCm', by='Species', ax=axes[1, 1])
    axes[1, 1].set_title('Petal Width by Species')
    axes[1, 1].set_ylabel('Petal Width (cm)')
    
    for ax in axes.flat:
        plt.sca(ax)
        plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig('iris_boxplots_by_species.png', dpi=300, bbox_inches='tight')
    print("✓ Box plots saved as 'iris_boxplots_by_species.png'")
    plt.show()

print("\n" + "=" * 70)
print("[8] CORRELATION ANALYSIS")
print("=" * 70)

if len(numeric_cols) > 1:
    print("\nTop 10 Strongest Correlations:")
    corr_matrix = df[numeric_cols].corr()
    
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

print("\n" + "=" * 70)
print("[9] KEY INSIGHTS FROM THE DATA")
print("=" * 70)

print(f"\n🌸 DATASET SUMMARY:")
print(f"   • Total Flowers: {len(df)}")
if 'Species' in df.columns:
    print(f"   • Number of Species: {df['Species'].nunique()}")
    print(f"   • Species Names: {', '.join(df['Species'].unique())}")

if 'SepalLengthCm' in df.columns:
    print(f"\n📏 SEPAL LENGTH:")
    print(f"   • Average: {df['SepalLengthCm'].mean():.2f} cm")
    print(f"   • Range: {df['SepalLengthCm'].min():.2f} - {df['SepalLengthCm'].max():.2f} cm")

if 'PetalLengthCm' in df.columns:
    print(f"\n🌺 PETAL LENGTH:")
    print(f"   • Average: {df['PetalLengthCm'].mean():.2f} cm")
    print(f"   • Range: {df['PetalLengthCm'].min():.2f} - {df['PetalLengthCm'].max():.2f} cm")

if 'Species' in df.columns:
    print(f"\n🔍 SPECIES DISTRIBUTION:")
    for species in df['Species'].unique():
        count = (df['Species'] == species).sum()
        percentage = (count / len(df)) * 100
        print(f"   • {species}: {count} flowers ({percentage:.1f}%)")

print("\n" + "=" * 70)
print("[10] ANALYSIS COMPLETE")
print("=" * 70)
print("\n✓ All analyses completed successfully!")
print("✓ Visualizations have been saved in the current folder")
print("\nGenerated Files:")
print("  1. iris_overview.png - Main visualizations")
print("  2. iris_correlation_heatmap.png - Correlation analysis")
print("  3. iris_scatter_plots.png - Scatter plot matrix")
print("  4. iris_boxplots_by_species.png - Box plots comparison")
print("\n" + "=" * 70)
print("Thank you for using the Iris Analysis Script!")
print("=" * 70)
