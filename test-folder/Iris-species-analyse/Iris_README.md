# Iris Dataset - Data Analysis

## Dataset Overview

* **Source:** UCI Machine Learning Repository (Famous Iris flower dataset)
* **Size:** 150 rows and 6 columns
* **Content:** Measurements of iris flowers from three different species
* **Dataset Type:** Structured Tabular Data (CSV/SQLite format)

---

## 1. What is the type of the Dataset?

This is a **structured tabular dataset** available in CSV and SQLite database formats. It contains measurements of 150 iris flowers, organized in rows (individual flowers) and columns (measurements and species).

---

## 2. What is the type of Data in it?

The dataset contains **quantitative (numerical)** measurements and **qualitative (categorical)** species classification:

### Variable Classification

| Column Name      | Statistical Type | Data Type    | Level of Measurement |
|------------------|------------------|--------------|---------------------|
| Id               | Quantitative     | Discrete     | Nominal             |
| SepalLengthCm    | Quantitative     | Continuous   | Ratio               |
| SepalWidthCm     | Quantitative     | Continuous   | Ratio               |
| PetalLengthCm    | Quantitative     | Continuous   | Ratio               |
| PetalWidthCm     | Quantitative     | Continuous   | Ratio               |
| Species          | Qualitative      | Categorical  | Nominal             |

### Column Descriptions

**Quantitative Variables (Numerical measurements):**
- **Id:** Unique identifier for each flower (1-150)
- **SepalLengthCm:** Length of the sepal in centimeters
- **SepalWidthCm:** Width of the sepal in centimeters
- **PetalLengthCm:** Length of the petal in centimeters
- **PetalWidthCm:** Width of the petal in centimeters

**Qualitative Variables (Categories):**
- **Species:** Species name (Iris-setosa, Iris-versicolor, Iris-virginica) - *Nominal*

### Classification Justification

**Nominal Variable (Species):** Represents distinct categories with no inherent order. The three species are different classifications without ranking.

**Nominal Variable (Id):** Although numeric, Id is just a label for identification, not a meaningful measurement.

**Ratio Variables (Sepal/Petal measurements):** These are continuous measurements with a true zero point. A length of 0 cm means no length, and meaningful ratios can be calculated (e.g., 5 cm is twice 2.5 cm).

---

## 3. Appropriate Mathematical Operations and Statistical Methods

### For Quantitative Variables:
- **Mean, Median, Mode** - To find typical sepal and petal sizes
- **Standard Deviation, Range** - To measure variation in flower measurements
- **Histograms, Box plots** - To visualize distributions and identify outliers
- **Correlation** - To find relationships between measurements (e.g., sepal length vs petal length)

### For Qualitative Variables:
- **Frequency counts and percentages** - To see distribution of species
- **Bar charts, Pie charts** - To visualize species distribution

### Comparing Species:
- **Grouped statistics** - Compare mean sepal/petal sizes across species
- **Grouped box plots** - Compare distributions by species
- **Scatter plots with colors** - Visualize measurements colored by species

### Why These Methods?
- The dataset has both numerical measurements and categorical species data
- Plant measurements need measures of central tendency (typical size) and spread (variation)
- Comparing the three species helps identify distinguishing features
- Visualizations help see patterns that separate the species

---

## Analysis Performed

The code demonstrates:
- Loading data with pandas
- Viewing first 10 rows and dataset size
- Statistical summaries by species (mean, median, std dev)
- Data quality checks (missing values, duplicates)
- Visualizations: histograms, box plots, scatter plots, correlation heatmap
- Species comparison analysis

---

## Libraries Used

- **pandas** - Data manipulation
- **numpy** - Numerical calculations
- **matplotlib** - Charts and graphs
- **seaborn** - Statistical visualizations
