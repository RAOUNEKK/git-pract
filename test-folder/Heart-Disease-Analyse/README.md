# Heart Disease Dataset - Data Analysis

## Dataset Overview

* **Source:** Kaggle / UCI Machine Learning Repository
* **Size:** 270 rows and 14 columns
* **Content:** Patient medical data for heart disease prediction
* **Dataset Type:** Structured Tabular Data (CSV format)

---

## 1. What is the type of the Dataset?

This is a **structured tabular dataset** in CSV format containing medical records from 270 patients. It's organized in rows (patients) and columns (health measurements).

---

## 2. What is the type of Data in it?

The dataset contains **quantitative (numerical)** and **qualitative (categorical)** data:

### Variable Classification

| Column Name              | Statistical Type | Data Type    | Level of Measurement |
|--------------------------|------------------|--------------|---------------------|
| Age                      | Quantitative     | Continuous   | Ratio               |
| Sex                      | Qualitative      | Binary       | Nominal             |
| Chest pain type          | Qualitative      | Categorical  | Ordinal             |
| BP                       | Quantitative     | Continuous   | Ratio               |
| Cholesterol              | Quantitative     | Continuous   | Ratio               |
| FBS over 120             | Qualitative      | Binary       | Nominal             |
| EKG results              | Qualitative      | Categorical  | Ordinal             |
| Max HR                   | Quantitative     | Continuous   | Ratio               |
| Exercise angina          | Qualitative      | Binary       | Nominal             |
| ST depression            | Quantitative     | Continuous   | Ratio               |
| Slope of ST              | Qualitative      | Categorical  | Ordinal             |
| Number of vessels fluro  | Quantitative     | Discrete     | Ratio               |
| Thallium                 | Qualitative      | Categorical  | Ordinal             |
| Heart Disease            | Qualitative      | Binary       | Nominal             |

**Data Type Definitions:**
- **Continuous:** Can take any value within a range (Age, BP, Cholesterol, Max HR, ST depression)
- **Discrete:** Whole number counts (Number of vessels: 0, 1, 2, or 3)
- **Binary:** Only two possible values (Sex: 0/1, FBS over 120: 0/1, Exercise angina: 0/1, Heart Disease: Presence/Absence)
- **Categorical:** Limited set of categories with order (Chest pain type: 1-4, EKG results: 0-2, etc.)

**Justification:**
- **Nominal:** Categories with no order (Sex, Heart Disease)
- **Ordinal:** Categories with meaningful order (Chest pain type, EKG results)
- **Ratio:** Numerical measurements with true zero (Age, BP, Cholesterol)

---

## 3. Appropriate Mathematical Operations and Statistical Methods

### For Quantitative Variables:
- **Mean, Median, Mode** - To find typical values
- **Standard Deviation, Range** - To measure spread/variation
- **Histograms, Box plots** - To visualize distributions and outliers
- **Correlation** - To find relationships between variables

### For Qualitative Variables:
- **Frequency counts and percentages** - To see category distributions
- **Bar charts, Pie charts** - To visualize categories
- **Cross-tabulation** - To compare categories

### Why These Methods?
- The dataset has both numerical and categorical data, so we need different methods for each type
- Medical data needs measures of central tendency (what's normal) and spread (variation)
- Visualizations help identify patterns and outliers
- Correlations help identify which factors relate to heart disease

---

## Analysis Performed

The code demonstrates:
- Loading data with pandas
- Viewing first 10 rows and dataset size
- Statistical summaries (mean, median, std dev)
- Data quality checks (missing values, duplicates)
- Visualizations: bar charts, histograms, pie charts, box plots, correlation heatmap

---

## Libraries Used

- **pandas** - Data manipulation
- **numpy** - Numerical calculations
- **matplotlib** - Charts and graphs
- **seaborn** - Statistical visualizations
