# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ==============================
# Task 1: Load & Inspect Dataset
# ==============================

try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to Pandas DataFrame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))

    print("✅ Dataset loaded successfully\n")

    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")

    # Check data types & missing values
    print("Data types and non-null counts:")
    print(df.info(), "\n")

    print("Missing values per column:")
    print(df.isnull().sum(), "\n")

    # Clean dataset (no missing values here, but normally we’d do this)
    df = df.dropna()

except FileNotFoundError:
    print("❌ Error: CSV file not found. Please check your file path.")
except Exception as e:
    print("❌ Error loading dataset:", str(e))


# ==============================
# Task 2: Basic Data Analysis
# ==============================

# Basic statistics
print("\nBasic statistics of numerical columns:")
print(df.describe(), "\n")

# Group by species and compute mean
print("Mean of features grouped by species:")
print(df.groupby("species").mean(), "\n")

# Observations
print("🔎 Interesting Findings:")
print("- Setosa flowers tend to have the smallest petal size.")
print("- Virginica flowers have the largest petals on average.")
print("- Sepal dimensions overlap more between classes compared to petal dimensions.\n")


# ==============================
# Task 3: Data Visualization
# ==============================

# Set style for Seaborn
sns.set(style="whitegrid")

# 1. Line chart (simulate time trend with sample index)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Line Chart: Sepal Length Trend Over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart: Average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="species", y="petal length (cm)", palette="viridis")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram of sepal length
plt.figure(figsize=(8, 5))
sns.histplot(df["sepal length (cm)"], bins=20, kde=True, color="green")
plt.title("Histogram: Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot: Sepal Length vs Petal Length
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="species", palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
