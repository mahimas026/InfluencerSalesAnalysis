"""
Social Media Influencer Impact on Sales Analysis
This program analyzes how different factors of social media influencers
affect sales using correlation analysis and linear regression.
"""

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("=" * 70)
print("SOCIAL MEDIA INFLUENCER IMPACT ON SALES ANALYSIS")
print("=" * 70)

# Step 1: Get number of influencers from user
print("\nStep 1: Data Collection")
print("-" * 70)

while True:
    try:
        num_influencers = int(input("Enter the number of influencers to analyze: "))
        if num_influencers <= 0:
            print("Please enter a positive number!")
            continue
        break
    except ValueError:
        print("Please enter a valid number!")

# Step 2: Collect data for each influencer
print("\nPlease enter the following information for each influencer:")
print("(Note: Engagement Rate should be a percentage, e.g., 5 for 5%)\n")

# Initialize lists to store data
influencer_names = []
followers_list = []
engagement_rates = []
posts_list = []
sales_list = []

# Collect data for each influencer
for i in range(num_influencers):
    print(f"\n--- Influencer {i + 1} ---")
    
    # Get influencer name
    name = input("Influencer Name: ").strip()
    if not name:
        name = f"Influencer_{i + 1}"
    
    # Get followers (in thousands for easier input)
    while True:
        try:
            followers = float(input("Number of Followers (in thousands): "))
            if followers < 0:
                print("Followers cannot be negative!")
                continue
            break
        except ValueError:
            print("Please enter a valid number!")
    
    # Get engagement rate
    while True:
        try:
            engagement = float(input("Engagement Rate (%): "))
            if engagement < 0 or engagement > 100:
                print("Engagement rate should be between 0 and 100!")
                continue
            break
        except ValueError:
            print("Please enter a valid number!")
    
    # Get number of posts
    while True:
        try:
            posts = int(input("Number of Posts: "))
            if posts < 0:
                print("Number of posts cannot be negative!")
                continue
            break
        except ValueError:
            print("Please enter a valid number!")
    
    # Get sales generated
    while True:
        try:
            sales = float(input("Sales Generated ($): "))
            if sales < 0:
                print("Sales cannot be negative!")
                continue
            break
        except ValueError:
            print("Please enter a valid number!")
    
    # Store data in lists
    influencer_names.append(name)
    followers_list.append(followers * 1000)  # Convert to actual followers
    engagement_rates.append(engagement)
    posts_list.append(posts)
    sales_list.append(sales)

# Step 3: Create DataFrame
print("\n" + "=" * 70)
print("Step 2: Dataset Creation")
print("=" * 70)

df = pd.DataFrame({
    'Influencer': influencer_names,
    'Followers': followers_list,
    'Engagement_Rate': engagement_rates,
    'Posts': posts_list,
    'Sales': sales_list
})

# Display the dataset
print("\n--- Dataset ---")
print(df.to_string(index=False))

# Step 4: Basic Statistics
print("\n--- Dataset Statistics ---")
print(df.describe().to_string())

# Step 5: Correlation Analysis
print("\n" + "=" * 70)
print("Step 3: Correlation Analysis")
print("=" * 70)

# Calculate correlation matrix for numerical columns
correlation_matrix = df[['Followers', 'Engagement_Rate', 'Posts', 'Sales']].corr()

print("\n--- Correlation Matrix ---")
print(correlation_matrix.to_string())

# Analyze individual correlations with Sales
print("\n--- Correlation with Sales (sorted) ---")
sales_correlation = correlation_matrix['Sales'].sort_values(ascending=False)
print(sales_correlation.to_string())

# Step 6: Visualization 1 - Heatmap
print("\n" + "=" * 70)
print("Step 4: Visualizations")
print("=" * 70)

plt.figure(figsize=(10, 8))
# Create heatmap of correlation matrix
sns.heatmap(correlation_matrix, 
            annot=True,  # Show correlation values
            cmap='coolwarm',  # Color scheme
            center=0,  # Center at 0
            square=True,  # Make cells square
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            fmt='.2f')  # Format numbers to 2 decimal places

plt.title('Correlation Heatmap: Influencer Metrics vs Sales', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('heatmap.png', dpi=100, bbox_inches='tight')
print("\n✓ Heatmap saved as 'heatmap.png'")
plt.show()

# Step 7: Visualization 2 - Scatter Plot (Followers vs Sales)
plt.figure(figsize=(10, 6))
plt.scatter(df['Followers'], df['Sales'], 
           s=100,  # Size of points
           alpha=0.6,  # Transparency
           color='steelblue',
           edgecolors='black',
           linewidth=1.5)

plt.xlabel('Followers', fontsize=12, fontweight='bold')
plt.ylabel('Sales ($)', fontsize=12, fontweight='bold')
plt.title('Followers vs Sales Generated', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

# Add trend line
z = np.polyfit(df['Followers'], df['Sales'], 1)
p = np.poly1d(z)
plt.plot(df['Followers'], p(df['Followers']), 
         "r--", alpha=0.8, linewidth=2, label='Trend Line')
plt.legend()

plt.tight_layout()
plt.savefig('scatter_plot.png', dpi=100, bbox_inches='tight')
print("✓ Scatter plot saved as 'scatter_plot.png'")
plt.show()

# Step 8: Linear Regression Model
print("\n" + "=" * 70)
print("Step 5: Linear Regression Model")
print("=" * 70)

# Prepare features (X) and target (y)
X = df[['Followers', 'Engagement_Rate', 'Posts']]
y = df['Sales']

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Make predictions
y_pred = model.predict(X)

# Step 9: Add predicted sales to dataframe
df['Predicted_Sales'] = y_pred

print("\n--- Dataset with Predictions ---")
print(df.to_string(index=False))

# Step 10: Model Performance Metrics
print("\n--- Model Performance Metrics ---")
r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
mae = np.mean(np.abs(y - y_pred))

print(f"R² Score: {r2:.4f}")  # How well model fits the data (0-1, higher is better)
print(f"RMSE (Root Mean Squared Error): ${rmse:.2f}")
print(f"MAE (Mean Absolute Error): ${mae:.2f}")

# Step 11: Feature Importance (Regression Coefficients)
print("\n" + "=" * 70)
print("Step 6: Feature Importance (Regression Coefficients)")
print("=" * 70)

print("\n--- Model Coefficients ---")
print(f"Intercept: ${model.intercept_:.2f}")
print("\nCoefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature}: {coef:.4f}")
    print(f"    → For every 1 unit increase in {feature}, Sales increase by ${coef:.2f}")

# Visualization 3: Feature Importance (Coefficients)
plt.figure(figsize=(10, 6))
coefficients = model.coef_
features = X.columns

colors = ['green' if c > 0 else 'red' for c in coefficients]
bars = plt.barh(features, coefficients, color=colors, alpha=0.7, edgecolor='black')

plt.xlabel('Coefficient Value', fontsize=12, fontweight='bold')
plt.title('Feature Importance (Regression Coefficients)', fontsize=14, fontweight='bold')
plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
plt.grid(True, alpha=0.3, axis='x')

# Add value labels on bars
for i, (bar, coef) in enumerate(zip(bars, coefficients)):
    plt.text(coef, i, f' {coef:.4f}', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('feature_importance.png', dpi=100, bbox_inches='tight')
print("\n✓ Feature importance chart saved as 'feature_importance.png'")
plt.show()

# Step 12: Visualization 4 - Actual vs Predicted Sales
plt.figure(figsize=(10, 6))

# Create bar chart comparing actual vs predicted sales
x_pos = np.arange(len(df))
width = 0.35

plt.bar(x_pos - width/2, df['Sales'], width, 
       label='Actual Sales', color='steelblue', alpha=0.8, edgecolor='black')
plt.bar(x_pos + width/2, df['Predicted_Sales'], width, 
       label='Predicted Sales', color='coral', alpha=0.8, edgecolor='black')

plt.xlabel('Influencer', fontsize=12, fontweight='bold')
plt.ylabel('Sales ($)', fontsize=12, fontweight='bold')
plt.title('Actual vs Predicted Sales', fontsize=14, fontweight='bold')
plt.xticks(x_pos, df['Influencer'], rotation=45, ha='right')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('actual_vs_predicted.png', dpi=100, bbox_inches='tight')
print("✓ Actual vs Predicted sales chart saved as 'actual_vs_predicted.png'")
plt.show()

# Summary
print("\n" + "=" * 70)
print("ANALYSIS COMPLETE!")
print("=" * 70)
print("\n✓ Generated visualizations:")
print("  1. heatmap.png - Correlation matrix heatmap")
print("  2. scatter_plot.png - Followers vs Sales scatter plot")
print("  3. feature_importance.png - Regression coefficients")
print("  4. actual_vs_predicted.png - Actual vs Predicted sales comparison")

print("\n✓ Key Insights:")
print(f"  • Model explains {r2*100:.2f}% of sales variance")
print(f"  • Average prediction error: ${mae:.2f}")
print(f"  • Strongest predictor: {X.columns[np.argmax(np.abs(model.coef_))]} "
      f"(coefficient: {np.max(np.abs(model.coef_)):.4f})")
