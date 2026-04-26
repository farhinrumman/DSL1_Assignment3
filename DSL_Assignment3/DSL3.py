import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from scipy.optimize import curve_fit
import errors as err


def exponential(t, n0, g):
    """
    Exponential growth model: n0 * exp(g * (t - 1990)).
    Used for the fitting component of the assignment.
    """
    return n0 * np.exp(g * (t - 1990))


def load_cleaned_data(gdp_path, renew_path, year):
    """
    Loads the manually cleaned CSV files and merges them for a single year.
    Returns a dataframe ready for clustering.
    """
    # Load the files you just cleaned in Excel
    gdp = pd.read_csv(gdp_path)
    renew = pd.read_csv(renew_path)

    # Extract required columns and rename for clarity
    # Using .copy() as requested in the assignment brief to avoid warnings
    gdp_sub = gdp[['Country Name', year]].copy()
    gdp_sub.columns = ['Country', 'GDP']
    
    renew_sub = renew[['Country Name', year]].copy()
    renew_sub.columns = ['Country', 'Renewables']

    # Merge data on Country Name and drop any rows with missing values
    df = pd.merge(gdp_sub, renew_sub, on='Country').dropna()
    
    # Filter out World Bank regional aggregates to keep only individual countries
    aggregates = ["World", "High income", "OECD members", "Low income"]
    df = df[~df['Country'].isin(aggregates)]
    
    return df


def normalize(df):
    """
    Scales the GDP and Renewables columns between 0 and 1.
    This is a requirement for the K-Means algorithm to work fairly.
    """
    df_norm = df.copy()
    for col in ['GDP', 'Renewables']:
        df_norm[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())
    return df_norm


# --- Main Program Execution ---

# 1. Load Data (Using 2015 as a common year for both indicators)
df_final = load_cleaned_data("gdp_data.csv", "renewable_data.csv", year='2015')

# 2. Normalization & Clustering
# Create a new dataframe for the fitting/clustering logic
df_fit = df_final[['GDP', 'Renewables']].copy()
df_norm = normalize(df_fit)

# Applying K-Means with 3 clusters
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
df_final['Cluster'] = kmeans.fit_predict(df_norm)

# Visualization 1: Clustering Results
plt.figure(figsize=(10, 6))
plt.scatter(df_final['GDP'], df_final['Renewables'], 
            c=df_final['Cluster'], cmap='viridis', alpha=0.7)
plt.xlabel("GDP per capita (current US$)")
plt.ylabel("Renewable Energy Consumption (% of total)")
plt.title("Clustering Countries by Wealth and Green Energy Usage (2015)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# 3. Fitting Section: Example for Brazil
# Extracting the full time series from the original renewable file
renew_full = pd.read_csv("renewable_data.csv")
country_data = renew_full[renew_full['Country Name'] == 'Brazil'].iloc[:, 4:].transpose()
country_data = country_data.dropna().reset_index()
country_data.columns = ['Year', 'Usage']

# Convert years to numbers for the math to work
country_data['Year'] = pd.to_numeric(country_data['Year'], errors='coerce')
country_data = country_data.dropna()

# Fitting the exponential model using curve_fit
popt, pcov = curve_fit(exponential, country_data['Year'], country_data['Usage'], p0=[40, 0.01])

# Calculate 1-sigma error range using the provided errors.py module
country_data['fit'] = exponential(country_data['Year'], *popt)
sigma = err.error_prop(country_data['Year'], exponential, popt, pcov)

# Visualization 2: Fitting Results with Error Range
plt.figure(figsize=(10, 6))
plt.plot(country_data['Year'], country_data['Usage'], 'b-', label='Actual Data')
plt.plot(country_data['Year'], country_data['fit'], 'r-', label='Exponential Fit')
plt.fill_between(country_data['Year'], country_data['fit'] - sigma, 
                 country_data['fit'] + sigma, color='yellow', alpha=0.3, label='Confidence Range')
plt.xlabel("Year")
plt.ylabel("Renewable Usage (%)")
plt.title("Renewable Energy Consumption Trend and Fitting: Brazil")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()