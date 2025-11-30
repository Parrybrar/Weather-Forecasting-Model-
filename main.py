from datetime import datetime
import matplotlib.pyplot as plt
from meteostat import Point, Daily, Stations
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

def get_weather_data(city_name="Chandigarh", start_year=2015):
    """
    Fetches daily weather data for a given city using meteostat.
    Defaults to Chandigarh, India.
    """
    # Coordinates for Chandigarh, India: 30.7333° N, 76.7794° E
    lat, lon = 30.7333, 76.7794
    
    # Find nearest station
    stations = Stations()
    stations = stations.nearby(lat, lon)
    station = stations.fetch(1)
    
    if station.empty:
        print("No nearby station found.")
        return pd.DataFrame()

    print(f"Using weather station: {station['name'][0]} (ID: {station.index[0]})")

    start = datetime(start_year, 1, 1)
    end = datetime.now()

    data = Daily(station.index[0], start, end)
    data = data.fetch()
    
    return data

def preprocess_data(data):
    """
    Cleans and prepares the data for modeling.
    """
    # Meteostat returns a DataFrame with a datetime index
    # We'll use 'tavg' (average temperature) as our primary feature
    
    # Handle missing values
    data = data.ffill()
    
    # Feature Engineering
    df = data[['tavg']].copy()
    
    # Target: Tomorrow's temperature
    df['target'] = df['tavg'].shift(-1)
    
    # Features:
    # 1. Rolling mean (7 days)
    df['rolling_mean_7'] = df['tavg'].rolling(window=7).mean()
    
    # 2. Lag 1 (Yesterday's temperature)
    df['lag_1'] = df['tavg'].shift(1)
    
    # Drop NaNs created by shifting/rolling
    df = df.dropna()
    
    return df

def train_and_evaluate(df):
    """
    Trains models and evaluates them.
    """
    # Split into features (X) and target (y)
    X = df[['tavg', 'rolling_mean_7', 'lag_1']]
    y = df['target']
    
    # Split into train and test sets
    # Since it's time series, we shouldn't shuffle. We'll take the last year as test.
    # But for a simple split using train_test_split with shuffle=False
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_mae = mean_absolute_error(y_test, lr_preds)
    print(f"Linear Regression MAE: {lr_mae:.2f}")
    
    # Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_mae = mean_absolute_error(y_test, rf_preds)
    print(f"Random Forest MAE: {rf_mae:.2f}")
    
    return y_test, lr_preds, rf_preds

def plot_results(y_test, lr_preds, rf_preds):
    """
    Plots the actual vs predicted values.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(y_test.index, y_test, label='Actual', alpha=0.7)
    plt.plot(y_test.index, lr_preds, label='Linear Regression', alpha=0.7, linestyle='--')
    plt.plot(y_test.index, rf_preds, label='Random Forest', alpha=0.7, linestyle=':')
    
    plt.title('Weather Prediction: Actual vs Predicted Temperature')
    plt.xlabel('Date')
    plt.ylabel('Temperature (°C)')
    plt.legend()
    plt.grid(True)
    plt.savefig('weather_prediction_plot.png')
    print("Plot saved as weather_prediction_plot.png")

if __name__ == "__main__":
    print("Fetching weather data...")
    data = get_weather_data()
    
    if data.empty:
        print("No data fetched. Check internet connection or coordinates.")
    else:
        print(f"Fetched {len(data)} rows of data.")
        
        print("Preprocessing data...")
        df = preprocess_data(data)
        
        print("Training models...")
        y_test, lr_preds, rf_preds = train_and_evaluate(df)
        
        print("Plotting results...")
        plot_results(y_test, lr_preds, rf_preds)
