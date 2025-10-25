import requests
import pandas as pd
import numpy as np
import time

# --- Configuration ---
API_URL = "https://api.open-meteo.com/v1/ecmwf" # Using the specific ECMWF endpoint
HOURLY_VARIABLES = [
    "wind_speed_10m",
    "wind_direction_10m"
]
# For a better global representation, use a resolution of 5x5 degrees.
# This results in a grid of (180/5 + 1) * (90/5 * 2 + 1) = 37 * 37 = 1369 points.
LAT_STEP = 10
LON_STEP = 10
# Number of locations to request in a single API call (Open-Meteo suggests max 50)
CHUNK_SIZE = 10 

# --- Create Global Grid Points ---
# Latitudes from -90 to 90 (inclusive) with a 5-degree step
latitudes = np.arange(-90, 91, LAT_STEP) 
# Longitudes from -180 to 180 (inclusive) with a 5-degree step
longitudes = np.arange(-180, 181, LON_STEP)

# Flatten the grid into a list of (lat, lon) tuples
all_points = [(lat, lon) for lat in latitudes for lon in longitudes]
print(f"Total grid points to fetch: {len(all_points)}")

# --- Data Fetching Function with Chunking ---
def fetch_wind_data_in_chunks(points, chunk_size=CHUNK_SIZE):
    """Fetches wind data for a list of coordinates, chunking requests."""
    
    all_forecasts = []
    num_points = len(points)
    
    for i in range(0, num_points, chunk_size):
        chunk = points[i:i + chunk_size]
        
        lat_list = [str(c[0]) for c in chunk]
        lon_list = [str(c[1]) for c in chunk]
        
        params = {
            "latitude": ",".join(lat_list),
            "longitude": ",".join(lon_list),
            "hourly": ",".join(HOURLY_VARIABLES),
            "wind_speed_unit": "ms",
            "timezone": "UTC",
            "forecast_days": 1 # Get data for today
        }
        
        try:
            # Make the API request
            response = requests.get(API_URL, params=params)
            response.raise_for_status() # Raise an exception for bad status codes
            data = response.json()
            
            # Process the response (list of forecasts)
            for j, location_data in enumerate(data):
                lat, lon = chunk[j]
                
                # Get the current time's wind data (first entry in 'hourly')
                hourly = location_data.get('hourly', {})
                
                # Check for empty data, which can happen over poles or restricted areas
                if hourly.get('wind_speed_10m') and hourly.get('wind_direction_10m'):
                    wind_speed = hourly['wind_speed_10m'][0]
                    wind_direction = hourly['wind_direction_10m'][0]
                    
                    all_forecasts.append({
                        'latitude': lat,
                        'longitude': lon,
                        'wind_speed_ms': wind_speed,
                        'wind_direction_deg': wind_direction
                    })

            print(f"✅ Processed chunk {i//chunk_size + 1}/{(num_points + chunk_size - 1) // chunk_size} (Points {i+1}-{min(i+chunk_size, num_points)})")
            
            # Be kind to the API: wait a moment before the next request
            time.sleep(0.5) 
            
        except requests.exceptions.RequestException as e:
            print(f"🚨 Error fetching data for chunk starting at index {i}: {e}")
            print("Skipping this chunk and waiting for 5 seconds...")
            time.sleep(5)
            continue
            
    return pd.DataFrame(all_forecasts)

# --- Execution ---
if __name__ == "__main__":
    
    wind_data_df = fetch_wind_data_in_chunks(all_points)
    
    if not wind_data_df.empty:
        
        # --- Vector Calculation (U and V) ---
        
        # Convert direction from degrees to radians
        direction_rad = np.deg2rad(wind_data_df['wind_direction_deg'])
        
        # Calculate U and V components (Eastward and Northward wind velocity)
        # Using the Nullschool-standard convention: U = -S * sin(D), V = -S * cos(D)
        # This converts the meteorological direction (FROM where) into vector components (TO where).
        wind_data_df['U_wind_ms'] = -wind_data_df['wind_speed_ms'] * np.sin(direction_rad)
        wind_data_df['V_wind_ms'] = -wind_data_df['wind_speed_ms'] * np.cos(direction_rad)
        
        # --- Finalizing and Saving ---
        output_filename = 'global_wind_vectors_5deg.csv'
        
        # Keep only the essential columns for visualization
        final_df = wind_data_df[['latitude', 'longitude', 'U_wind_ms', 'V_wind_ms']]
        final_df.to_csv(output_filename, index=False)
        
        print("\n" + "="*50)
        print(f"✨ Successfully retrieved {len(final_df)} data points.")
        print(f"Data saved to: {output_filename}")
        print("This file is ready for Nullschool-style visualization.")
        print("="*50)