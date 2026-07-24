import pandas as pd  
import os  

RAW_FILE = "data/raw/open_meteo_college_park.csv"  
OUT_DIR = "data/processed"  
END_DATE = "2026-06-28"  

os.makedirs(OUT_DIR, exist_ok=True)  

# skip first 3 rows in Meteo Data CSV
df = pd.read_csv(RAW_FILE, skiprows=3)  

df = df.rename(columns={
    "temperature_2m (°C)": "temperature",  
    "relative_humidity_2m (%)": "humidity",  
    "weather_code (wmo code)": "weather_code",  
    "surface_pressure (hPa)": "pressure",  
    "cloud_cover (%)": "cloud_cover",  
    "wind_speed_10m (km/h)": "wind_speed",  
    "wind_direction_10m (°)": "wind_direction",  
    "precipitation (mm)": "precipitation"  
})

df["time"] = pd.to_datetime(df["time"])  
# keep rows up to end date
df = df[df["time"].dt.date <= pd.to_datetime(END_DATE).date()]  
df["date"] = df["time"].dt.date 
df["hour"] = df["time"].dt.hour  

# dictionary to translate weather code numbers into text labels
wmo_codes = {  
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "rime fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    61: "light rain", 63: "moderate rain", 65: "heavy rain",
    71: "light snow", 73: "moderate snow", 75: "heavy snow",
    80: "light rain showers", 81: "moderate rain showers", 82: "heavy rain showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail"
}

# define function to get the most common value 
def most_common(x):  
    return x.mode().iloc[0]   

# Aggregate hourly data by date to create daily features
daily = df.groupby("date").agg(  
    temp_max=("temperature", "max"),  
    temp_min=("temperature", "min"),  
    humidity_mean=("humidity", "mean"),  
    rain_total=("precipitation", "sum"),  
    cloud_mean=("cloud_cover", "mean"),  
    wind_mean=("wind_speed", "mean"),  
).reset_index()  

# create target weather summary text for one day
def make_target_text(row):  
    if row["rain_total"] == 0:  
        rain_text = "no rain"  
    elif row["rain_total"] < 2:  
        rain_text = "light rain"  
    elif row["rain_total"] < 10:  
        rain_text = "moderate rain"  
    else:  
        rain_text = "heavy rain"  
    # if average cloud cover is low, set to mostly clear
    if row["cloud_mean"] < 30:  
        cloud_text = "mostly clear"  
    elif row["cloud_mean"] < 70:  
        cloud_text = "partly cloudy"  
    else:  
        cloud_text = "cloudy"  

    return (
    f"Tomorrow will be {cloud_text} with {rain_text}. "
    f"High temperature {row['temp_max']:.0f} c, "
    f"low temperature {row['temp_min']:.0f} c. "
    f"Average humidity {row['humidity_mean']:.0f} percent. "
    f"Average wind speed {row['wind_mean']:.0f} kmh."
    )

# create target feature for every day
daily["target_text"] = daily.apply(make_target_text, axis=1)  

# create input text from one day of hourly data
def make_input_text(day_df):  
    # list to store hourly text row
    rows = []  
    for index, row in day_df.iterrows(): 
        # adds one formatted hourly record to the list 
        rows.append(  
            f"hour {int(row['hour'])}: "  
            f"temp {row['temperature']:.1f}C, "  
            f"humidity {row['humidity']:.0f}%, "  
            f"rain {row['precipitation']:.1f}mm, "  
            f"cloud {row['cloud_cover']:.0f}%, "  
            f"pressure {row['pressure']:.1f}hPa, "  
            f"wind {row['wind_speed']:.1f}km/h, "  
            f"wind_direction {row['wind_direction']:.0f}, "  
            f"weather_code {int(row['weather_code'])}"  
        )

    return "Past 24 hours weather: " + " | ".join(rows)  # combines 24 hourly records into one string

# list to store training samples
samples = [] 
dates = sorted(df["date"].unique())  

# loops through all dates except the last one
for i in range(len(dates) - 1): 
    input_date = dates[i] 
    target_date = dates[i + 1]  
    input_day = df[df["date"] == input_date]  
    if len(input_day) != 24:  
        continue  
    
    target_row = daily[daily["date"] == target_date].iloc[0]  

    # adds one full training sample
    samples.append({  
        "date": str(input_date),  
        "target_date": str(target_date),  
        "input_text": make_input_text(input_day),  
        "target_text": target_row["target_text"]  
    })

dataset = pd.DataFrame(samples)  

n = len(dataset)  
train = dataset.iloc[:int(n * 0.8)]  
val = dataset.iloc[int(n * 0.8):int(n * 0.9)]  
test = dataset.iloc[int(n * 0.9):]  

train.to_csv(f"{OUT_DIR}/train.csv", index=False)  
val.to_csv(f"{OUT_DIR}/val.csv", index=False)  
test.to_csv(f"{OUT_DIR}/test.csv", index=False)  

print("Dataset created")  
print("Train:", len(train))  
print("Validation:", len(val))  
print("Test:", len(test))  
print(dataset.head())  
