import json
import random
from datetime import datetime, timedelta
import os

def generate_delhi_weather(start_date, num_months=5):
    """Generate synthetic weather data for Delhi."""
    seasons = {
        "winter": {"temp_range": (10, 25), "humidity_range": (40, 60), "precipitation_chance": 0.2},
        "pre_summer": {"temp_range": (25, 35), "humidity_range": (30, 50), "precipitation_chance": 0.1},
        "summer": {"temp_range": (35, 45), "humidity_range": (20, 40), "precipitation_chance": 0.05},
        "monsoon": {"temp_range": (30, 40), "humidity_range": (70, 90), "precipitation_chance": 0.7}
    }

    # Define season transitions for Delhi
    months = {
        1: "winter", 2: "winter", 3: "pre_summer",
        4: "pre_summer", 5: "summer", 6: "summer",
        7: "monsoon", 8: "monsoon", 9: "monsoon",
        10: "pre_summer", 11: "winter", 12: "winter"
    }

    weather_data = []
    current_date = start_date

    for _ in range(num_months * 30):  # Approximately 30 days per month
        month = current_date.month
        season = months[month]
        season_config = seasons[season]

        # Generate weather data for the day
        temperature = round(random.uniform(*season_config["temp_range"]), 1)
        humidity = round(random.uniform(*season_config["humidity_range"]), 1)
        precipitation = "Yes" if random.random() < season_config["precipitation_chance"] else "No"
        wind_speed = round(random.uniform(5, 25), 1)

        # Descriptive weather conditions
        conditions = {
            "winter": ["Clear", "Partly Cloudy", "Foggy"],
            "pre_summer": ["Sunny", "Partly Cloudy", "Hazy"],
            "summer": ["Extremely Hot", "Sunny", "Very Dry"],
            "monsoon": ["Heavy Rain", "Thunderstorms", "Cloudy with Rain"]
        }
        condition = random.choice(conditions[season])

        # Create a detailed weather description
        description = f"{condition} day in Delhi. Temperature: {temperature}°C, Humidity: {humidity}%, Wind: {wind_speed} km/h, Precipitation: {precipitation}"

        weather_entry = {
            "date": current_date.strftime("%Y-%m-%d"),
            "location": "Delhi, India",
            "temperature": temperature,
            "humidity": humidity,
            "precipitation": precipitation,
            "wind_speed": wind_speed,
            "condition": condition,
            "description": description
        }

        weather_data.append(weather_entry)
        current_date += timedelta(days=1)

    return weather_data

def save_weather_data(weather_data, output_dir):
    """Save weather data to JSON files."""
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "delhi_weather_data.json")

    with open(output_file, 'w') as f:
        json.dump(weather_data, f, indent=2)

    print(f"Weather data saved to {output_file}")
    print(f"Total entries: {len(weather_data)}")
    print(f"Date range: {weather_data[0]['date']} to {weather_data[-1]['date']}")

# Generate weather data for the last 5 months
end_date = datetime.now()
start_date = end_date - timedelta(days=5*30)
delhi_weather = generate_delhi_weather(start_date)
save_weather_data(
    delhi_weather,
    r"C:\Users\vmuser\Documents\Claude-Code\veridian\data\weather"
)