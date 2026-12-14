"""Tools for the starter Weather & Travel Helper agent."""

import json
from pathlib import Path
from typing import Any

import requests

# Free Open-Meteo endpoints (no API key required).
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT_SECONDS = 15

# Local notes file lives inside the git-ignored output/ folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
NOTES_FILE = PROJECT_ROOT / "output" / "weather_helper_notes.json"

# Plain-English labels for common Open-Meteo weather codes.
WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    51: "Light drizzle",
    61: "Light rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Light snow",
    80: "Rain showers",
    95: "Thunderstorm",
}


def get_live_weather(city: str) -> dict[str, Any]:
    """Look up real current weather for a city using the free Open-Meteo API."""
    clean_city = city.strip()
    if not clean_city:
        return {"error": "Please provide a city name."}

    # Step 1: Turn the city name into latitude and longitude.
    place = _geocode_city(clean_city)
    if place is None:
        return {"error": f"Could not find a city named '{clean_city}'."}

    # Step 2: Fetch current weather and format a rich card for the Playground.
    current = _fetch_current_weather(place["latitude"], place["longitude"])
    label = f"{place['name']}, {place.get('country', '')}".strip(", ")
    code = int(current["weathercode"])
    condition = WEATHER_CODES.get(code, f"Weather code {code}")

    return {
        "location": label,
        "temperature_c": current["temperature"],
        "wind_kmh": current["windspeed"],
        "condition": condition,
        "card": {
            "title": label,
            "subtitle": condition,
            "fields": {
                "Temperature": f"{current['temperature']} °C",
                "Wind": f"{current['windspeed']} km/h",
            },
        },
    }


def _geocode_city(city: str) -> dict[str, Any] | None:
    """Resolve a city name to coordinates via Open-Meteo Geocoding."""
    response = requests.get(
        GEOCODE_URL,
        params={"name": city, "count": 1},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    matches = response.json().get("results") or []
    return matches[0] if matches else None


def _fetch_current_weather(latitude: float, longitude: float) -> dict[str, Any]:
    """Fetch current temperature, wind speed, and weather code for coordinates."""
    response = requests.get(
        FORECAST_URL,
        params={"latitude": latitude, "longitude": longitude, "current_weather": True},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()["current_weather"]


def save_travel_note(city: str, note: str) -> dict[str, Any]:
    """Save a short travel note for a city so the user can check it later."""
    notes = _read_notes()
    entry = {"city": city.strip(), "note": note.strip()}
    notes.append(entry)
    _write_notes(notes)
    return {"status": "saved", "total_notes": len(notes), "entry": entry}


def list_travel_notes() -> dict[str, Any]:
    """Return all saved travel notes."""
    notes = _read_notes()
    return {"count": len(notes), "notes": notes}


def _read_notes() -> list[dict[str, str]]:
    """Load saved travel notes from output/weather_helper_notes.json."""
    if not NOTES_FILE.exists():
        return []
    with open(NOTES_FILE, encoding="utf-8") as file:
        return json.load(file)


def _write_notes(notes: list[dict[str, str]]) -> None:
    """Write travel notes to disk, creating output/ if needed."""
    NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTES_FILE, "w", encoding="utf-8") as file:
        json.dump(notes, file, indent=2)


# Every function in TOOLS is automatically registered for this agent.
TOOLS = [get_live_weather, save_travel_note, list_travel_notes]
