# Weather & Travel Note Helper

## Goal
A simple starter agent that checks **real live weather** for any city (using the free,
no-key Open-Meteo API), saves personal travel notes locally, and remembers user
preferences across sessions.

## Tools
1. `get_live_weather(city)` — Geocodes a city and fetches live temperature, wind speed,
   and weather description from Open-Meteo. Also returns a rich UI card.
2. `save_travel_note(city, note)` — Saves a short travel note for a city to a local JSON
   file under `output/`.
3. `list_travel_notes()` — Lists all saved travel notes.
4. Built-in memory tools (`remember_user_fact`, `recall_user_facts`) enabled via
   `builtin_tools: [memory]`.

## Example Prompts
- "What's the weather in Tokyo right now?"
- "Save a travel note for Tokyo: visit Shibuya Sky at sunset."
- "Remember that I prefer warm destinations above 22°C."
