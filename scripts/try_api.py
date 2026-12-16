"""Send real data around leak 4 to the running API and print the answer.

Start the API first (in another terminal):
    uvicorn pdm.api:app --reload --port 8000
Then:
    python3 scripts/try_api.py
"""

import httpx
import pandas as pd

from pdm import data

API_URL = "http://127.0.0.1:8000"
COLUMNS = ["COMP", "Motor_current", "Reservoirs", "Oil_temperature"]


def main():
    minute = data.load_minute_data()
    window = minute.loc["2020-07-15 06:00":"2020-07-15 16:00", COLUMNS]

    # Table -> list of JSON-ready dictionaries (plain floats, timestamps as text)
    rows = window.astype(float).reset_index()
    rows["timestamp"] = rows["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    payload = {"readings": rows.to_dict(orient="records")}

    response = httpx.post(f"{API_URL}/score", json=payload, timeout=30)
    print("Status:", response.status_code)
    answer = response.json()

    print(f"Model: {answer['model']} | threshold {answer['threshold']:.3f}")
    print(f"Minutes sent: {answer['minutes_received']} | scored: {answer['minutes_scored']}")
    print(f"Alarm on the latest minute: {answer['latest_alarm']}")

    results = pd.DataFrame(answer["results"])
    alarms = results[results["alarm"]]
    if alarms.empty:
        print("No alarm in this window.")
    else:
        print(f"First alarm: {alarms['timestamp'].iloc[0]}  ({len(alarms)} alarm minutes)")


if __name__ == "__main__":
    main()