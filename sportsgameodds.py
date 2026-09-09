import os
import requests
import json

API_KEY = os.environ["SPORTSGAMEODDS_API_KEY"]

BASE_URL = "https://api.sportsgameodds.com/v2"


def get_nba_events():
    """Get NBA events with Q4 spread markets."""

    url = f"{BASE_URL}/events"

    params = {
        "leagueID": "NBA",
        "oddsAvailable": "true",
        "oddIDs": "points-home-4q-sp-home,points-away-4q-sp-away",
        "limit": 20,
    }

    headers = {
        "x-api-key": API_KEY
    }

    response = requests.get(
        url,
        params=params,
        headers=headers,
        timeout=10
    )

    response.raise_for_status()

    data = response.json()

    if not data.get("success"):
        raise RuntimeError(data.get("error", "Unknown API error"))

    return data["data"]


if __name__ == "__main__":
    events = get_nba_events()

    print(f"Found {len(events)} NBA events\n")

    for event in events[:3]:

        home = event["teams"]["home"]["names"]["long"]
        away = event["teams"]["away"]["names"]["long"]

        print("=" * 60)
        print(f"{away} @ {home}")
        print(f"Event ID: {event['eventID']}")

        print("\nQ4 ODDS:")

        for odd_id, odd in event["odds"].items():
            if "4q" in odd_id:
                print(f"\n{odd_id}")
                print(f"Fair odds: {odd.get('fairOdds')}")
                print(f"Book odds: {odd.get('bookOdds')}")
                print(f"Spread: {odd.get('spread')}")

                print("Sportsbooks:")
                for book, book_data in odd.get("byBookmaker", {}).items():
                    if book_data.get("available"):
                        print(
                            f"  {book}: "
                            f"spread={book_data.get('spread')} "
                            f"odds={book_data.get('odds')}"
                        )