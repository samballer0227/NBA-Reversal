import requests
import pandas as pd
import time

API_KEY = "189a9b20-8459-41f2-9028-8df344764dd6"
BASE_URL = "https://api.balldontlie.io/v1"
HEADERS = {"Authorization": API_KEY}

def get_games_page(season, cursor=None, per_page=100):
    url = f"{BASE_URL}/games"
    params = {"seasons[]": season, "per_page": per_page}
    if cursor:
        params["cursor"] = cursor
    response = requests.get(url, headers=HEADERS, params=params)
    if response.status_code != 200:
        print(f"Error {response.status_code}: {response.text[:200]}")
        return None
    return response.json()

def get_full_season(season, max_pages=15):
    all_games = []
    cursor = None
    for i in range(max_pages):
        data = get_games_page(season, cursor=cursor)
        if data is None:
            print("Hit an error — waiting 15s and retrying...")
            time.sleep(15)
            data = get_games_page(season, cursor=cursor)
            if data is None:
                print("Failed twice, stopping this season.")
                break
        games = data.get("data", [])
        all_games.extend(games)
        cursor = data.get("meta", {}).get("next_cursor")
        if not cursor:
            break
        time.sleep(13)
    return all_games

if __name__ == "__main__":
    seasons = [2019, 2020, 2021, 2022, 2023]  # 5 seasons total, we already have 2023 but re-pulling is fine
    for season in seasons:
        print(f"\n=== Pulling season {season} ===")
        games = get_full_season(season)
        print(f"Total games for {season}: {len(games)}")
        df = pd.DataFrame(games)
        df.to_csv(f"games_{season}.csv", index=False)
        print(f"Saved to games_{season}.csv")
        time.sleep(13)  # extra buffer between seasons