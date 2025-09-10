# get_data.py
import fastf1
import pandas as pd
import os
os.makedirs('cache', exist_ok=True)
fastf1.Cache.enable_cache('cache')

def load_session(year=2024, gp_name='Azerbaijan Grand Prix', session='R'):
    # Variants for naming issues
    candidates = [gp_name, 'Baku', 'Baku GP', 'Azerbaijan']
    for gp in candidates:
        try:
            print(f"Trying {gp}...")
            session_obj = fastf1.get_session(year, gp, session)
            session_obj.load(laps=True)
            print(f"Loaded session: {gp}")
            return session_obj
        except Exception as e:
            print(f"Failed to load {gp}: {e}")
    raise RuntimeError("Could not load session.")

def extract_lap_data(session_obj):
    laps = session_obj.laps.copy()

    columns = ['Driver', 'Team', 'LapNumber', 'Stint', 'Compound',
               'LapTime', 'TrackTemperature', 'AirTemperature']
    columns = [c for c in columns if c in laps.columns]
    laps = laps[columns].copy()
    laps = laps[laps['LapTime'].notna()]
    laps['lap_time_s'] = laps['LapTime'].dt.total_seconds()

    if 'Stint' in laps.columns:
        laps['lap_in_stint'] = laps.groupby(['Driver','Stint']).cumcount() + 1
    else:
        laps['lap_in_stint'] = laps.groupby('Driver').cumcount() + 1

    return laps

if __name__ == "__main__":
    session_obj = load_session()
    laps_df = extract_lap_data(session_obj)
    laps_df.to_csv('laps_dataset.csv', index=False)
    print(f"Saved {len(laps_df)} laps to laps_dataset.csv")
