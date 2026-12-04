"""
stations_config.py - the ONLY place node definitions live (v1.0.py had a different, 6-station list).

TODO before trusting results:
  * verify every lat/lon against the official CPCB/KSPCB station list;
  * elevations below look hand-entered; replace them with DEM values (SRTM, or the `elevation`
    field Open-Meteo returns). Differences of 10-30 m are noise-level and can mislead the model;
  * fill `waqi_id` (exact WAQI station id) so a live query can't silently resolve to a
    neighbouring or non-CPCB station.
"""
from aqi_data import System

MONITORED = [
    ("BTM Layout (CPCB)", 12.9135, 77.5950, 910.0),
    ("BWSSB Kadabesanahalli (CPCB)", 12.9389, 77.6972, 895.0),
    ("Bapuji Nagar (KSPCB)", 12.9519, 77.5397, 905.0),
    ("City Railway Station (KSPCB)", 12.9756, 77.5698, 915.0),
    ("Hebbal (KSPCB)", 13.0358, 77.5970, 905.0),
    ("Hombegowda Nagar (KSPCB)", 12.9385, 77.5901, 910.0),
    ("Jayanagar 5th Block (KSPCB)", 12.9209, 77.5849, 912.0),
    ("Jigani (KSPCB)", 12.7806, 77.6305, 890.0),
    ("Kasturi Nagar (KSPCB)", 13.0051, 77.6596, 900.0),
    ("Peenya (CPCB)", 13.0270, 77.4941, 915.0),
    ("RVCE Mailasandra (KSPCB)", 12.9237, 77.4987, 880.0),
    ("Saneguravahalli (KSPCB)", 12.9903, 77.5432, 912.0),
    ("Shivapura Peenya (KSPCB)", 13.0185, 77.5150, 915.0),
    ("Silk Board (KSPCB)", 12.9177, 77.6238, 900.0),
]

UNMONITORED = [
    ("JP Nagar 8th Phase / Kothnur (Unmonitored)", 12.8715, 77.5772, 905.0),
    ("Whitefield ITPL (Unmonitored)", 12.9855, 77.7369, 885.0),
    ("Electronic City Phase 1 (Unmonitored)", 12.8452, 77.6602, 890.0),
    ("Yelahanka New Town (Unmonitored)", 13.0977, 77.5812, 915.0),
    ("Indiranagar 100ft Rd (Unmonitored)", 12.9784, 77.6408, 902.0),
    ("Koramangala 4th Block (Unmonitored)", 12.9352, 77.6245, 900.0),
]

MAX_DIST_KM = 45.0

# Our node name -> station string exactly as the CPCB feed spells it.
# Fill from the output of `python cpcb_source.py --list`.
CPCB_STATION_NAMES: dict = {
    # "BTM Layout (CPCB)": "<string printed by --list>",
}


def get_bengaluru_nodes():
    systems = []
    for name, lat, lon, elev in MONITORED:
        systems.append(System(len(systems), name, lat, lon, elev, is_monitored=True))
    for name, lat, lon, elev in UNMONITORED:
        systems.append(System(len(systems), name, lat, lon, elev, is_monitored=False))
    return systems
