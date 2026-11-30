import importlib.util
import os

_v1_path = os.path.join(os.path.dirname(__file__), "v1.0.py")
_spec = importlib.util.spec_from_file_location("v1_0", _v1_path)
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)

System = v1.System

def get_bengaluru_nodes():
  # 14 Monitored CPCB & KSPCB Stations in Bengaluru
  monitored_stations = [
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

  # Unmonitored Bengaluru Areas to Predict (Add any neighborhood GPS here)
  unmonitored_areas = [
      ("JP Nagar 8th Phase / Kothnur (Unmonitored)", 12.8715, 77.5772, 905.0),
      ("Whitefield ITPL (Unmonitored)", 12.9855, 77.7369, 885.0),
      ("Electronic City Phase 1 (Unmonitored)", 12.8452, 77.6602, 890.0),
      ("Yelahanka New Town (Unmonitored)", 13.0977, 77.5812, 915.0),
      ("Indiranagar 100ft Rd (Unmonitored)", 12.9784, 77.6408, 902.0),
      ("Koramangala 4th Block (Unmonitored)", 12.9352, 77.6245, 900.0),
  ]

  systems = []
  idx = 0
  for name, lat, lon, elev in monitored_stations:
    systems.append(System(idx, name, lat, lon, elev, is_monitored=True))
    idx += 1

  for name, lat, lon, elev in unmonitored_areas:
    systems.append(System(idx, name, lat, lon, elev, is_monitored=False))
    idx += 1

  return systems
