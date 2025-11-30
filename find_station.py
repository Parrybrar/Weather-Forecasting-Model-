from meteostat import Stations
from datetime import datetime

stations = Stations()
stations = stations.nearby(30.7333, 76.7794)
station = stations.fetch(1)

print(station)
