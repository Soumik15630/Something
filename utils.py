import math
import copy
from config import EARTH_RADIUS, TRAIN_TYPES

def calc_distance_km(lon1, lat1, lon2, lat2):
    """calc distance"""
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    c = 2 * math.asin(math.sqrt(a))
    return c * EARTH_RADIUS

def convert_time_to_mins(time_str):
    """time to mins"""
    h, m = map(int, time_str.split(':'))
    return h * 60 + m

def convert_geo_to_screen(station_list, screen_width=800, screen_height=700, padding=50):
    """geo to screen"""
    if not station_list: 
        return
        
    min_lon = min(s['lon'] for s in station_list)
    max_lon = max(s['lon'] for s in station_list)
    min_lat = min(s['lat'] for s in station_list)
    max_lat = max(s['lat'] for s in station_list)
    lon_range, lat_range = max_lon - min_lon, max_lat - min_lat
    
    if lon_range == 0 or lat_range == 0:
        for s in station_list: s['screen_x'], s['screen_y'] = screen_width//2, screen_height//2
        return
        
    scale_x = (screen_width - 2 * padding) / lon_range
    scale_y = (screen_height - 2 * padding) / lat_range
    
    for s in station_list:
        s['screen_x'] = int(padding + (s['lon'] - min_lon) * scale_x)
        s['screen_y'] = int(padding + (max_lat - s['lat']) * scale_y) 

def reset_train_ids(train_templates):
    """reset train IDs from file"""
    new_trains = []
    for i, template in enumerate(train_templates):
        new_train = copy.deepcopy(template)
        train_id_counter = i + 1
        new_train['train_id'] = f"T{train_id_counter:05d}"

        if 'category' in new_train and new_train['category'] in TRAIN_TYPES:
            props = TRAIN_TYPES[new_train['category']]
            new_train['name'] = f"{props['display']}-{train_id_counter:04d}"
        else:
            new_train['name'] = f"Train-{train_id_counter:04d}"

        new_trains.append(new_train)
    return new_trains
