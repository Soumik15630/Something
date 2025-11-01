import random
import numpy as np
from collections import defaultdict
from scipy.spatial import Delaunay, cKDTree
from sklearn.cluster import DBSCAN
from utils import calc_distance_km

def make_fake_tracks(station_list, num_big_cities=50):
    """make fake tracks if file is bad"""
    print("\nStarting procedural generation of a synthetic railway network...")
    if not station_list:
        return []

    station_positions = np.array([[s['lon'], s['lat']] for s in station_list])
    station_ids = [s['id'] for s in station_list]
    station_dict = {s['id']: s for s in station_list}

    # Step 1: find hubs (DBSCAN)
    avg_coord = np.mean(station_positions, axis=0)
    scale_factor = np.max(np.abs(station_positions - avg_coord))
    db = DBSCAN(eps=scale_factor * 0.05, min_samples=10).fit(station_positions)

    clusters = defaultdict(list)
    for i, label in enumerate(db.labels_):
        if label != -1:  
            clusters[label].append(station_ids[i])

    # find cluster centers
    possible_hubs = []
    for label, members in clusters.items():
        if len(members) > 15: 
            cluster_coords = np.array([[station_dict[sid]['lon'], station_dict[sid]['lat']] for sid in members])
            center_coord = np.mean(cluster_coords, axis=0)
            # find closest station to center
            pos_tree = cKDTree(cluster_coords)
            distance, closest_station_idx = pos_tree.query(center_coord, k=1)
            possible_hubs.append(members[closest_station_idx])

    if len(possible_hubs) < num_big_cities:
        print(f"    Clustering found only {len(possible_hubs)} hubs. Supplementing with random major stations.")
        k = min(num_big_cities - len(possible_hubs), len(station_list))
        possible_hubs.extend(random.sample([s['id'] for s in station_list if s['type'] in ('station', 'junction')], k=k))

    hubs = list(set(possible_hubs))
    print(f"    Identified {len(hubs)} major hub stations.")

    # Step 2: connect hubs (Delaunay)
    hub_coords = np.array([[station_dict[hid]['lon'], station_dict[hid]['lat']] for hid in hubs])
    tri = Delaunay(hub_coords)

    edges = set()
    for simplex in tri.simplices:
        for i in range(3):
            u_idx, v_idx = simplex[i], simplex[(i + 1) % 3]
            u, v = hubs[u_idx], hubs[v_idx]
            if u > v: u, v = v, u
            edges.add((u, v))

    print(f"    Created {len(edges)} mainline backbone tracks between hubs.")

    # Step 3: connect other stations
    connected_nodes = set(hubs)
    connected_coords_list = list(hub_coords)

    unconnected_stations = [s for s in station_list if s['id'] not in connected_nodes]

    if unconnected_stations:
        unconnected_coords = np.array([[s['lon'], s['lat']] for s in unconnected_stations])

        pos_tree = cKDTree(np.array(connected_coords_list))

        distances, indices = pos_tree.query(unconnected_coords, k=1)

        connected_node_ids_list = list(connected_nodes)

        for i, station in enumerate(unconnected_stations):
            u = station['id']
            v_idx_in_tree = indices[i]
            v_coord = connected_coords_list[v_idx_in_tree]

            v = next((sid for sid, scoord in zip(connected_node_ids_list, connected_coords_list) if np.array_equal(scoord, v_coord)), None)

            if v:
                if u > v: u, v = v, u
                edges.add((u,v))

    print(f"    Added {len(edges) - len(tri.simplices)} branch lines to connect all remaining stations.")

    # Step 4: make track list
    generated_track_list = []
    for i, (u, v) in enumerate(edges):
        u_station = station_dict[u]
        v_station = station_dict[v]
        length = calc_distance_km(u_station['lon'], u_station['lat'], v_station['lon'], v_station['lat'])

        is_mainline = u in hubs and v in hubs

        generated_track_list.append({
            "id": i + 1,
            "from": u,
            "to": v,
            "length_km": round(length, 2),
            "maxspeed": 160 if is_mainline else 90,
            "gauge": "broad",
            "electrified": True if is_mainline else random.choice([True, False]),
            "tracks": 2 if is_mainline else 1,
            "usage": "main" if is_mainline else "branch"
        })

    print(f"Network generation complete. Created {len(generated_track_list)} total tracks.")
    return generated_track_list
