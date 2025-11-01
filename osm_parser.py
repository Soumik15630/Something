from config import NODE_RAILWAY_TAGS, EDGE_RAILWAY_TAGS, DEFAULT_EDGE_PROPS
from utils import calc_distance_km

def parse_osm_json_data(osm_data):
    """parse OSM JSON"""
    all_node_coords = {}
    station_nodes = {}
    print("Step 1 (OSM JSON): Ingesting all node coordinates and identifying railway nodes...")
    data_elements = osm_data.get('elements', [])
    for element in data_elements:
        if element.get('type') == 'node':
            node_id = str(element['id'])
            tags = element.get('tags', {})
            all_node_coords[node_id] = {'lat': element['lat'], 'lon': element['lon'], 'tags': tags}
            if tags.get('railway') in NODE_RAILWAY_TAGS:
                station_nodes[node_id] = {
                    "id": node_id, "name": tags.get('name', f"Node_{node_id}"),
                    "lat": element['lat'], "lon": element['lon'],
                    "type": tags.get('railway', 'unknown')
                }
    print(f"Found {len(all_node_coords)} total nodes in the dataset.")
    print(f"Identified {len(station_nodes)} as stations, junctions, etc.")
    print("Step 2 (OSM JSON): Reconstructing tracks from 'way' elements...")
    track_segments = []
    edge_id_counter = 1
    for element in data_elements:
        if element.get('type') == 'way':
            tags = element.get('tags', {})
            if tags.get('railway') in EDGE_RAILWAY_TAGS:
                node_ids_in_way = [str(n) for n in element.get('nodes', [])]
                if len(node_ids_in_way) < 2: continue
                
                nodes_on_this_track = [{'id': node_id, 'index': i} for i, node_id in enumerate(node_ids_in_way) if node_id in station_nodes]
                if len(nodes_on_this_track) < 2: continue
                
                for i in range(len(nodes_on_this_track) - 1):
                    from_node, to_node = nodes_on_this_track[i], nodes_on_this_track[i+1]
                    if from_node['id'] == to_node['id']: continue
                    
                    segment_node_ids = node_ids_in_way[from_node['index'] : to_node['index'] + 1]
                    segment_coords = [(all_node_coords[nid]['lon'], all_node_coords[nid]['lat']) for nid in segment_node_ids if nid in all_node_coords]
                    if len(segment_coords) < 2: continue
                    
                    length_km = sum(calc_distance_km(c1[0], c1[1], c2[0], c2[1]) for c1, c2 in zip(segment_coords[:-1], segment_coords[1:]))
                    
                    usage = tags.get('usage', DEFAULT_EDGE_PROPS['usage'])
                    electrified = tags.get('electrified', 'yes' if usage == 'main' else DEFAULT_EDGE_PROPS['electrified'])
                    
                    track_segments.append({
                        "id": edge_id_counter, "from": from_node['id'], "to": to_node['id'],
                        "length_km": round(length_km, 2),
                        "maxspeed": int(tags.get('maxspeed', DEFAULT_EDGE_PROPS['maxspeed'])),
                        "gauge": tags.get('gauge', DEFAULT_EDGE_PROPS['gauge']),
                        "electrified": electrified in ['yes', 'contact_line'],
                        "tracks": int(tags.get('tracks', DEFAULT_EDGE_PROPS['tracks'])),
                        "usage": usage
                    })
                    edge_id_counter += 1
    print(f"Found {len(track_segments)} railway edges after processing.")
    return {"nodes": list(station_nodes.values()), "edges": track_segments}

def parse_geojson_data(geojson_data):
    """parse GeoJSON"""
    station_nodes = {}
    coord_lookup = {} 
    print("Step 1 (GeoJSON): Extracting all potential nodes...")
    for feature in geojson_data.get('features', []):
        props = feature.get('properties', {})
        geom = feature.get('geometry', {})
        if geom.get('type') == 'Point' and props.get('railway') in NODE_RAILWAY_TAGS:
            node_id = str(props.get('@id')).split('/')[-1]
            lon, lat = geom['coordinates']
            station_nodes[node_id] = {
                "id": node_id, "name": props.get('name', f"Node_{node_id}"),
                "lat": lat, "lon": lon,
                "type": props.get('railway', 'unknown')
            }
            coord_lookup[f"{lon:.6f},{lat:.6f}"] = node_id
            
    print(f"Found {len(station_nodes)} railway nodes.")
    print("Step 2 (GeoJSON): Reconstructing tracks from 'LineString' features...")
    track_segments = []
    edge_id_counter = 1
    for feature in geojson_data.get('features', []):
        props = feature.get('properties', {})
        geom = feature.get('geometry', {})
        if geom.get('type') == 'LineString' and props.get('railway') in EDGE_RAILWAY_TAGS:
            coordinates = geom.get('coordinates', [])
            if len(coordinates) < 2: continue
            
            nodes_on_this_track = []
            for i, coord in enumerate(coordinates):
                coord_key = f"{coord[0]:.6f},{coord[1]:.6f}"
                node_id = coord_lookup.get(coord_key)
                if node_id:
                    nodes_on_this_track.append({'id': node_id, 'index': i})
                    
            if len(nodes_on_this_track) < 2: continue
            
            for i in range(len(nodes_on_this_track) - 1):
                from_node, to_node = nodes_on_this_track[i], nodes_on_this_track[i+1]
                if from_node['id'] == to_node['id']: continue
                
                segment_coords = coordinates[from_node['index'] : to_node['index'] + 1]
                length_km = sum(calc_distance_km(c1[0], c1[1], c2[0], c2[1]) for c1, c2 in zip(segment_coords[:-1], segment_coords[1:]))
                
                usage = props.get('usage', DEFAULT_EDGE_PROPS['usage'])
                electrified = props.get('electrified', 'yes' if usage == 'main' else DEFAULT_EDGE_PROPS['electrified'])
                
                track_segments.append({
                    "id": edge_id_counter, "from": from_node['id'], "to": to_node['id'],
                    "length_km": round(length_km, 2),
                    "maxspeed": int(props.get('maxspeed', DEFAULT_EDGE_PROPS['maxspeed'])),
                    "gauge": props.get('gauge', DEFAULT_EDGE_PROPS['gauge']),
                    "electrified": electrified in ['yes', 'contact_line'],
                    "tracks": int(props.get('tracks', DEFAULT_EDGE_PROPS['tracks'])),
                    "usage": usage
                })
                edge_id_counter += 1
    print(f"Found {len(track_segments)} railway edges after processing.")
    return {"nodes": list(station_nodes.values()), "edges": track_segments}

def load_osm_data(osm_data):
    """load osm data, check format"""
    if 'elements' in osm_data:
        print("Detected raw OSM JSON format (contains 'elements' key).")
        return parse_osm_json_data(osm_data)
    elif 'features' in osm_data:
        print("Detected GeoJSON format (contains 'features' key).")
        return parse_geojson_data(osm_data)
    else:
        print("Error: Unrecognized JSON format. Expected 'elements' or 'features' key at the top level.")
        return None
