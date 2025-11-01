import random
import networkx as nx
import numpy as np
import multiprocessing
from functools import partial
from collections import defaultdict

from config import TRAIN_TYPES

# GPU check
try:
    import cugraph
    import cudf
    has_cugraph = True
except ImportError:
    has_cugraph = False

def get_default_station_info():
    return {"platforms": 4, "occupied": []}

def find_best_path(train_settings, saved_routes, g, regions, big_station_ids, main_routes, max_attempts=100, **kwargs):
    # find path
    best_path = None; best_score = -1
    for attempt in range(max_attempts):
        try:
            current_min_dist = train_settings['min_dist_km']
            if attempt > max_attempts // 2: current_min_dist = train_settings['min_dist_km'] * 0.5 

            # long trains
            if train_settings['max_dist_km'] >= 800:
                if main_routes and random.random() < 0.6:
                    start_node, end_node = random.choice(main_routes)
                else:
                    start_region = random.choice(list(regions.keys()))
                    possible_dest = [r for r, s in regions.items() if r != start_region and s]
                    if not possible_dest: continue
                    dest_region = random.choice(possible_dest)

                    start_candidates = [s for s in regions[start_region] if s in saved_routes]
                    if not start_candidates: continue
                    start_node = random.choice(start_candidates)

                    valid_dest = [(end, saved_routes[start_node][end]) for end in regions[dest_region] if end in saved_routes.get(start_node, {}) and current_min_dist <= saved_routes[start_node][end] <= train_settings['max_dist_km']]
                    if not valid_dest: continue
                    end_node = max(valid_dest, key=lambda x: x[1])[0] 

            # short trains
            else:
                pool = list(big_station_ids if train_settings['stop_behavior'] == 'major' else g.nodes)
                if len(pool) < 2: continue
                start_node = random.choice(pool)
                if start_node not in saved_routes: continue

                valid_dest = [(n, d) for n, d in saved_routes[start_node].items() if current_min_dist <= d <= train_settings['max_dist_km'] and n in pool]
                if not valid_dest: continue
                end_node = random.choice(valid_dest)[0]

            path = nx.shortest_path(g, source=start_node, target=end_node, weight='length_km')
            score = len(path) 
            if score > best_score:
                best_path = path; best_score = score
            if best_score > len(path) * 0.95: break 
        except (KeyError, nx.NetworkXNoPath, IndexError, ValueError):
            continue
    return best_path

def make_train_schedule(path, train_settings, train_id, all_tracks, big_station_ids):
    # build schedule
    if not path or len(path) < 2: return []
    schedule = []; op_start, op_end = train_settings['operating_hours']
    start_time = random.randint(op_start * 60, op_end * 60) if op_start <= op_end else (random.randint(op_start * 60, 1440) if random.random() < 0.5 else random.randint(0, op_end * 60))
    current_time = start_time
    
    for j, node_id in enumerate(path):
        is_major = node_id in big_station_ids
        
        should_stop = (
            j == 0 or j == len(path) - 1 or 
            train_settings['stop_behavior'] == 'all' or
            (train_settings['stop_behavior'] == 'mixed' and is_major and random.random() < 0.7) or 
            (train_settings['stop_behavior'] == 'major' and is_major)
        )
        
        if j > 0:
            prev_node = path[j-1]
            edge = next((e for e in all_tracks if (e['from'] == prev_node and e['to'] == node_id) or (e['from'] == node_id and e['to'] == prev_node)), None)
            if not edge: return [] 
            
            travel_time = int((edge['length_km'] / train_settings['speed_kmph']) * 60 * random.uniform(1.05, 1.15))
            current_time += travel_time
            
        if should_stop:
            arrival_time = current_time
            if j == 0: stop_duration = random.randint(5, 15) 
            elif j == len(path) - 1: stop_duration = 0 
            elif is_major: stop_duration = random.randint(3, 8)
            else: stop_duration = random.randint(1, 3)
            
            departure_time = arrival_time + stop_duration
            
            schedule.append({
                "node_id": node_id, 
                "arrival": f"{(arrival_time//60)%24:02d}:{arrival_time%60:02d}", 
                "departure": f"{(departure_time//60)%24:02d}:{departure_time%60:02d}", 
                "platform": 1 
            })
            current_time = departure_time 
            
    return schedule if len(schedule) >= 2 else [] 

def schedule_one_train_group(task_data, shared_data):
    """parallel worker"""
    category_id, count, start_id = task_data
    train_settings = TRAIN_TYPES[category_id]
    generated_trains = []

    for i in range(count):
        train_id_counter = start_id + i
        path = find_best_path(train_settings, **shared_data)
        if not path: continue

        train_id = f"T{train_id_counter:05d}"
        schedule = make_train_schedule(path, train_settings, train_id, shared_data['all_tracks'], shared_data['big_station_ids'])
        if not schedule: continue

        start_time_min = int(schedule[0]['departure'].split(':')[0]) * 60 + int(schedule[0]['departure'].split(':')[1])
        end_time_min = int(schedule[-1]['arrival'].split(':')[0]) * 60 + int(schedule[-1]['arrival'].split(':')[1])
        if end_time_min < start_time_min: end_time_min += 1440 

        total_dist = 0
        for j in range(len(path)-1):
            total_dist += next(e['length_km'] for e in shared_data['all_tracks'] if (e['from'] == path[j] and e['to'] == path[j+1]) or (e['from'] == path[j+1] and e['to'] == path[j]))

        train_record = {
            "train_id": train_id, "name": f"{train_settings['display']}-{train_id_counter:04d}",
            "category": category_id, "priority_level": train_settings['priority'],
            "speed_profile": {"max_speed_kmph": train_settings['speed_kmph'], "avg_speed_kmph": int(train_settings['speed_kmph'] * 0.85)},
            "route_info": {"total_distance_km": round(total_dist, 2), "total_stops": len(schedule), "journey_time_hours": round((end_time_min - start_time_min) / 60, 2)},
            "schedule": schedule, "visual": {"color": train_settings['color']},
            "operational": {"capacity": train_settings['capacity'], "headway_minutes": train_settings['headway_minutes']}
        }
        generated_trains.append(train_record)

    return generated_trains


class ScheduleGenerator:
    # makes schedules
    def __init__(self, all_stations, g, all_tracks):
        self.stations = all_stations; self.graph = g; self.edges = all_tracks
        self.regions = None; self.major_station_ids = None; self.saved_routes = {}
        self.station_capacity = defaultdict(get_default_station_info)

    def get_region(self, lon, lat):
        if lat > 28.0: return "north"
        if lat < 20.0: return "south"
        if lon < 77.0: return "west"
        if lon > 84.0: return "east"
        return "central"

    def setup_helpers(self):
        print("Pre-computing regional data and optimized route distances...")
        self.regions = {"north": [], "south": [], "east": [], "west": [], "central": []}
        for s in self.stations: self.regions[self.get_region(s['lon'], s['lat'])].append(s['id'])
        self.major_station_ids = {s['id'] for s in self.stations if s['type'] in ('station', 'junction', 'yard')}
        
        for station in self.stations:
            if station['type'] == 'junction': self.station_capacity[station['id']]['platforms'] = 8
            elif station['type'] == 'yard': self.station_capacity[station['id']]['platforms'] = 12
            elif station['type'] == 'station': self.station_capacity[station['id']]['platforms'] = 6
            
        self.calc_all_routes(); self.find_big_routes()
        print("Enhanced pre-computation complete.")

    def calc_all_routes(self):
        if has_cugraph:
            print("Using GPU acceleration (cuGraph) for route computation...")
            try:
                df = nx.to_pandas_edgelist(self.graph); gdf = cudf.from_pandas(df)
                G_cu = cugraph.Graph(); G_cu.from_cudf_edgelist(gdf, source='source', destination='target', edge_attr='length_km')
                major_list = list(self.major_station_ids); self.saved_routes = {}
                for i, start_node in enumerate(major_list):
                    if i % 50 == 0: print(f"  Processing major station {i+1}/{len(major_list)}...")
                    distances_df = cugraph.sssp(G_cu, source=start_node); distances_pd = distances_df.to_pandas()
                    major_distances = {row['vertex']: row['distance'] for _, row in distances_pd.iterrows() if row['vertex'] in self.major_station_ids}
                    self.saved_routes[start_node] = major_distances
                print("GPU route computation successful")
            except Exception as e:
                print(f"GPU computation failed: {e}. Using optimized CPU fallback...")
                self.calc_routes_on_cpu()
        else:
            print("Using optimized CPU computation...")
            self.calc_routes_on_cpu()

    def calc_routes_on_cpu(self):
        major_graph = self.graph.subgraph(self.major_station_ids)
        try:
            print("  Trying fast all-pairs Dijkstra...")
            self.saved_routes = dict(nx.all_pairs_dijkstra_path_length(major_graph, weight='length_km'))
        except nx.NetworkXError:
            print("  Graph not connected, using slower one-by-one method...")
            for i, start in enumerate(list(self.major_station_ids)):
                if i % 100 == 0: print(f"  Computing routes from station {i+1}/{len(self.major_station_ids)}...")
                try:
                    distances = nx.single_source_dijkstra_path_length(self.graph, start, weight='length_km')
                    self.saved_routes[start] = {k: v for k, v in distances.items() if k in self.major_station_ids}
                except nx.NodeNotFound: continue

    def find_big_routes(self):
        self.main_routes = []
        corridor_pairs = []
        for start_region in self.regions:
            for end_region in self.regions:
                if start_region != end_region:
                    start_stations = [s for s in self.regions[start_region] if s in self.major_station_ids]
                    end_stations = [s for s in self.regions[end_region] if s in self.major_station_ids]
                    if start_stations and end_stations:
                        corridor_pairs.extend([(random.choice(start_stations), random.choice(end_stations)) for _ in range(2)])
        self.main_routes = corridor_pairs[:20] 

    def ask_user_for_trains(self):
        print("\n=== Train Fleet Configuration ===")
        user_choices = {}; total_trains = 0
        for cat_id, props in TRAIN_TYPES.items():
            print(f"\n {props['display']}\n    Speed: {props['speed_kmph']} km/h | Priority: {props['priority']} | Distance: {props['min_dist_km']}-{props['max_dist_km']}km")
            
            if props['priority'] == 1: default = min(2, max(1, len(self.major_station_ids) // 50))
            elif props['priority'] == 2: default = min(5, max(2, len(self.major_station_ids) // 30))
            elif props['priority'] == 3: default = min(15, max(5, len(self.major_station_ids) // 20))
            elif props['priority'] == 4: default = min(25, max(10, len(self.major_station_ids) // 10))
            else: default = min(8, max(3, len(self.major_station_ids) // 40))
            
            while True:
                try:
                    user_input = input(f"    Number of trains (suggested: {default}): ").strip()
                    count = default if not user_input else int(user_input)
                    if count < 0: print("    Please enter a non-negative number."); continue
                    if count > 100:
                        print("    Very high count! Continue? (y/n): ", end="")
                        if input().lower() != 'y': continue
                    user_choices[cat_id] = count; total_trains += count; break
                except ValueError: print("    Invalid input. Please enter a whole number.")
                
        print(f"\nTotal trains configured: {total_trains}")
        if total_trains > 200: print("Large fleet detected. Optimization will be applied.")
        return user_choices

    def make_all_schedules(self, user_choices):
        total_train_count = sum(user_choices.values())

        if total_train_count > 500 and multiprocessing.cpu_count() > 1:
            print(f"\nDetected large fleet ({total_train_count} trains). Using high-performance parallel scheduling...")

            tasks = []
            train_id_counter = 1
            for category_id, count in user_choices.items():
                if count == 0: continue
                chunk_size = 100 
                for i in range(0, count, chunk_size):
                    actual_chunk_size = min(chunk_size, count - i)
                    tasks.append((category_id, actual_chunk_size, train_id_counter))
                    train_id_counter += actual_chunk_size

            shared_data = {
                'saved_routes': self.saved_routes, 'g': self.graph, 'all_tracks': self.edges,
                'regions': self.regions, 'big_station_ids': self.major_station_ids,
                'main_routes': self.main_routes
            }

            worker_func = partial(schedule_one_train_group, shared_data=shared_data)

            with multiprocessing.Pool() as pool:
                results = pool.map(worker_func, tasks)

            train_list = [train for sublist in results for train in sublist] 

        else: 
            print("\nGenerating optimized train schedules (sequential mode)...")
            train_list = []
            train_id_counter = 1
            for category_id, count in sorted(user_choices.items(), key=lambda x: TRAIN_TYPES[x[0]]['priority']):
                if count == 0: continue
                props = TRAIN_TYPES[category_id]
                print(f"Scheduling {count} {props['display']} trains...")
                successful = 0
                for _ in range(count):
                    path = find_best_path(props, self.saved_routes, self.graph, self.regions, self.major_station_ids, self.main_routes)
                    if not path: continue

                    train_id = f"T{train_id_counter:05d}"
                    schedule = make_train_schedule(path, props, train_id, self.edges, self.major_station_ids)
                    if not schedule: continue

                    start_time_min = int(schedule[0]['departure'].split(':')[0]) * 60 + int(schedule[0]['departure'].split(':')[1])
                    end_time_min = int(schedule[-1]['arrival'].split(':')[0]) * 60 + int(schedule[-1]['arrival'].split(':')[1])
                    if end_time_min < start_time_min: end_time_min += 1440
                    
                    total_dist = sum(next(e['length_km'] for e in self.edges if (e['from'] == path[i] and e['to'] == path[i+1]) or (e['from'] == path[i+1] and e['to'] == path[i])) for i in range(len(path)-1))

                    train_list.append({"train_id": train_id, "name": f"{props['display']}-{train_id_counter:04d}", "category": category_id, "priority_level": props['priority'], "speed_profile": {"max_speed_kmph": props['speed_kmph'], "avg_speed_kmph": int(props['speed_kmph'] * 0.85)}, "route_info": {"total_distance_km": round(total_dist, 2), "total_stops": len(schedule), "journey_time_hours": round((end_time_min - start_time_min) / 60, 2)}, "schedule": schedule, "visual": {"color": props['color']}, "operational": {"capacity": props['capacity'], "headway_minutes": props['headway_minutes']}})
                    train_id_counter += 1
                    successful += 1
                if successful < count: print(f"    Only scheduled {successful}/{count} trains due to pathfinding constraints")

        self.print_summary(train_list, user_choices)
        return train_list

    def print_summary(self, train_list, user_choices):
        print("\n" + "="*60 + "\n TRAIN SCHEDULING OPTIMIZATION SUMMARY\n" + "="*60)
        total_trains = len(train_list)
        category_stats = defaultdict(int)
        for train in train_list: category_stats[train['category']] += 1
        print(f"Total trains scheduled: {total_trains}")
        print("\nBy Category:")
        for cat_id, count in sorted(user_choices.items()):
            props = TRAIN_TYPES[cat_id]
            actual_count = category_stats[cat_id]
            print(f"    {props['display']:<25}: {actual_count}/{count} scheduled")
        if train_list:
            distances = [t['route_info']['total_distance_km'] for t in train_list]
            print(f"\nDistance Stats:\n    Avg: {sum(distances)/len(distances):.1f} km, Min: {min(distances):.1f} km, Max: {max(distances):.1f} km")
        print("="*60)
