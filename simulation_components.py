import random
import networkx as nx
from enum import Enum
from collections import defaultdict

from config import WeatherTypes
from utils import convert_time_to_mins

# GPU check
try:
    from numba import cuda
    use_gpu = cuda.is_available()
except ImportError:
    use_gpu = False

# EXTRA FEATURES

class WeatherSim:
    # weather
    def __init__(self, sim_env, sim_manager):
        self.env = sim_env
        self.railway_system = sim_manager
        self.current_weather = WeatherTypes.CLEAR
        self.weather_speed_factors = {
            WeatherTypes.CLEAR: 1.0, WeatherTypes.RAIN: 0.85,
            WeatherTypes.FOG: 0.6, WeatherTypes.STORM: 0.4,
            WeatherTypes.HEAT_WAVE: 0.9, WeatherTypes.CYCLONE: 0.2
        }

    def weather_updater(self):
        # change weather
        while True:
            yield self.env.timeout(random.randint(60, 180)) 
            old_weather = self.current_weather
            self.current_weather = random.choice(list(WeatherTypes))
            if old_weather != self.current_weather:
                self.railway_system.log_message(f"Weather changed: {old_weather.value} -> {self.current_weather.value}")

class PassengerSim:
    # passengers
    def __init__(self, sim_env, sim_manager):
        self.env = sim_env
        self.railway_system = sim_manager
        self.station_passenger_counts = defaultdict(int) 
        self.peak_hours = [(6, 10), (17, 21)] 

    def passenger_generator(self):
        # new passengers
        while True:
            current_hour = (self.env.now // 60) % 24
            is_peak = any(start <= current_hour <= end for start, end in self.peak_hours)
            peak_multiplier = 2.5 if is_peak else 1.0
            
            for station_id in self.railway_system.nodes.keys():
                station_type = self.railway_system.nodes[station_id]['data']['type']
                if station_type == 'station': base_rate = 15
                elif station_type == 'junction': base_rate = 25
                else: base_rate = 5
                
                passenger_count = int(base_rate * peak_multiplier * random.uniform(0.5, 1.5))
                self.station_passenger_counts[station_id] += passenger_count
                
            yield self.env.timeout(10) 

class TrainCrew:
    # crew
    def __init__(self, crew_id, crew_type, max_duty_hours=12):
        self.crew_id = crew_id; self.crew_type = crew_type
        self.is_available = True; self.current_train = None
        self.rest_required = False; self.fatigue_level = 0

class CrewScheduler:
    # crew manager
    def __init__(self, sim_env, sim_manager):
        self.env = sim_env; self.railway_system = sim_manager
        self.crew_pools = {'driver': [], 'guard': []}
        self.crew_assignments = {} 
        self.generate_crew_members()

    def generate_crew_members(self):
        num_trains = len(self.railway_system.data['trains'])
        for crew_type in self.crew_pools.keys():
            crew_count = max(int(num_trains * 1.5), 10) 
            for i in range(crew_count):
                self.crew_pools[crew_type].append(TrainCrew(f"{crew_type}_{i:03d}", crew_type))

    def assign_crew_to_train(self, train_id):
        assigned_crew = {}
        for crew_type in ['driver', 'guard']:
            available_crew = [c for c in self.crew_pools[crew_type] if c.is_available and not c.rest_required]
            if not available_crew:
                self.railway_system.log_message(f"No available {crew_type} for train {train_id}! Train delayed.")
                return None 
            
            crew_member = min(available_crew, key=lambda c: c.fatigue_level) 
            crew_member.is_available = False; crew_member.current_train = train_id
            assigned_crew[crew_type] = crew_member
            
        self.crew_assignments[train_id] = assigned_crew
        return assigned_crew

    def release_crew_from_train(self, train_id):
        if train_id in self.crew_assignments:
            for crew_member in self.crew_assignments[train_id].values():
                crew_member.is_available = True; crew_member.current_train = None
                crew_member.fatigue_level = max(0, crew_member.fatigue_level - 2) 
            del self.crew_assignments[train_id]

class TrackMaintenance:
    # maintenance
    def __init__(self, sim_env, sim_manager):
        self.env = sim_env; self.railway_system = sim_manager
        self.track_health = {track_id: 100.0 for track_id in sim_manager.tracks.keys()}
        self.maintenance_windows = {}

    def track_degradation(self):
        # track wear
        while True:
            for track_id, track_data in self.railway_system.tracks.items():
                weather_factor = 1.0
                if hasattr(self.railway_system, 'environment'):
                    if self.railway_system.environment.current_weather in [WeatherTypes.RAIN, WeatherTypes.STORM]:
                        weather_factor = 1.5 
                
                degradation = random.uniform(0.1, 0.3) * weather_factor
                self.track_health[track_id] = max(0, self.track_health[track_id] - degradation)
                
                if self.track_health[track_id] < 30 and track_id not in self.maintenance_windows:
                    self.schedule_track_maintenance(track_id)
                    
            yield self.env.timeout(60) 

    def schedule_track_maintenance(self, track_id):
        maintenance_duration = random.randint(120, 480) 
        self.maintenance_windows[track_id] = self.env.now + maintenance_duration
        self.railway_system.tracks[track_id]['under_maintenance'] = True
        self.railway_system.log_message(f"Track {track_id} under maintenance for {maintenance_duration} minutes")
        self.env.process(self.complete_maintenance(track_id, maintenance_duration))

    def complete_maintenance(self, track_id, duration):
        yield self.env.timeout(duration)
        self.track_health[track_id] = 100.0 
        self.railway_system.tracks[track_id]['under_maintenance'] = False
        if track_id in self.maintenance_windows:
            del self.maintenance_windows[track_id]
        self.railway_system.log_message(f"Maintenance completed on track {track_id}")

class EmergencySimulator:
    # emergencies
    def __init__(self, sim_env, sim_manager):
        self.env = sim_env; self.railway_system = sim_manager
        self.emergency_types = ['medical_emergency', 'fire', 'technical_failure']
        self.active_emergencies = {}

    def random_emergency_generator(self):
        while True:
            yield self.env.timeout(random.randint(300, 1200)) 
            emergency_type = random.choice(self.emergency_types)
            
            active_trains = [tid for tid, train in self.railway_system.train_objects.items() if train.status not in ['Finished', 'Scheduled']]
            if not active_trains: continue
            
            location = random.choice(active_trains)
            self.handle_emergency(emergency_type, 'train', location)

    def handle_emergency(self, emergency_type, location_type, location):
        self.railway_system.log_message(f"EMERGENCY: {emergency_type} at {location_type} {location}")
        if location_type == 'train' and location in self.railway_system.train_objects:
            train = self.railway_system.train_objects[location]
            train.emergency_stop = True 
            train.status = f"Emergency Stop: {emergency_type}"
            self.env.process(self.resolve_emergency(location))

    def resolve_emergency(self, location):
        yield self.env.timeout(random.randint(15, 60)) 
        if location in self.railway_system.train_objects:
            train = self.railway_system.train_objects[location]
            train.emergency_stop = False 
            train.status = "Resuming after emergency"
        self.railway_system.log_message(f"Emergency resolved at {location}")

class FuelManager:
    # fuel
    def __init__(self, sim_env, sim_manager):
        self.env = sim_env; self.railway_system = sim_manager
        self.train_fuel_levels = {} 
        self.power_grid_status = 100.0 

    def monitor_fuel_consumption(self):
        while True:
            for train_id, train in self.railway_system.train_objects.items():
                if train_id not in self.train_fuel_levels:
                    self.train_fuel_levels[train_id] = random.uniform(70, 100)
                
                if train.status.startswith("En route"):
                    self.train_fuel_levels[train_id] -= random.uniform(0.1, 0.3)
                    if self.train_fuel_levels[train_id] < 20:
                        train.low_fuel = True 
                        
            yield self.env.timeout(5) 

class VIPTrainHandler:
    # VIP trains
    def __init__(self, sim_env, sim_manager):
        self.env = sim_env; self.railway_system = sim_manager; self.vip_trains = {}

    def designate_vip_train(self, train_id, vip_level="standard"):
        if train_id in self.railway_system.train_objects:
            train = self.railway_system.train_objects[train_id]
            train.vip_passenger = True; train.priority = 0 
            self.vip_trains[train_id] = {'vip_level': vip_level}
            self.railway_system.log_message(f"VIP designation: Train {train_id} elevated to VIP status")

class Train:
    # TRAIN CLASS
    def __init__(self, sim_manager, train_data):
        self.system, self.env, self.data = sim_manager, sim_manager.env, train_data
        self.id = train_data['train_id']; self.priority = train_data['priority_level']; self.schedule = train_data['schedule']
        self.delay = 0; self.status = "Scheduled"; self.emergency_stop = False
        self.low_fuel = False; self.power_reduced = False; self.crew_assigned = None
        self.passenger_load = 0; self.is_electric = random.choice([True, False])
        self.max_passengers = train_data['operational']['capacity']
        self.vip_passenger = False
        
        if self.schedule:
            self.next_stop_id = self.schedule[0]['node_id']
            self.env.process(self.start_driving()) 

    def start_driving(self):
        if not self.schedule: return 
        
        if hasattr(self.system, 'crew_manager'):
            self.crew_assigned = self.system.crew_manager.assign_crew_to_train(self.id)
            if not self.crew_assigned:
                self.status = "Waiting for crew"
                wait_time = 10 if self.priority > 1 else 5
                yield self.env.timeout(wait_time)
                self.crew_assigned = self.system.crew_manager.assign_crew_to_train(self.id)
                if not self.crew_assigned:
                    self.status = "Cancelled - No crew"; return 

        start_time_min = convert_time_to_mins(self.schedule[0]['departure'])
        if self.env.now < start_time_min:
            yield self.env.timeout(start_time_min - self.env.now)
            
        self.system.log_message(f"Train {self.id} starting.")
        
        # find full path
        try:
            full_path = nx.shortest_path(self.system.network_graph, source=self.schedule[0]['node_id'], target=self.schedule[-1]['node_id'])
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            self.system.log_message(f"ERROR: No path for {self.id}"); return

        scheduled_stops = {s['node_id'] for s in self.schedule}
        
        for i in range(len(full_path) - 1):
            if self.emergency_stop:
                self.status = "Emergency Stop"
                while self.emergency_stop: yield self.env.timeout(1) 

            from_node, to_node = full_path[i], full_path[i+1]
            yield self.env.process(self.move_train_one_segment(from_node, to_node))
            
            if to_node in scheduled_stops:
                yield self.env.process(self.stop_at_station(to_node))

        if hasattr(self.system, 'crew_manager'):
            self.system.crew_manager.release_crew_from_train(self.id)
        self.status = "Finished"; self.system.log_message(f"Train {self.id} finished.")

    def move_train_one_segment(self, from_node_id, to_node_id):
        # move one segment
        edge = self.system.network_graph.get_edge_data(from_node_id, to_node_id)
        if not edge: return
        track_id = edge['id']
        track_info = self.system.tracks[track_id]

        if track_info.get('under_maintenance', False):
            self.status = f"Rerouting: Track {track_id} under maintenance"
            yield self.env.timeout(random.randint(5, 15)) 
            return

        # request next junction
        self.status = f"Awaiting clearance for {self.system.nodes[to_node_id]['data']['name']}"
        with self.system.nodes[to_node_id]['resource'].request(priority=self.priority) as req:
            yield req

        while track_info['failed']:
            self.status = f"Held at Red Signal (Track {track_id})"
            yield self.env.timeout(1)

        # request track
        self.status = f"Waiting for Signal (Track {track_id})"
        with track_info['signal'].request(priority=self.priority) as req:
            yield req
            self.status = f"En route to {self.system.nodes[to_node_id]['data']['name']}"
            self.system.track_occupancy[track_id] = self.id 

            # calc travel time
            base_speed = min(track_info['data']['maxspeed'], self.data['speed_profile']['max_speed_kmph'])
            weather_factor = self.system.environment.weather_speed_factors.get(self.system.environment.current_weather, 1.0)
            actual_speed = base_speed * weather_factor
            travel_time = (track_info['data']['length_km'] / actual_speed) * 60 if actual_speed > 0 else float('inf')

            s_pos, e_pos = self.system.nodes[from_node_id]['pos'], self.system.nodes[to_node_id]['pos']
            
            if use_gpu and self.system.num_trains_total > 0:
                self.system.update_gpu_train_pos(self.id, s_pos, e_pos, self.env.now, travel_time)
                yield self.env.timeout(travel_time)
                self.system.update_gpu_train_pos(self.id, e_pos, e_pos, 0, 0)
            else:
                # CPU move
                start_cpu, end_cpu = self.env.now, self.env.now + travel_time
                while self.env.now < end_cpu:
                    prog = (self.env.now - start_cpu) / travel_time if travel_time > 0 else 1
                    curr_x, curr_y = s_pos[0] + (e_pos[0] - s_pos[0]) * prog, s_pos[1] + (e_pos[1] - s_pos[1]) * prog
                    self.system.train_positions[self.id] = (curr_x, curr_y, track_id, prog)
                    yield self.env.timeout(1)
                self.system.train_positions[self.id] = (e_pos[0], e_pos[1], track_id, 1.0)

            self.system.track_occupancy[track_id] = None 

    def stop_at_station(self, station_id):
        # stop at station
        stop_info = next((s for s in self.schedule if s['node_id'] == station_id), None)
        if not stop_info: return 
        
        self.status = f"Arriving at {station_id}"
        
        self.delay = self.env.now - convert_time_to_mins(stop_info['arrival'])
        self.system.record_stat('delay', 'all_delays', self.delay)

        # get platform
        with self.system.nodes[station_id]['platforms'].request(priority=self.priority) as req:
            yield req
            self.status = f"At {station_id}"

            alighting = int(self.passenger_load * random.uniform(0.1, 0.3)) 
            self.passenger_load -= alighting
            available_seats = self.max_passengers - self.passenger_load
            station_demand = min(self.system.passenger_demand.station_passenger_counts.get(station_id, 0), available_seats)
            self.passenger_load += station_demand
            self.system.passenger_demand.station_passenger_counts[station_id] -= station_demand

            scheduled_dep = convert_time_to_mins(stop_info['departure'])
            dwell_time = self.env.now - convert_time_to_mins(stop_info['arrival'])
            self.system.record_stat('platform_dwell', station_id, dwell_time)

            if self.env.now < scheduled_dep:
                yield self.env.timeout(scheduled_dep - self.env.now)

            self.system.log_message(f"Train {self.id} departing from {station_id}")
        
def print_report_every_while(railway_system):
    # periodic report
    while True:
        yield railway_system.env.timeout(240) 
        report_time = railway_system.env.now
        railway_system.log_message(f"\n--- OPERATIONAL REPORT (Time: {int(report_time//60):02d}:{int(report_time%60):02d}) ---")
        if hasattr(railway_system, 'environment'):
            railway_system.log_message(f"Weather: {railway_system.environment.current_weather.value}")
        
        train_statuses = defaultdict(int)
        for train in railway_system.train_objects.values():
            train_statuses[train.status.split()[0]] += 1
        railway_system.log_message(f"Fleet Status: {dict(train_statuses)}")
        
        if hasattr(railway_system, 'emergency_manager') and hasattr(railway_system.emergency_manager, 'active_emergencies'):
            railway_system.log_message(f"Active Emergencies: {len(railway_system.emergency_manager.active_emergencies)}")
        railway_system.log_message("--- END REPORT ---\n")

def add_extra_features(railway_system):
    # start extra features
    railway_system.environment = WeatherSim(railway_system.env, railway_system)
    railway_system.env.process(railway_system.environment.weather_updater())
    
    railway_system.passenger_demand = PassengerSim(railway_system.env, railway_system)
    railway_system.env.process(railway_system.passenger_demand.passenger_generator())
    
    railway_system.crew_manager = CrewScheduler(railway_system.env, railway_system)
    
    railway_system.maintenance = TrackMaintenance(railway_system.env, railway_system)
    railway_system.env.process(railway_system.maintenance.track_degradation())
    
    railway_system.emergency_manager = EmergencySimulator(railway_system.env, railway_system)
    railway_system.env.process(railway_system.emergency_manager.random_emergency_generator())
    
    railway_system.energy_manager = FuelManager(railway_system.env, railway_system)
    railway_system.env.process(railway_system.energy_manager.monitor_fuel_consumption())
    
    railway_system.vip_manager = VIPTrainHandler(railway_system.env, railway_system)
    
    railway_system.env.process(print_report_every_while(railway_system))
    
    railway_system.log_message("All real-life simulation enhancements integrated successfully!")
