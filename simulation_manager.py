import simpy
import networkx as nx
import numpy as np
import multiprocessing
import threading
import matplotlib.pyplot as plt
import random

# GPU check
try:
    from numba import cuda
    use_gpu = cuda.is_available()
except ImportError:
    use_gpu = False

# Local imports
from simulation_components import Train, add_extra_features
from visualizer import start_visualizer, show_stats_dashboard


if use_gpu:
    @cuda.jit
    def update_positions_kernel(current_time, start_x, start_y, end_x, end_y, start_times, travel_times, out_x, out_y):
        # GPU code
        idx = cuda.grid(1)
        if idx < start_x.size:
            if start_times[idx] > 0 and travel_times[idx] > 0:
                end_time = start_times[idx] + travel_times[idx]
                if start_times[idx] <= current_time < end_time:
                    progress = (current_time - start_times[idx]) / travel_times[idx]
                    out_x[idx] = start_x[idx] + (end_x[idx] - start_x[idx]) * progress
                    out_y[idx] = start_y[idx] + (end_y[idx] - start_y[idx]) * progress
                elif current_time >= end_time:
                    out_x[idx], out_y[idx] = end_x[idx], end_y[idx]
else:
    def update_positions_kernel(*args): pass 

class SimulationManager:
    # simulation manager
    def __init__(self, data, mp_manager):
        self.full_data = data; self.data = data['railway_system']
        self.env = simpy.Environment() 
        self.nodes, self.tracks, self.train_objects, self.network_graph = {}, {}, {}, nx.Graph()
        
        self.manager = mp_manager
        self.train_positions = mp_manager.dict() 
        self.logs = mp_manager.list() 
        self.stats = mp_manager.dict() 
        self.simulation_running = mp_manager.Value('b', True) 
        self.sim_time = mp_manager.Value('d', 0.0) 
        self.node_traffic = mp_manager.dict() 
        self.train_states = mp_manager.dict() 
        self.track_occupancy = mp_manager.dict() 
        
        self.make_the_network()
        
        self.train_map = {train['train_id']: i for i, train in enumerate(self.data['trains'])}
        self.num_trains_total = len(self.data['trains'])
        
        if use_gpu and self.num_trains_total > 0: self.setup_gpu_memory()
        
        self.make_the_trains()

    def setup_gpu_memory(self):
        # GPU memory setup
        self.h_start_x = np.zeros(self.num_trains_total, dtype=np.float32); self.h_start_y = np.zeros(self.num_trains_total, dtype=np.float32)
        self.h_end_x = np.zeros(self.num_trains_total, dtype=np.float32); self.h_end_y = np.zeros(self.num_trains_total, dtype=np.float32)
        self.h_start_times = np.zeros(self.num_trains_total, dtype=np.float32); self.h_travel_times = np.zeros(self.num_trains_total, dtype=np.float32)
        self.h_out_x = np.zeros(self.num_trains_total, dtype=np.float32); self.h_out_y = np.zeros(self.num_trains_total, dtype=np.float32)
        
        self.d_start_x, self.d_start_y = cuda.to_device(self.h_start_x), cuda.to_device(self.h_start_y)
        self.d_end_x, self.d_end_y = cuda.to_device(self.h_end_x), cuda.to_device(self.h_end_y)
        self.d_start_times, self.d_travel_times = cuda.to_device(self.h_start_times), cuda.to_device(self.h_travel_times)
        self.d_out_x, self.d_out_y = cuda.to_device(self.h_out_x), cuda.to_device(self.h_out_y)

    def make_the_network(self):
        # load network
        for s_data in self.data['stations']:
            s_id = s_data['id']
            self.nodes[s_id] = {
                'type': 'station',
                'data': s_data, 
                'platforms': simpy.PriorityResource(self.env, capacity=random.randint(2, 8)), 
                'resource': simpy.PriorityResource(self.env, capacity=1), 
                'pos': (s_data['screen_x'], s_data['screen_y'])
            }
            self.network_graph.add_node(s_id, pos=(s_data['screen_x'], s_data['screen_y']), geo_pos=(s_data['lon'], s_data['lat']), label=s_data['name'], type=s_data['type'])
            self.node_traffic[s_id] = 0
            
        for t_data in self.data['tracks']:
            t_id, f_node, t_node = t_data['id'], t_data['from'], t_data['to']
            self.tracks[t_id] = {
                'data': t_data, 
                'signal': simpy.PriorityResource(self.env, capacity=1), 
                'failed': False, 
                'under_maintenance': False
            }
            self.network_graph.add_edge(f_node, t_node, id=t_id)
            self.track_occupancy[t_id] = None 

    def make_the_trains(self):
        # create trains
        for train_data in self.data['trains']:
            t_id = train_data['train_id']
            self.train_objects[t_id] = Train(self, train_data) 
            self.train_positions[t_id] = (0, 0, None, 0.0) 
            self.train_states[t_id] = ("Scheduled", 0.0) 

    def log_message(self, message):
        # log func
        log_entry = f"[{int(self.env.now):04d}] {message}"
        print(log_entry); self.logs.append(log_entry)
        if len(self.logs) > 30: self.logs.pop(0) 

    def record_stat(self, category, key, value):
        # record stats
        if category not in self.stats: self.stats[category] = self.manager.dict()
        if key not in self.stats[category]: self.stats[category][key] = self.manager.list()
        self.stats[category][key].append(value)

    def update_sim_state_gpu(self):
        # update state (GPU)
        threads = 256; blocks = (self.num_trains_total + (threads - 1)) // threads
        while True:
            self.sim_time.value = self.env.now 
            
            for s_id, node in self.nodes.items(): self.node_traffic[s_id] = len(node['resource'].queue)
            for t_id, train in self.train_objects.items(): self.train_states[t_id] = (train.status, train.delay)
            
            update_positions_kernel[blocks, threads](self.env.now, self.d_start_x, self.d_start_y, self.d_end_x, self.d_end_y, self.d_start_times, self.d_travel_times, self.d_out_x, self.d_out_y)
            
            self.d_out_x.copy_to_host(self.h_out_x); self.d_out_y.copy_to_host(self.h_out_y)
            
            for train_id, idx in self.train_map.items(): self.train_positions[train_id] = (self.h_out_x[idx], self.h_out_y[idx], None, 0.0)
            
            yield self.env.timeout(1) 

    def update_sim_state_cpu(self):
        # update state (CPU)
        while True:
            self.sim_time.value = self.env.now
            for s_id, node in self.nodes.items(): self.node_traffic[s_id] = len(node['resource'].queue)
            for t_id, train in self.train_objects.items(): self.train_states[t_id] = (train.status, train.delay)
            yield self.env.timeout(1) 

    def random_signal_failure(self, mean_failure_interval=120, mean_repair_time=10):
        """random failures"""
        while True:
            yield self.env.timeout(random.expovariate(1.0 / mean_failure_interval))
            if not self.tracks: continue
            track_id, track = random.choice(list(self.tracks.items()))
            if not track['failed'] and track['signal'].count == 1: 
                track['failed'] = True
                self.log_message(f"Signal FAILURE on track {track_id}.")
                yield self.env.timeout(random.expovariate(1.0 / mean_repair_time))
                track['failed'] = False
                self.log_message(f"Signal on track {track_id} REPAIRED.")

    def update_gpu_train_pos(self, train_id, start_pos, end_pos, start_time, travel_time):
        # update GPU pos
        idx = self.train_map[train_id]
        self.h_start_x[idx], self.h_start_y[idx] = start_pos; self.h_end_x[idx], self.h_end_y[idx] = end_pos
        self.h_start_times[idx], self.h_travel_times[idx] = start_time, travel_time
        self.h_out_x[idx], self.h_out_y[idx] = start_pos 
        
        cuda.to_device(self.h_start_x, to=self.d_start_x); cuda.to_device(self.h_start_y, to=self.d_start_y)
        cuda.to_device(self.h_end_x, to=self.d_end_x); cuda.to_device(self.h_end_y, to=self.d_end_y)
        cuda.to_device(self.h_start_times, to=self.d_start_times); cuda.to_device(self.h_travel_times, to=self.d_travel_times)

    def start_simulation(self, until=1440):
        # START SIM
        self.log_message(f"'{self.data['metadata']['name']}' starting.")

        add_extra_features(self)

        if use_gpu and self.num_trains_total > 0: 
            self.log_message("CUDA backend is active."); self.env.process(self.update_sim_state_gpu())
        else: 
            self.log_message("Running on CPU backend."); self.env.process(self.update_sim_state_cpu())

        self.env.process(self.random_signal_failure()) 

        shutdown_event = multiprocessing.Event()
        vis_args = (self.full_data, self.network_graph, self.train_positions, self.simulation_running, self.logs, self.sim_time, self.train_states, self.track_occupancy)
        vis_process = multiprocessing.Process(target=start_visualizer, args=vis_args)
        dash_process = multiprocessing.Process(target=show_stats_dashboard, args=(self.stats, shutdown_event))
        
        vis_process.start(); dash_process.start()
        
        # run sim in thread
        sim_thread = threading.Thread(target=lambda: self.env.run(until=until)); sim_thread.start()
        
        while sim_thread.is_alive():
            if not vis_process.is_alive(): break 
            sim_thread.join(timeout=0.1)
            
        if not vis_process.is_alive(): self.log_message("Visualization closed. Shutting down.")
        else: self.log_message("Simulation finished. Closing visualization."); self.simulation_running.value = False; vis_process.join(2)
        
        shutdown_event.set()
        if dash_process.is_alive(): dash_process.terminate(); dash_process.join(1)
        
        self.draw_network_map(); self.log_message("Shutdown complete.")

    def draw_network_map(self):
        # final map plot
        print("Generating final network map...")
        plt.figure("Final Network Map", figsize=(15, 10))
        pos = nx.get_node_attributes(self.network_graph, 'geo_pos') 
        labels = {nid: data.get('label', nid) for nid, data in self.network_graph.nodes(data=True)}
        nx.draw_networkx(self.network_graph, pos, labels=labels, with_labels=False, node_size=10, font_size=8, width=0.5)
        plt.title("Parsed Railway Network"); plt.xlabel("Longitude"); plt.ylabel("Latitude"); plt.grid(True); plt.show()
