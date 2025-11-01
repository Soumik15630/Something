import json
import math
import networkx as nx
import simpy
import matplotlib.pyplot as plt
import multiprocessing
import threading
import random
import numpy as np
import os
import copy

# My local files
from config import TRAIN_TYPES
from utils import convert_geo_to_screen, reset_train_ids
from osm_parser import load_osm_data
from network_generator import make_fake_tracks
from scheduler import ScheduleGenerator, has_cugraph
from simulation_manager import SimulationManager, use_gpu


# --- MAIN ---
if __name__ == "__main__":
    if use_gpu: print("CUDA is available and will be used for acceleration.")
    else: print("CUDA not available. The simulation will run on the CPU.")
    if has_cugraph: print("cuGraph is available for GPU route planning.")

    map_filename = "india.geojson" 
    print(f"\nAutomatically loading map data from: {map_filename}")

    map_file_data = None
    try:
        with open(map_filename, 'r', encoding='utf-8') as f:
            map_file_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Map file not found. Make sure '{map_filename}' is in the same directory as the script.")
        exit()
    except json.JSONDecodeError:
        print(f"Error: Could not parse JSON in {map_filename}. The file might be corrupted.")
        exit()

    loaded_data = load_osm_data(map_file_data)
    if not loaded_data or not loaded_data['nodes']:
        print("Failed to parse railway nodes from the map file. Exiting."); exit()

    station_list = loaded_data['nodes']
    tracks_from_file = loaded_data['edges']

    # check for bad map data
    if len(station_list) > 100 and len(tracks_from_file) < len(station_list) / 2:
        print(f"Detected a fragmented network ({len(station_list)} nodes, {len(tracks_from_file)} edges).")
        print("   Running generator to create a new, connected track layout...")
        final_track_list = make_fake_tracks(station_list)
    else:
        print("Found a seemingly connected network. Using tracks from file.")
        final_track_list = tracks_from_file

    print("\nMapping geographic coordinates to screen space...")
    convert_geo_to_screen(station_list)

    g = nx.Graph()
    for s in station_list: g.add_node(s['id'], geo_pos=(s['lon'], s['lat']))
    for t in final_track_list: g.add_edge(t['from'], t['to'], length_km=t['length_km'])

    # Load/generate schedules
    schedule_filename = 'schedules.json'
    train_schedule_list = []

    if os.path.exists(schedule_filename):
        print(f"\nFound existing schedule file: {schedule_filename}. Loading schedules...")
        try:
            with open(schedule_filename, 'r') as f:
                trains_from_file = json.load(f)
            train_schedule_list = reset_train_ids(trains_from_file)
            print(f"{len(train_schedule_list)} schedules loaded and train IDs have been regenerated.")
        except Exception as e:
            print(f"   Could not load schedules.json: {e}. Will generate new ones.")
            os.remove(schedule_filename) 
            train_schedule_list = []

    if not train_schedule_list: 
        print("\nNo schedule file found. Generating new schedules...")
        sched_generator = ScheduleGenerator(station_list, g, final_track_list)
        sched_generator.setup_helpers() 
        train_counts = sched_generator.ask_user_for_trains() 
        train_schedule_list = sched_generator.make_all_schedules(train_counts) 

        if train_schedule_list:
            print(f"\nSaving {len(train_schedule_list)} generated schedules to {schedule_filename} for future use...")
            try:
                with open(schedule_filename, 'w') as f:
                    json.dump(train_schedule_list, f, indent=4)
                print("Schedules saved.")
            except Exception as e:
                print(f"   Could not save schedules: {e}")

    if not train_schedule_list:
        print("\nNo trains were generated or loaded. This can happen if the map is too small or disconnected."); exit()

    print(f"\nSuccessfully prepared {len(train_schedule_list)} trains. Preparing simulation...")
    
    # final data prep
    final_sim_data = {
        "railway_system": {
            "metadata": {"name": "OSM-Based Railway Simulation"},
            "stations": station_list, 
            "tracks": final_track_list, 
            "trains": train_schedule_list
        }
    }
    
    # start sim
    with multiprocessing.Manager() as mp_manager:
        my_sim = SimulationManager(final_sim_data, mp_manager)
        my_sim.start_simulation(until=24 * 60)
