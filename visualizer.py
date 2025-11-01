import tkinter as tk
from tkinter import font
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
import pandas as pd

from config import INDIA_OUTLINE_GEO

def show_stats_dashboard(sim_stats, shutdown_event):
    # live charts
    fig, axes = plt.subplots(2, 2, figsize=(15, 10)); fig.suptitle('Live Simulation Dashboard', fontsize=16)
    def animate(i):
        if shutdown_event.is_set(): plt.close('all'); return
        stats_copy = {}
        try:
            for key, value in sim_stats.items(): stats_copy[key] = {sub_key: list(sub_value) for sub_key, sub_value in value.items()}
        except (EOFError, BrokenPipeError): return 
        
        for ax in axes.flat: ax.clear() 
        
        delays = stats_copy.get('delay', {}).get('all_delays', [])
        if delays: sns.histplot(delays, kde=True, ax=axes[0, 0], color='purple')
        axes[0, 0].set_title('Arrival Delay Distribution (minutes)'); axes[0, 0].set_xlabel('Delay (min)')
        
        junction_waits = stats_copy.get('junction_wait', {})
        if junction_waits:
            df = pd.DataFrame([(j, w) for j, waits in junction_waits.items() for w in waits], columns=['j', 'w'])
            sns.boxplot(x='j', y='w', data=df, ax=axes[0, 1]); axes[0, 1].tick_params(axis='x', rotation=90)
        axes[0, 1].set_title('Node Wait Times'); axes[0, 1].set_ylabel('Wait Time (min)')
        
        platform_dwells = stats_copy.get('platform_dwell', {})
        if platform_dwells:
            df = pd.DataFrame([(s, d) for s, dwells in platform_dwells.items() for d in dwells], columns=['s', 'd'])
            sns.violinplot(x='s', y='d', data=df, ax=axes[1, 0], palette='viridis'); axes[1, 0].tick_params(axis='x', rotation=90)
        axes[1, 0].set_title('Platform Dwell Times (min)')
        
        if junction_waits:
            avg_waits = {j: sum(w)/len(w) for j, w in junction_waits.items() if w}
            if avg_waits:
                df_map = pd.DataFrame.from_dict(avg_waits, orient='index', columns=['avg_wait'])
                sns.heatmap(df_map, ax=axes[1, 1], cmap='YlOrRd', annot=True, fmt=".1f")
        axes[1, 1].set_title('Avg Wait Time at Nodes'); plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
    ani = animation.FuncAnimation(fig, animate, interval=2000, save_count=50); plt.show()


class SimVisualizer:
    # Tkinter window
    def __init__(self, root, data_for_sim, main_graph, train_pos_dict, is_sim_running, log_messages, current_sim_time, train_status_dict, occupied_tracks):
        self.root = root; self.sim_data = data_for_sim; self.network_graph = main_graph; self.train_positions = train_pos_dict
        self.simulation_running = is_sim_running; self.logs = log_messages; self.sim_time = current_sim_time; self.train_states = train_status_dict
        self.track_occupancy = occupied_tracks
        
        self.BG_COLOR = '#0f141e'; self.OUTLINE_COLOR = '#323c50'; self.TRACK_COLOR = '#3c465a'
        self.STATION_MAJOR_COLOR = '#ffff00'; self.STATION_MINOR_COLOR = '#c8c8c8'; self.ON_TIME_COLOR = '#00ff96'
        self.SLIGHT_DELAY_COLOR = '#0096ff'; self.HEAVY_DELAY_COLOR = '#ff3232'; self.TRAIN_BORDER_COLOR = '#ffffff'
        
        self.root.title("OSM-Based Railway Simulation"); self.root.configure(bg=self.BG_COLOR); self.root.attributes('-fullscreen', True)
        
        self.log_width = 400; screen_width = self.root.winfo_screenwidth(); screen_height = self.root.winfo_screenheight()
        
        self.map_canvas = tk.Canvas(root, bg=self.BG_COLOR, highlightthickness=0)
        self.map_canvas.place(x=0, y=0, width=screen_width - self.log_width, height=screen_height)
        
        log_frame = tk.Frame(root, bg='#050a14'); log_frame.place(x=screen_width - self.log_width, y=0, width=self.log_width, height=screen_height)
        
        self.time_label = tk.Label(self.map_canvas, text="Time: 00:00", font=("Segoe UI", 12), fg="white", bg=self.BG_COLOR); self.time_label.place(x=10, y=10)
        
        log_title = tk.Label(log_frame, text="EVENT LOG", font=("Segoe UI", 12, "bold"), fg="white", bg=log_frame['bg']); log_title.pack(pady=10)
        self.log_text = tk.Text(log_frame, bg=log_frame['bg'], fg="white", font=("Consolas", 9), relief="flat", state="disabled"); self.log_text.pack(expand=True, fill="both", padx=10, pady=5)
        
        self.zoom = 1.0; self.offset_x, self.offset_y = 0.0, 0.0; self._panning = False; self._pan_start_x, self._pan_start_y = 0, 0
        
        self.original_node_pos = {nid: data['pos'] for nid, data in self.network_graph.nodes(data=True)}
        
        self.precompute_outline(); self.center_view()
        
        self.map_canvas.bind("<MouseWheel>", self.handle_mouse_zoom); self.map_canvas.bind("<ButtonPress-1>", self.start_pan)
        self.map_canvas.bind("<B1-Motion>", self.move_pan); self.map_canvas.bind("<ButtonRelease-1>", self.stop_pan)
        self.root.bind("<Escape>", self.quit_sim)
        
        self.update_visuals()

    def precompute_outline(self):
        all_geo = [attrs['geo_pos'] for _, attrs in self.network_graph.nodes(data=True) if 'geo_pos' in attrs]
        if not all_geo: self.original_outline_pos = []; return
        min_lon, max_lon = min(lon for lon, lat in all_geo), max(lon for lon, lat in all_geo)
        min_lat, max_lat = min(lat for lon, lat in all_geo), max(lat for lon, lat in all_geo)
        w, h, p = self.map_canvas.winfo_width(), self.map_canvas.winfo_height(), 50
        def map_geo(lon, lat):
            lon_r, lat_r = max_lon - min_lon, max_lat - min_lat
            if lon_r == 0 or lat_r == 0: return w / 2, h / 2
            x = p + ((lon - min_lon) / lon_r) * (w - 2 * p); y = p + ((max_lat - lat) / lat_r) * (h - 2 * p)
            return x, y
        self.original_outline_pos = [map_geo(lon, lat) for lon, lat in INDIA_OUTLINE_GEO]

    def center_view(self):
        if self.original_node_pos:
            w, h = self.map_canvas.winfo_width(), self.map_canvas.winfo_height()
            avg_x = sum(pos[0] for pos in self.original_node_pos.values()) / len(self.original_node_pos)
            avg_y = sum(pos[1] for pos in self.original_node_pos.values()) / len(self.original_node_pos)
            self.offset_x = avg_x - w / (2 * self.zoom); self.offset_y = avg_y - h / (2 * self.zoom)

    def world_to_view(self, x, y): return (x - self.offset_x) * self.zoom, (y - self.offset_y) * self.zoom
    def view_to_world(self, x, y): return (x / self.zoom) + self.offset_x, (y / self.zoom) + self.offset_y

    def update_visuals(self):
        if not self.simulation_running.value: self.root.destroy(); return
        
        self.map_canvas.delete("all") 
        
        if len(self.original_outline_pos) > 2:
            pts = [self.world_to_view(x, y) for x, y in self.original_outline_pos]
            self.map_canvas.create_polygon(pts, outline=self.OUTLINE_COLOR, fill="")
            
        for u, v in self.network_graph.edges():
            pos_u, pos_v = self.original_node_pos.get(u), self.original_node_pos.get(v)
            if pos_u and pos_v: self.map_canvas.create_line(self.world_to_view(*pos_u), self.world_to_view(*pos_v), fill=self.TRACK_COLOR)
            
        for node_id, attrs in self.network_graph.nodes(data=True):
            pos = self.original_node_pos.get(node_id)
            if pos:
                vx, vy = self.world_to_view(*pos); r = max(1, 2 * self.zoom) 
                color = self.STATION_MAJOR_COLOR if attrs.get('type') in ('station', 'junction') else self.STATION_MINOR_COLOR
                self.map_canvas.create_oval(vx-r, vy-r, vx+r, vy+r, fill=color, outline="")
                
        for train_data in self.sim_data['railway_system']['trains']:
            train_id = train_data['train_id']
            pos_x, pos_y, _, _ = self.train_positions.get(train_id, (0, 0, None, 0.0))
            if pos_x > 0 or pos_y > 0: 
                vx, vy = self.world_to_view(pos_x, pos_y)
                _, delay = self.train_states.get(train_id, ("Unknown", 0.0))
                
                train_color = self.ON_TIME_COLOR if delay <= 5 else (self.SLIGHT_DELAY_COLOR if delay <= 15 else self.HEAVY_DELAY_COLOR)
                
                outer_r, inner_r = max(3, 6 * self.zoom), max(2, 4 * self.zoom) 
                self.map_canvas.create_oval(vx-outer_r, vy-outer_r, vx+outer_r, vy+outer_r, fill=self.TRAIN_BORDER_COLOR, outline="")
                self.map_canvas.create_oval(vx-inner_r, vy-inner_r, vx+inner_r, vy+inner_r, fill=train_color, outline="")
                
        h, m = divmod(self.sim_time.value, 60); self.time_label.config(text=f"Time: {int(h):02d}:{int(m):02d}")
        
        self.log_text.config(state="normal"); self.log_text.delete(1.0, "end")
        self.log_text.insert("end", "\n".join(reversed(list(self.logs)))); self.log_text.config(state="disabled")
        
        self.root.after(33, self.update_visuals) 

    def handle_mouse_zoom(self, event):
        factor = 1.1 if event.delta > 0 else 1 / 1.1; mx, my = event.x, event.y
        wx_before, wy_before = self.view_to_world(mx, my)
        self.zoom = max(0.1, min(self.zoom * factor, 15.0)) 
        wx_after, wy_after = self.view_to_world(mx, my)
        self.offset_x += wx_before - wx_after; self.offset_y += wy_before - wy_after

    def start_pan(self, event): 
        self._panning = True; self._pan_start_x, self._pan_start_y = event.x, event.y
        
    def move_pan(self, event):
        if self._panning:
            dx, dy = event.x - self._pan_start_x, event.y - self._pan_start_y
            self.offset_x -= dx / self.zoom; self.offset_y -= dy / self.zoom
            self._pan_start_x, self._pan_start_y = event.x, event.y
            
    def stop_pan(self, event): 
        self._panning = False
        
    def quit_sim(self, event): 
        self.simulation_running.value = False

def start_visualizer(data_for_sim, main_graph, train_pos_dict, is_sim_running, log_messages, current_sim_time, train_status_dict, occupied_tracks):
    # start GUI
    root = tk.Tk()
    app = SimVisualizer(root, data_for_sim, main_graph, train_pos_dict, is_sim_running, log_messages, current_sim_time, train_status_dict, occupied_tracks)
    root.mainloop()
