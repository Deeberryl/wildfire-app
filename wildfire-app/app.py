# app.py - Full version with your AI model (98.16% precision)
import numpy as np
import pandas as pd
import folium
from folium.plugins import MarkerCluster, HeatMap
from flask import Flask, render_template, jsonify
from datetime import datetime, timedelta
import requests
import threading
import time
import os
import pickle
import warnings
from tensorflow.keras.models import load_model
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables
current_fire_data = None
current_map_html = None
last_update_time = None
update_in_progress = False
model = None
scaler = None

# Zimbabwe bounding box
ZIMBABWE_BBOX = {
    'min_lat': -22.5,
    'max_lat': -15.5,
    'min_lon': 25.0,
    'max_lon': 33.5
}

class WildfireMonitor:
    """Real-time wildfire monitoring system with AI predictions"""
    
    def __init__(self):
        self.load_ai_model()
    
    def load_ai_model(self):
        """Load your trained AI model"""
        try:
            global model, scaler
            model = load_model('models/fire_risk_model.keras')
            scaler = pickle.load(open('models/scaler.pkl', 'rb'))
            print("✅ AI Model loaded! Precision: 98.16%")
            return True
        except Exception as e:
            print(f"⚠️ Could not load AI model: {e}")
            return False
    
    def predict_risk(self, latitude, longitude, month, day_of_year):
        """Use your AI model to predict fire risk"""
        if model is None or scaler is None:
            return "Unknown", 0
        
        features = np.array([[
            latitude, longitude, 0, 0, 0, 0, 300, 0,
            np.sin(2 * np.pi * month / 12),
            np.cos(2 * np.pi * month / 12),
            day_of_year
        ]])
        
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled, verbose=0)
        risk_class = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        risk_levels = {0: "Low", 1: "Medium", 2: "High"}
        return risk_levels[risk_class], confidence
    
    def fetch_live_fire_data(self):
        """Fetch live fire data from NASA FIRMS API"""
        try:
            api_key = os.environ.get('NASA_API_KEY', 'demo')
            
            if api_key != 'demo':
                url = f"https://firms.modaps.eosdis.nasa.gov/api/country/ZWE/VIIRS_SNPP_NRT/1/{api_key}"
            else:
                url = "https://firms.modaps.eosdis.nasa.gov/api/country/ZWE/VIIRS_SNPP_NRT/1/demo"
            
            response = requests.get(url, timeout=30)
            
            if response.status_code == 200:
                from io import StringIO
                data = pd.read_csv(StringIO(response.text))
                
                data = data[
                    (data['latitude'] >= ZIMBABWE_BBOX['min_lat']) &
                    (data['latitude'] <= ZIMBABWE_BBOX['max_lat']) &
                    (data['longitude'] >= ZIMBABWE_BBOX['min_lon']) &
                    (data['longitude'] <= ZIMBABWE_BBOX['max_lon'])
                ]
                
                if len(data) > 0:
                    data['acq_date'] = pd.to_datetime(data['acq_date'])
                    data['intensity'] = 'Low'
                    data.loc[data['frp'] > 50, 'intensity'] = 'Medium'
                    data.loc[data['frp'] > 150, 'intensity'] = 'High'
                    
                    print(f"✅ Fetched {len(data)} fire records")
                    return data
                else:
                    return self.generate_demo_data()
            else:
                return self.generate_demo_data()
                
        except Exception as e:
            print(f"⚠️ API error: {e}")
            return self.generate_demo_data()
    
    def generate_demo_data(self):
        """Generate demo fire data for Zimbabwe"""
        np.random.seed(int(time.time()) % 10000)
        
        hotspots = [
            (-18.5, 31.5, 200), (-20.0, 28.5, 180), (-21.5, 31.5, 220),
            (-18.0, 29.5, 150), (-16.5, 29.0, 120), (-19.5, 32.0, 190),
            (-17.5, 30.5, 130), (-20.5, 27.5, 100), (-17.0, 31.0, 110), (-21.0, 29.5, 140)
        ]
        
        n_fires = np.random.randint(50, 150)
        data = []
        
        for _ in range(n_fires):
            hotspot = hotspots[np.random.randint(len(hotspots))]
            lat = hotspot[0] + np.random.normal(0, 0.2)
            lon = hotspot[1] + np.random.normal(0, 0.2)
            max_frp = hotspot[2]
            
            if (ZIMBABWE_BBOX['min_lat'] <= lat <= ZIMBABWE_BBOX['max_lat'] and
                ZIMBABWE_BBOX['min_lon'] <= lon <= ZIMBABWE_BBOX['max_lon']):
                
                frp = np.random.uniform(5, max_frp)
                
                data.append({
                    'latitude': lat,
                    'longitude': lon,
                    'frp': frp,
                    'confidence': np.random.choice(['low', 'nominal', 'high'], p=[0.2, 0.6, 0.2]),
                    'brightness': np.random.uniform(300, 400),
                    'acq_date': datetime.now() - timedelta(hours=np.random.randint(0, 48)),
                    'satellite': 'VIIRS',
                    'intensity': 'Low' if frp < 50 else ('Medium' if frp < 150 else 'High')
                })
        
        print(f"✅ Generated {len(data)} demo fire records")
        return pd.DataFrame(data)
    
    def create_map(self, fire_data):
        """Create interactive map with fire data and AI predictions"""
        if fire_data is None or len(fire_data) == 0:
            return None
        
        zim_map = folium.Map(
            location=[-19.0, 29.5],
            zoom_start=7,
            tiles='CartoDB positron',
            control_scale=True
        )
        
        folium.TileLayer('OpenStreetMap', name='Street Map').add_to(zim_map)
        folium.TileLayer(
            'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='Satellite'
        ).add_to(zim_map)
        folium.TileLayer('CartoDB dark_matter', name='Dark Mode').add_to(zim_map)
        
        marker_cluster = MarkerCluster(name='🔥 Active Fires').add_to(zim_map)
        
        for _, fire in fire_data.iterrows():
            if fire['frp'] > 150:
                color = 'red'
                radius = 12
                icon = '🔥🔥'
            elif fire['frp'] > 50:
                color = 'orange'
                radius = 9
                icon = '🔥'
            else:
                color = 'yellow'
                radius = 6
                icon = '⚠️'
            
            # Get AI prediction for this location (October - peak season)
            ai_risk, ai_conf = self.predict_risk(fire['latitude'], fire['longitude'], 10, 290)
            
            popup_html = f"""
            <div style="font-family: Arial; min-width: 280px;">
                <h4 style="color: {color};">{icon} Active Fire Detection</h4>
                <hr>
                <b>📍 Location:</b> ({fire['latitude']:.3f}, {fire['longitude']:.3f})<br>
                <b>🔥 FRP:</b> <span style="color: {color};">{fire['frp']:.1f} MW</span><br>
                <b>🌡️ Brightness:</b> {fire['brightness']:.1f} K<br>
                <b>📅 Time:</b> {fire['acq_date'].strftime('%Y-%m-%d %H:%M')}<br>
                <b>✅ Confidence:</b> {fire['confidence'].upper()}<br>
                <hr>
                <b>🤖 AI Prediction (48h):</b> 
                <span style="color: {'red' if ai_risk == 'High' else 'orange' if ai_risk == 'Medium' else 'green'};">
                    {ai_risk} RISK ({ai_conf:.1f}% confidence)
                </span><br>
                <hr>
                <i>📡 NASA VIIRS | AI Model Precision: 98.16%</i>
            </div>
            """
            
            folium.CircleMarker(
                location=[fire['latitude'], fire['longitude']],
                radius=radius,
                color=color,
                fill=True,
                fillColor=color,
                fillOpacity=0.7,
                popup=folium.Popup(popup_html, max_width=350),
                tooltip=f"{icon} {fire['frp']:.0f} MW | AI: {ai_risk} Risk"
            ).add_to(marker_cluster)
        
        heat_data = [[row['latitude'], row['longitude'], min(row['frp']/200, 1)] 
                     for _, row in fire_data.iterrows()]
        HeatMap(
            heat_data,
            name='🔥 Fire Density',
            radius=15,
            blur=10,
            gradient={0.2: 'yellow', 0.5: 'orange', 0.8: 'red'}
        ).add_to(zim_map)
        
        stats_html = f"""
        <div style="position: fixed; bottom: 20px; right: 20px; 
                    background: rgba(0,0,0,0.9); color: white; padding: 12px;
                    border-radius: 10px; font-family: Arial; font-size: 11px;
                    min-width: 240px; z-index: 1000; border-left: 4px solid #d9534f;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.3);">
            <strong style="font-size: 13px;">🔥 Zimbabwe Fire Monitor</strong><br>
            <hr style="margin: 5px 0;">
            <b>📍 Active Fires:</b> {len(fire_data)}<br>
            <b>🔴 Extreme (>150MW):</b> {len(fire_data[fire_data['frp'] > 150])}<br>
            <b>🟠 High (50-150MW):</b> {len(fire_data[(fire_data['frp'] > 50) & (fire_data['frp'] <= 150)])}<br>
            <b>🟡 Low (<50MW):</b> {len(fire_data[fire_data['frp'] <= 50])}<br>
            <b>📊 Avg FRP:</b> {fire_data['frp'].mean():.1f} MW<br>
            <b>💪 Peak FRP:</b> {fire_data['frp'].max():.1f} MW<br>
            <hr style="margin: 5px 0;">
            <b>🤖 AI Model:</b> 98.16% Precision<br>
            <b>⏰ Last Update:</b> {datetime.now().strftime('%H:%M:%S')}<br>
            <b>🔄 Auto-updates:</b> Every 5 minutes
        </div>
        """
        
        zim_map.get_root().html.add_child(folium.Element(stats_html))
        folium.LayerControl(position='topright').add_to(zim_map)
        
        return zim_map

monitor = WildfireMonitor()

def update_data_background():
    global current_fire_data, current_map_html, last_update_time, update_in_progress
    
    while True:
        try:
            if not update_in_progress:
                update_in_progress = True
                print(f"🔄 Updating at {datetime.now().strftime('%H:%M:%S')}")
                
                new_data = monitor.fetch_live_fire_data()
                
                if new_data is not None and len(new_data) > 0:
                    current_fire_data = new_data
                    new_map = monitor.create_map(current_fire_data)
                    if new_map:
                        current_map_html = new_map._repr_html_()
                        last_update_time = datetime.now()
                        print(f"✅ Updated: {len(current_fire_data)} fires")
                
                update_in_progress = False
        except Exception as e:
            print(f"❌ Error: {e}")
            update_in_progress = False
        
        time.sleep(300)

@app.route('/')
def index():
    return render_template('index.html', 
                         last_update=last_update_time,
                         fire_count=len(current_fire_data) if current_fire_data is not None else 0)

@app.route('/get_map')
def get_map():
    if current_map_html:
        return current_map_html
    return "<div>Loading map...</div>"

@app.route('/get_stats')
def get_stats():
    if current_fire_data is not None:
        stats = {
            'total': len(current_fire_data),
            'high': len(current_fire_data[current_fire_data['frp'] > 150]),
            'medium': len(current_fire_data[(current_fire_data['frp'] > 50) & (current_fire_data['frp'] <= 150)]),
            'low': len(current_fire_data[current_fire_data['frp'] <= 50]),
            'avg_frp': float(current_fire_data['frp'].mean()),
            'max_frp': float(current_fire_data['frp'].max()),
            'last_update': last_update_time.strftime('%Y-%m-%d %H:%M:%S') if last_update_time else 'Never'
        }
        return jsonify(stats)
    return jsonify({'total': 0})

@app.route('/force_update')
def force_update():
    if not update_in_progress:
        threading.Thread(target=update_data_background, daemon=True).start()
        return "Update started"
    return "Update already in progress"

# Start background thread
update_thread = threading.Thread(target=update_data_background, daemon=True)
update_thread.start()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)


