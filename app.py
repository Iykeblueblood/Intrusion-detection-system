import streamlit as st
import pandas as pd
import numpy as np
import random
import time
import joblib

# --- Constants ---
MODEL_PATH = "rf_model.joblib"
ENCODERS_PATH = "encoders.joblib"


# --- Core Functions ---

@st.cache_resource
def load_artifacts():
    """Loads the ML model and encoders from disk, cached for performance."""
    try:
        model = joblib.load(MODEL_PATH)
        encoders = joblib.load(ENCODERS_PATH)
        return model, encoders
    except FileNotFoundError:
        return None, None

def generate_live_packet():
    """Generates a single, random network packet for simulation."""
    # 95% chance of normal traffic, 5% chance of an attack
    is_attack = random.random() < 0.05
    
    if not is_attack:
        packet = {
            "src_ip": f"192.168.1.{random.randint(2, 254)}",
            "dst_ip": f"{random.randint(1, 200)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}",
            "src_port": random.randint(1024, 65535),
            "dst_port": random.choice([80, 443, 22, 53]),
            "protocol": "TCP",
            "packet_size": random.randint(64, 1500),
            "num_packets": random.randint(5, 50),
            "duration": random.randint(5, 60),
            "flags": "ACK",
            "class": "normal" # Ground truth
        }
    else:
        attack_type = random.choice(['syn_flood', 'brute_force', 'port_scan'])
        if attack_type == 'syn_flood':
             packet = {
                "src_ip": f"{random.randint(1, 200)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}",
                "dst_ip": "192.168.1.100",
                "src_port": random.randint(1024, 65535), "dst_port": 80, "protocol": "TCP",
                "packet_size": 40, "num_packets": 500, "duration": 2, "flags": "SYN", "class": "syn_flood"
            }
        elif attack_type == 'brute_force':
            packet = {
                "src_ip": f"{random.randint(1, 200)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}",
                "dst_ip": "192.168.1.100",
                "src_port": random.randint(1024, 65535), "dst_port": 22, "protocol": "TCP",
                "packet_size": 80, "num_packets": 70, "duration": 4, "flags": "PSH,ACK", "class": "brute_force"
            }
        else: # Port Scan
            packet = {
                "src_ip": f"{random.randint(1, 200)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}",
                "dst_ip": "192.168.1.100",
                "src_port": random.randint(40000, 60000), "dst_port": random.randint(1, 1024), "protocol": "TCP",
                "packet_size": 40, "num_packets": 1, "duration": 1, "flags": "SYN", "class": "port_scan"
            }

    return pd.DataFrame([packet])


def preprocess_for_prediction(df, model, encoders):
    """Prepares a single-row dataframe for ML prediction."""
    df_ml = df.drop(['src_ip', 'dst_ip', 'class'], axis=1, errors='ignore')
    
    # Apply encoders and handle unseen labels
    for col, le in encoders.items():
        if col in df_ml.columns and col != 'class':
            # Use a lambda to handle values not seen during training
            df_ml[col] = df_ml[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
            
    # Ensure column order matches model's expectation
    return df_ml[model.feature_names_in_]


# --- Main Application UI ---

st.set_page_config(page_title="Live Threat Detector", page_icon="📡", layout="wide")
st.title("📡 Real-Time Network Threat Detector")
st.markdown("This application simulates a live network feed and uses a Machine Learning model to identify potential threats as they occur.")

# Load artifacts
model, encoders = load_artifacts()

if model is None or encoders is None:
    st.error("❌ Model artifacts not found. Please run `2_train_model.py` first.")
else:
    # Initialize session state to hold data
    if 'threat_log' not in st.session_state:
        st.session_state.threat_log = pd.DataFrame()
    if 'packet_count' not in st.session_state:
        st.session_state.packet_count = 0
    if 'running' not in st.session_state:
        st.session_state.running = False

    # Control buttons
    col1, col2 = st.sidebar.columns(2)
    if col1.button("▶️ Start Monitoring", use_container_width=True):
        st.session_state.running = True
    if col2.button("⏹️ Stop Monitoring", use_container_width=True):
        st.session_state.running = False
    
    st.sidebar.metric("Packets Analyzed", st.session_state.packet_count)
    st.sidebar.metric("Threats Detected", len(st.session_state.threat_log))

    # --- Live Display Area ---
    st.subheader("Live Packet Analysis")
    placeholder = st.empty()
    
    st.subheader("🚨 Threat Log")
    log_placeholder = st.empty()
    log_placeholder.dataframe(st.session_state.threat_log, use_container_width=True)

    # Main simulation loop
    while st.session_state.running:
        # 1. Generate a new packet
        packet_df = generate_live_packet()
        st.session_state.packet_count += 1
        
        # 2. Preprocess it
        processed_packet = preprocess_for_prediction(packet_df, model, encoders)

        # 3. Predict
        prediction = model.predict(processed_packet)
        prediction_label = encoders['class'].inverse_transform(prediction)[0]
        
        # 4. Display the result
        with placeholder.container():
            st.metric("Packets Analyzed", st.session_state.packet_count)
            st.write("#### Last Packet Received:")
            st.dataframe(packet_df, use_container_width=True)
            
            if prediction_label != 'normal':
                st.error(f"**Threat Detected:** {prediction_label.replace('_', ' ').title()}")
                # Add to log
                threat_details = packet_df.copy()
                threat_details['ML Detection'] = prediction_label
                st.session_state.threat_log = pd.concat([threat_details, st.session_state.threat_log], ignore_index=True)
            else:
                st.success(f"**Status:** Normal")
        
        # Update the threat log display
        log_placeholder.dataframe(st.session_state.threat_log.head(10), use_container_width=True)
        st.sidebar.metric("Threats Detected", len(st.session_state.threat_log))

        # Control the speed of the simulation
        time.sleep(1)