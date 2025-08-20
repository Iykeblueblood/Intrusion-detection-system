"""
Step 1: Data Generation.
This script creates a mock dataset of network traffic, including normal traffic
and various simulated attacks. The output is 'network_traffic.csv'.
"""
import pandas as pd
import numpy as np
import random

# --- Configuration ---
NUM_ROWS = 5000
FILE_NAME = "network_traffic.csv"
HOST_IP = "192.168.1.100"  # Our host computer being targeted

# --- Helper Functions ---
def generate_random_ip(internal=True):
    """Generates a random IP address."""
    if internal:
        return f"192.168.1.{random.randint(2, 254)}"
    else:
        return f"{random.randint(1, 200)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}"

# --- Traffic Generation Functions ---

def create_normal_traffic(num_rows):
    """Generates rows of normal-looking traffic."""
    data = []
    for _ in range(num_rows):
        data.append({
            "src_ip": generate_random_ip(),
            "dst_ip": generate_random_ip(internal=False),
            "src_port": random.randint(1024, 65535),
            "dst_port": random.choice([80, 443, 22, 53]),
            "protocol": random.choice(["TCP", "UDP"]),
            "packet_size": random.randint(64, 1500),
            "num_packets": random.randint(5, 50),
            "duration": random.randint(5, 60),
            "flags": random.choice(["SYN,ACK", "ACK", "PSH,ACK"]),
            "class": "normal"
        })
    return data

def create_syn_flood(num_rows, target_ip):
    """Generates a SYN flood attack targeting the host."""
    data = []
    for _ in range(num_rows):
        data.append({
            "src_ip": generate_random_ip(internal=False),
            "dst_ip": target_ip,
            "src_port": random.randint(1024, 65535),
            "dst_port": 80,
            "protocol": "TCP",
            "packet_size": 40,  # SYN packets are small
            "num_packets": random.randint(200, 1000),
            "duration": random.randint(1, 5),
            "flags": "SYN",
            "class": "syn_flood"
        })
    return data

def create_port_scan(num_rows, target_ip):
    """Generates a port scan attack from a single source."""
    data = []
    scanner_ip = generate_random_ip(internal=False)
    for i in range(num_rows):
        data.append({
            "src_ip": scanner_ip,
            "dst_ip": target_ip,
            "src_port": random.randint(40000, 60000),
            "dst_port": i + 1,  # Scans ports sequentially
            "protocol": "TCP",
            "packet_size": 40,
            "num_packets": 1,
            "duration": 1,
            "flags": "SYN",
            "class": "port_scan"
        })
    return data

def create_brute_force(num_rows, target_ip):
    """Generates a brute-force SSH attack."""
    data = []
    attacker_ip = generate_random_ip(internal=False)
    for _ in range(num_rows):
        data.append({
            "src_ip": attacker_ip,
            "dst_ip": target_ip,
            "src_port": random.randint(1024, 65535),
            "dst_port": 22, # SSH Port
            "protocol": "TCP",
            "packet_size": random.randint(60, 200),
            "num_packets": random.randint(30, 100), # Many connection attempts
            "duration": random.randint(2, 10),
            "flags": "PSH,ACK",
            "class": "brute_force"
        })
    return data


# --- Main Execution ---
if __name__ == "__main__":
    print("Generating mock dataset...")
    # Allocate percentages of traffic types
    normal_traffic = create_normal_traffic(int(NUM_ROWS * 0.6))
    syn_flood_traffic = create_syn_flood(int(NUM_ROWS * 0.15), HOST_IP)
    port_scan_traffic = create_port_scan(int(NUM_ROWS * 0.15), HOST_IP)
    brute_force_traffic = create_brute_force(int(NUM_ROWS * 0.10), HOST_IP)

    # Combine and shuffle the data
    all_data = normal_traffic + syn_flood_traffic + port_scan_traffic + brute_force_traffic
    random.shuffle(all_data)

    df = pd.DataFrame(all_data)
    df.to_csv(FILE_NAME, index=False)
    print(f"✅ Mock dataset '{FILE_NAME}' created with {len(df)} rows.")