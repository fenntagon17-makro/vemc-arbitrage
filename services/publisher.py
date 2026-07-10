import time

import pandas as pd
import zmq


# ==========================================
# ZeroMQ Publisher
# ==========================================

context = zmq.Context()

socket = context.socket(zmq.PUB)

socket.bind("tcp://*:5556")
time.sleep(1)


# ==========================================
# Load Market Data
# ==========================================

prices = pd.read_csv(
    "data/raw/prices.csv",
    index_col=0,
    parse_dates=True
)


print("=" * 60)
print("MARKET DATA PUBLISHER")
print("=" * 60)


for timestamp, row in prices.iterrows():

    message = {

        "time": str(timestamp),

        "prices": row.to_dict()

    }

    socket.send_json(message)

    print("Published:", timestamp)

    time.sleep(0.05)


print("\nFinished publishing.")