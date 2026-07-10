import time
import pandas as pd
import zmq

context = zmq.Context()
socket = context.socket(zmq.PUB)
socket.bind("tcp://*:5556")
time.sleep(1)

prices = pd.read_csv(
    "data/raw/prices.csv",
    index_col=0,
    parse_dates=True
)

print()
print("MARKET DATA PUBLISHER")
print()

for timestamp, row in prices.iterrows():
    message = {
        "time": str(timestamp),
        "prices": row.to_dict()
    }
    socket.send_json(message)
    print("Published:", timestamp)
    time.sleep(0.05)

print()
print("Finished with publishing")