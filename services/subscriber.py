import zmq

context = zmq.Context()
socket = context.socket(zmq.SUB)
socket.connect("tcp://localhost:5556")   # Use your port here
socket.setsockopt_string(zmq.SUBSCRIBE, "")

print()
print("Strategy engine")
print()
print("Waiting for the market data")
print()

while True:
    try:
        message = socket.recv_json()
        print(f"Received: {message['time']}")
        first_stock = list(message["prices"].items())[0]
        print(f"{first_stock[0]} : {first_stock[1]}")
        print()
    except KeyboardInterrupt:
        print()
        print("Subscriber stopped")
        break