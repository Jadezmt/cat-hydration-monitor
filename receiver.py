import cv2
import socket
import pickle
import struct
import numpy as np
from prediction import inference
import pandas as pd
from datetime import datetime, timedelta
import time
from PIL import Image


server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind(('0.0.0.0', 30000)) # Replace with your server IP and port
server_socket.listen(10)


conn, addr = server_socket.accept()



while True:
   data = b""
   payload_size = struct.calcsize("L")
   while len(data) < payload_size:
       data += conn.recv(4096)
   packed_msg_size = data[:payload_size]
   data = data[payload_size:]
   msg_size = struct.unpack("L", packed_msg_size)[0]
   while len(data) < msg_size:
       data += conn.recv(4096)
   frame_data = data[:msg_size]
   data = data[msg_size:]


   # Deserialize frame
   frame_data = pickle.loads(frame_data)


   # Convert the image back to OpenCV format again
   frame = cv2.imdecode(np.frombuffer(frame_data, np.uint8), -1)


   # to PIL image
   frame = Image(f)


   # Use inference function to get predicted class
   predicted_class = inference(frame)


   # Save the (date, time, predicted class) to a DataFrame
   now = datetime.now()
   df = df.append({'date': now.date(), 'time': now.time(), 'predicted_class': predicted_class}, ignore_index=True)


   # Drop records more than 7 days old
   one_week_ago = now - timedelta(days=7)
   df = df[df['date'] > one_week_ago.date()]


   # Save DataFrame to a CSV file every minute
   # load prediction.csv and append new data
   df.to_csv('prediction.csv', mode='a', header=False, index=False)


   # Show image
   # cv2.imshow('Image', img)
   if cv2.waitKey(1) & 0xFF == ord('q'):
       break


cv2.destroyAllWindows()
