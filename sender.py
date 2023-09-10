import cv2
import socket
import pickle
import struct
import time

cap = cv2.VideoCapture(0)


client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client_socket.connect(('192.9.138.113', 30000)) # Replace with your server IP and port



while True:
   ret, frame = cap.read()


   #resize the frame
   width = 224
   height = 224
   dim = (width, height)
   frame = cv2.resize(frame, dim, interpolation = cv2.INTER_LINEAR)



   # Convert the image to bytes
   img_str = cv2.imencode('.jpg', frame)[1].tostring()



   # Serialize frame
   data = pickle.dumps(img_str)


   # Send message length first
   message_size = struct.pack("L", len(data))


   # Then data
   client_socket.sendall(message_size + data)


   # sleep 0.1 seconds
   time.sleep(0.1)