import cv2
import numpy as np

# --- Change this to your Pi's IP ---
PI_IP = "192.168.1.37"
# -----------------------------------

STREAM_URL = f"http://{PI_IP}:8000/stream.mjpg"

print(f"Connecting to stream: {STREAM_URL}")
cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():
    print("Error: Could not open HTTP stream.")
    print("Check that the Pi server is running and the IP is correct.")
    exit()

print("Stream opened successfully. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Stream ended or frame read error.")
        break

    # ------------------------------------
    # YOUR OPENCV PROCESSING GOES HERE
    #
    # Example: Split ZED side-by-side images
    # mid_point = frame.shape[1] // 2
    # left_image = frame[:, :mid_point]
    # right_image = frame[:, mid_point:]
    #
    # cv2.imshow('Left Eye', left_image)
    # cv2.imshow('Right Eye', right_image)
    
    cv2.imshow('ZED Stream', frame)
    # ------------------------------------

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()