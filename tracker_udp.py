import cv2
import socket
import json
import numpy as np
from hand_tracking import HandTracker

class RawKeypointTracker:
    def __init__(self, udp_ip="127.0.0.1", udp_port=5005):
        self.tracker = HandTracker(max_hands=1)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.target_address = (udp_ip, udp_port)
        print(f"Broadcasting raw 3D keypoints to {udp_ip}:{udp_port}")

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break
            
            frame = self.tracker.find_hands(frame)
            world_landmarks = self.tracker.find_world_positions()
            
            if world_landmarks and len(world_landmarks) == 21:
                # Extract just the X, Y, Z coordinates (skip the ID at index 0)
                # MediaPipe world coordinates are roughly in meters.
                keypoints_3d = []
                for lm in world_landmarks:
                    # MediaPipe's Y is inverted compared to standard robotics/MuJoCo
                    keypoints_3d.append([lm[1], -lm[2], lm[3]]) 
                
                # Flatten to a 1D array of 63 floats (21 points * 3 axes)
                flat_keypoints = np.array(keypoints_3d).flatten().tolist()
                
                # Fire over UDP
                self.sock.sendto(json.dumps(flat_keypoints).encode('utf-8'), self.target_address)
            
            cv2.putText(frame, "BROADCASTING RAW 3D POINTS", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Hand Tracker", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'): break
            
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = RawKeypointTracker()
    app.run()