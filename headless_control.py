import cv2
import numpy as np
import mujoco
import mujoco.viewer
import time
import threading
import os
import sys

# Import your hand tracker class
try:
    from hand_tracking import HandTracker
except ImportError:
    print("Error: Could not import HandTracker class.")
    sys.exit(1)

class HeadlessHandControlSystem:
    def __init__(self, model_path):
        # Check if model file exists
        if not os.path.exists(model_path):
            print(f"Error: MuJoCo model file not found at {model_path}")
            sys.exit(1)
            
        # Initialize hand tracker
        self.tracker = HandTracker(max_hands=1)
        
        # Load MuJoCo model
        try:
            self.model = mujoco.MjModel.from_xml_path(model_path)
            self.data = mujoco.MjData(self.model)
        except Exception as e:
            print(f"Error loading MuJoCo model: {e}")
            sys.exit(1)
        
        print(f"Successfully loaded MuJoCo model with {self.model.nu} actuators/controls")
        
        # Shared variables
        self.joint_values = np.zeros(self.model.nu)
        self.running = True
        
        # For processing hand positions
        self.last_landmarks = None
        
    def process_camera_frames(self):
        """Process camera frames without displaying them"""
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            self.running = False
            return
        
        print("Hand tracking started (headless mode). Press Ctrl+C to quit.")
        
        while self.running:
            # Read frame
            success, frame = cap.read()
            if not success:
                print("Failed to read from camera")
                time.sleep(0.1)
                continue
                
            # Process hand tracking
            # We don't need to modify the frame since we won't display it
            self.tracker.find_hands(frame, draw=False)
            landmark_list = self.tracker.find_positions(frame, draw=False)
            
            # Extract joint angles
            if landmark_list and len(landmark_list) >= 21:
                self.last_landmarks = landmark_list
                self.calculate_joint_values(landmark_list)
                
                # Print gesture info instead of showing it
                fingers, count = self.tracker.count_fingers(landmark_list)
                gesture = self.tracker.detect_gesture(fingers)
                print(f"\rFingers: {count}, Gesture: {gesture}", end='', flush=True)
            
            # Short delay to prevent high CPU usage
            time.sleep(0.01)
        
        # Clean up
        cap.release()
        print("\nCamera processing stopped")
    
    def calculate_joint_values(self, landmark_list):
        """Calculate joint values from hand landmarks"""
        # Simple mapping of hand landmarks to robot joint angles
        try:
            # Thumb
            if self.model.nu >= 3:  # Thumb joints
                thumb_curl = self._calculate_finger_curl([landmark_list[1], landmark_list[2], landmark_list[3], landmark_list[4]])
                self.joint_values[0] = self._map_value(thumb_curl, 0, 100, -0.78, 0.78)
                self.joint_values[1] = self._map_value(thumb_curl, 0, 100, -0.78, 0.78)
                self.joint_values[2] = self._map_value(thumb_curl, 0, 100, -0.78, 0.78)
            
            # Index finger
            if self.model.nu >= 7:  # Index finger joints
                index_curl = self._calculate_finger_curl([landmark_list[5], landmark_list[6], landmark_list[7], landmark_list[8]])
                self.joint_values[3] = self._map_value(index_curl, 0, 100, -0.78, 0.78)
                self.joint_values[4] = self._map_value(index_curl, 0, 100, -0.78, 0.78)
                self.joint_values[5] = self._map_value(index_curl, 0, 100, -0.78, 0.78)
                self.joint_values[6] = self._map_value(index_curl, 0, 100, -0.78, 0.78)
            
            # Middle finger
            if self.model.nu >= 11:  # Middle finger joints
                middle_curl = self._calculate_finger_curl([landmark_list[9], landmark_list[10], landmark_list[11], landmark_list[12]])
                self.joint_values[7] = self._map_value(middle_curl, 0, 100, -0.78, 0.78)
                self.joint_values[8] = self._map_value(middle_curl, 0, 100, -0.78, 0.78)
                self.joint_values[9] = self._map_value(middle_curl, 0, 100, -0.78, 0.78)
                self.joint_values[10] = self._map_value(middle_curl, 0, 100, -0.78, 0.78)
            
            # Ring finger
            if self.model.nu >= 15:  # Ring finger joints
                ring_curl = self._calculate_finger_curl([landmark_list[13], landmark_list[14], landmark_list[15], landmark_list[16]])
                self.joint_values[11] = self._map_value(ring_curl, 0, 100, -0.78, 0.78)
                self.joint_values[12] = self._map_value(ring_curl, 0, 100, -0.78, 0.78)
                self.joint_values[13] = self._map_value(ring_curl, 0, 100, -0.78, 0.78)
                self.joint_values[14] = self._map_value(ring_curl, 0, 100, -0.78, 0.78)
            
            # Pinky finger
            if self.model.nu >= 19:  # Pinky finger joints
                pinky_curl = self._calculate_finger_curl([landmark_list[17], landmark_list[18], landmark_list[19], landmark_list[20]])
                self.joint_values[15] = self._map_value(pinky_curl, 0, 100, -0.78, 0.78)
                self.joint_values[16] = self._map_value(pinky_curl, 0, 100, -0.78, 0.78)
                self.joint_values[17] = self._map_value(pinky_curl, 0, 100, -0.78, 0.78)
                self.joint_values[18] = self._map_value(pinky_curl, 0, 100, -0.78, 0.78)
            
            # Apply smoothing here if needed
            
        except Exception as e:
            print(f"\nError calculating joint values: {e}")
    
    def _calculate_finger_curl(self, points):
        """Calculate how curled a finger is (0=straight, 100=fully curled)"""
        # Simple implementation: use the vertical position of the fingertip relative to the base
        # A more sophisticated version would use actual angles between joints
        try:
            base_y = points[0][2]  # y-coordinate of the base joint
            tip_y = points[-1][2]  # y-coordinate of the fingertip
            
            # Higher tip = less curl, lower tip = more curl
            if tip_y < base_y:  # Finger pointing up
                return 0
            else:
                # Normalize to 0-100 range
                max_curl_distance = 100  # pixels
                curl = min(100, (tip_y - base_y) / max_curl_distance * 100)
                return curl
        except:
            return 0
    
    def _map_value(self, value, in_min, in_max, out_min, out_max):
        """Map a value from one range to another"""
        return (value - in_min) * (out_max - out_min) / (in_max - in_min) + out_min
    
    def run_mujoco(self):
        """Run MuJoCo visualization"""
        print("Starting MuJoCo viewer...")
        
        try:
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                print("MuJoCo viewer launched. Press ESC in the MuJoCo window to quit.")
                
                while self.running and viewer.is_running():
                    # Apply current joint values
                    self.data.ctrl[:] = self.joint_values
                    
                    # Step the simulation
                    mujoco.mj_step(self.model, self.data)
                    
                    # Update viewer
                    viewer.sync()
                    
                    # Small delay
                    time.sleep(0.01)
        except Exception as e:
            print(f"Error in MuJoCo thread: {e}")
        finally:
            print("MuJoCo viewer closed")
            self.running = False
    
    def run(self):
        """Run the control system"""
        # Start camera processing in a separate thread
        camera_thread = threading.Thread(target=self.process_camera_frames)
        camera_thread.daemon = True
        camera_thread.start()
        
        # Give camera thread time to start
        time.sleep(1)
        
        # Run MuJoCo in the main thread
        try:
            self.run_mujoco()
        except KeyboardInterrupt:
            print("\nUser interrupted program")
        finally:
            # Signal camera thread to stop
            self.running = False
            
            # Wait for camera thread to finish
            if camera_thread.is_alive():
                camera_thread.join(timeout=2.0)
            
            print("Control system shutdown complete")


if __name__ == "__main__":
    # Path to your MuJoCo model file
    model_path = "mujoco_demo/robot.xml"  # Update this to your actual path
    
    controller = HeadlessHandControlSystem(model_path)
    controller.run()
