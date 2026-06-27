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

class HandControlSystem:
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
        
        # Shared variables between threads
        self.joint_values = np.zeros(self.model.nu)
        self.running = True
        
    def hand_tracking_thread(self):
        """Thread to handle webcam and hand tracking"""
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            self.running = False
            return
        
        print("Hand tracking started. Press 'q' in the webcam window to quit.")
        
        while self.running:
            # Read frame
            success, frame = cap.read()
            if not success:
                break
                
            # Process hand tracking
            frame = self.tracker.find_hands(frame)
            landmark_list = self.tracker.find_positions(frame)
            
            # Extract joint angles (simplified version - replace with your calculations)
            if landmark_list and len(landmark_list) >= 21:
                # Just a simple example mapping - replace with your actual angle calculations
                self.calculate_joint_values(landmark_list)
                
                # Display finger status
                fingers, count = self.tracker.count_fingers(landmark_list)
                gesture = self.tracker.detect_gesture(fingers)
                cv2.putText(frame, f"Fingers: {count}", (10, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.putText(frame, f"Gesture: {gesture}", (10, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            
            # Show the frame
            cv2.imshow("Hand Tracking", frame)
            
            # Check for exit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break
        
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        print("Hand tracking stopped")
    
    def calculate_joint_values(self, landmark_list):
        """Calculate joint values from hand landmarks - simple example"""
        # This is a very simplified example - replace with your actual mapping
        for i in range(min(self.model.nu, 20)):
            # Example: map fingertip positions to joint values
            if i < 5:  # thumb
                joint_id = 4  # thumb tip
            elif i < 9:  # index
                joint_id = 8  # index tip
            elif i < 13:  # middle
                joint_id = 12  # middle tip
            elif i < 17:  # ring
                joint_id = 16  # ring tip
            else:  # pinky
                joint_id = 20  # pinky tip
                
            # Get position and normalize to (-0.78, 0.78) range
            y_pos = landmark_list[joint_id][2]  # Vertical position
            y_normalized = (y_pos - 300) / 200  # Rough normalization
            
            # Limit to MuJoCo joint range
            self.joint_values[i] = np.clip(y_normalized, -0.78, 0.78)
    
    def mujoco_thread(self):
        """Thread to handle MuJoCo visualization"""
        print("Starting MuJoCo viewer...")
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            print("MuJoCo viewer launched. Press ESC in the MuJoCo window to quit.")
            
            while self.running and viewer.is_running():
                # Apply current joint values to the model
                self.data.ctrl[:] = self.joint_values
                
                # Step the simulation
                mujoco.mj_step(self.model, self.data)
                
                # Update the viewer
                viewer.sync()
                
                # Small delay to prevent high CPU usage
                time.sleep(0.01)
        
        print("MuJoCo viewer closed")
        self.running = False
    
    def run(self):
        """Run the control system with separate threads"""
        # Start MuJoCo thread
        mujoco_t = threading.Thread(target=self.mujoco_thread)
        mujoco_t.daemon = True
        mujoco_t.start()
        
        # Give MuJoCo time to start
        time.sleep(1)
        
        # Start hand tracking in main thread (better for OpenCV on macOS)
        try:
            self.hand_tracking_thread()
        except Exception as e:
            print(f"Error in hand tracking: {e}")
        finally:
            self.running = False
            
            # Wait for MuJoCo thread to finish
            if mujoco_t.is_alive():
                mujoco_t.join(timeout=2.0)
            
            print("Control system shutdown complete")


if __name__ == "__main__":
    # Path to your MuJoCo model file
    model_path = "mujoco_demo/robot.xml"  # Update this to your actual path
    
    controller = HandControlSystem(model_path)
    controller.run()
