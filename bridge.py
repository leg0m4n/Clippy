import cv2
import mediapipe as mp
import numpy as np
import mujoco
import mujoco.viewer
import time
import os
import sys

# Make sure to save your hand tracking script as hand_tracker.py in the same directory
# Renaming the file from paste-2.txt to hand_tracker.py
# This assumes you've saved the MediaPipe hand tracking code from paste-2.txt as hand_tracker.py
try:
    from hand_tracking import HandTracker
except ImportError:
    print("Error: Could not import HandTracker class.")
    print("Please save the hand tracking code from paste-2.txt as 'hand_tracker.py' in the same directory.")
    sys.exit(1)

class HandToRobotBridge:
    def __init__(self, mujoco_model_path, max_hands=1):
        """
        Initialize the bridge between hand tracking and MuJoCo robot
        
        Args:
            mujoco_model_path: Path to the MuJoCo XML model file
            max_hands: Maximum number of hands to track
        """
        # Check if model file exists
        if not os.path.exists(mujoco_model_path):
            print(f"Error: MuJoCo model file not found at {mujoco_model_path}")
            print("Please make sure the XML file is in the correct location.")
            sys.exit(1)
            
        # Initialize hand tracker
        self.tracker = HandTracker(max_hands=max_hands)
        
        # Load MuJoCo model
        try:
            self.model = mujoco.MjModel.from_xml_path(mujoco_model_path)
            self.data = mujoco.MjData(self.model)
        except Exception as e:
            print(f"Error loading MuJoCo model: {e}")
            sys.exit(1)
        
        print(f"Successfully loaded MuJoCo model with {self.model.nu} actuators/controls")
        
        # Joint control ranges from the MuJoCo model (all are -0.785398 to 0.785398 based on your XML)
        self.joint_ranges = []
        for i in range(self.model.nu):
            self.joint_ranges.append({
                'min': self.model.actuator_ctrlrange[i][0],
                'max': self.model.actuator_ctrlrange[i][1]
            })
        
        # Define the mapping between MediaPipe landmarks and robot joints
        self.setup_landmark_to_joint_mapping()
        
        # For smoothing controls
        self.smoothing_factor = 0.5
        self.previous_controls = np.zeros(self.model.nu)
    
    def setup_landmark_to_joint_mapping(self):
        """
        Define mapping between hand landmarks and robot joints
        
        The mapping is based on the hand anatomy and robot's DOF structure:
        - 2 DOF for wrist (joints 1-2)
        - 3 DOF for thumb (joints 3-5)
        - 4 DOF for index finger (joints 6-9)
        - 4 DOF for middle finger (joints 10-13)
        - 4 DOF for ring finger (joints 14-17)  
        - 4 DOF for pinky finger (joints 18-21)
        """
        # This is a critical part where we map hand positions to joint controls
        # Note: This mapping will need tuning based on experiment
        
        # Structure: [landmark_indices, joint_index, conversion_function]
        self.mapping = [
            # Wrist joints (2 DOF)
            # Wrist orientation (flexion/extension)
            [[0, 9], 0, lambda p1, p2: self.calculate_wrist_flexion(p1, p2)],
            # Wrist orientation (radial/ulnar deviation)
            [[0, 9, 17], 1, lambda p1, p2, p3: self.calculate_wrist_deviation(p1, p2, p3)],
            
            # Thumb joints (3 DOF)
            # CMC joint
            [[1, 2, 3], 2, lambda p1, p2, p3: self.calculate_joint_angle(p1, p2, p3)],
            # MCP joint
            [[2, 3, 4], 3, lambda p1, p2, p3: self.calculate_joint_angle(p1, p2, p3)],
            # IP joint 
            [[3, 4], 4, lambda p1, p2: self.calculate_fingertip_curl(p1, p2)],
            
            # Index finger joints (4 DOF)
            # MCP flexion
            [[5, 6, 7], 5, lambda p1, p2, p3: self.calculate_joint_angle(p1, p2, p3)],
            # MCP abduction
            [[5, 9], 6, lambda p1, p2: self.calculate_finger_spread(p1, p2)],
            # PIP joint
            [[6, 7, 8], 7, lambda p1, p2, p3: self.calculate_joint_angle(p1, p2, p3)],
            # DIP joint
            [[7, 8], 8, lambda p1, p2: self.calculate_fingertip_curl(p1, p2)],
            
            # Middle finger joints (4 DOF)
            # MCP flexion
            [[9, 10, 11], 9, lambda p1, p2, p3: self.calculate_joint_angle(p1, p2, p3)],
            # MCP abduction
            [[9, 13], 10, lambda p1, p2: self.calculate_finger_spread(p1, p2)],
            # PIP joint
            [[10, 11, 12], 11, lambda p1, p2, p3: self.calculate_joint_angle(p1, p2, p3)],
            # DIP joint
            [[11, 12], 12, lambda p1, p2: self.calculate_fingertip_curl(p1, p2)],
            
            # Ring finger joints (4 DOF)
            # MCP flexion
            [[13, 14, 15], 13, lambda p1, p2, p3: self.calculate_joint_angle(p1, p2, p3)],
            # MCP abduction
            [[13, 17], 14, lambda p1, p2: self.calculate_finger_spread(p1, p2)],
            # PIP joint
            [[14, 15, 16], 15, lambda p1, p2, p3: self.calculate_joint_angle(p1, p2, p3)],
            # DIP joint
            [[15, 16], 16, lambda p1, p2: self.calculate_fingertip_curl(p1, p2)],
            
            # Pinky finger joints (4 DOF)
            # MCP flexion
            [[17, 18, 19], 17, lambda p1, p2, p3: self.calculate_joint_angle(p1, p2, p3)],
            # MCP abduction - this is special as it's the last finger
            [[17, 13], 18, lambda p1, p2: self.calculate_finger_spread(p1, p2, is_pinky=True)],
            # PIP joint
            [[18, 19, 20], 19, lambda p1, p2, p3: self.calculate_joint_angle(p1, p2, p3)],
            # DIP joint
            [[19, 20], 20, lambda p1, p2: self.calculate_fingertip_curl(p1, p2)]
        ]
    
    def calculate_wrist_flexion(self, wrist, middle_mcp):
        """Calculate wrist flexion/extension angle"""
        # Vertical angle between wrist and middle finger MCP
        dx = middle_mcp[0] - wrist[0]
        dy = middle_mcp[1] - wrist[1]
        angle = np.arctan2(dy, dx) - np.pi/2  # Adjust for neutral position
        
        # Map to robot joint range
        return self.map_angle_to_joint(angle, 0, -np.pi/4, np.pi/4)
    
    def calculate_wrist_deviation(self, wrist, middle_mcp, pinky_mcp):
        """Calculate wrist radial/ulnar deviation angle"""
        # Horizontal angle of the hand
        middle_vec = [middle_mcp[0] - wrist[0], middle_mcp[1] - wrist[1]]
        pinky_vec = [pinky_mcp[0] - wrist[0], pinky_mcp[1] - wrist[1]]
        
        # Use the angle between these vectors as an approximation
        angle = np.arctan2(pinky_vec[1], pinky_vec[0]) - np.arctan2(middle_vec[1], middle_vec[0])
        
        # Map to robot joint range
        return self.map_angle_to_joint(angle, 1, -np.pi/4, np.pi/4)
    
    def calculate_joint_angle(self, p1, p2, p3):
        """Calculate angle between three landmarks (for most joints)"""
        # Extract x,y coordinates from landmark data
        p1_coords = np.array([p1[0], p1[1]])
        p2_coords = np.array([p2[0], p2[1]])
        p3_coords = np.array([p3[0], p3[1]])
        
        # Calculate vectors
        v1 = p1_coords - p2_coords
        v2 = p3_coords - p2_coords
        
        # Calculate angle
        dot_product = np.dot(v1, v2)
        norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
        
        # Avoid division by zero
        if norm_product < 1e-6:
            return 0
        
        cosine = dot_product / norm_product
        cosine = np.clip(cosine, -1.0, 1.0)  # Handle numerical errors
        angle = np.arccos(cosine)
        
        # Find which joint this corresponds to
        landmark_ids = [p1[2], p2[2], p3[2]]
        joint_idx = None
        
        for mapping in self.mapping:
            if set(mapping[0]) == set(landmark_ids) and len(mapping[0]) == 3:
                joint_idx = mapping[1]
                break
        
        if joint_idx is None:
            print(f"Warning: Could not find joint index for landmarks {landmark_ids}")
            return 0
        
        # Invert angle and scale (human fingers bend in the opposite direction)
        return self.map_angle_to_joint(np.pi - angle, joint_idx, 0, np.pi)
    
    def calculate_fingertip_curl(self, p1, p2):
        """Calculate fingertip curl (for distal joints)"""
        # Simplified angle calculation for distal joints
        # Direction vector from proximal to distal
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        
        # Use angle with vertical as approximation of curl
        angle = abs(np.arctan2(dy, dx)) 
        
        # Find the corresponding joint index
        landmark_ids = [p1[2], p2[2]]
        joint_idx = None
        
        for mapping in self.mapping:
            if set(mapping[0]) == set(landmark_ids) and len(mapping[0]) == 2:
                joint_idx = mapping[1]
                break
                
        if joint_idx is None:
            print(f"Warning: Could not find joint index for landmarks {landmark_ids}")
            return 0
                
        # Scale appropriately for the robot
        return self.map_angle_to_joint(angle, joint_idx, 0, np.pi/2)
    
    def calculate_finger_spread(self, p1, p2, is_pinky=False):
        """Calculate lateral spread between fingers (for abduction joints)"""
        # Calculate horizontal distance between MCP joints
        dx = p2[0] - p1[0]
        
        # Distance to angle conversion (this needs calibration)
        # Basic idea: Higher distance means more abduction
        base_distance = 30  # Pixel distance approximation for neutral position
        max_spread = 20     # Maximum additional spread in pixels
        
        spread_distance = abs(dx) - base_distance
        normalized_spread = np.clip(spread_distance / max_spread, 0, 1)
        
        # Adjust sign based on which fingers we're comparing
        # For pinky, we invert because of the way the joints work
        sign = -1 if is_pinky else 1
        
        # Find the joint index
        landmark_ids = [p1[2], p2[2]]
        joint_idx = None
        
        for mapping in self.mapping:
            if set(mapping[0]) == set(landmark_ids) and len(mapping[0]) == 2:
                if (is_pinky and mapping[1] == 18) or (not is_pinky and mapping[1] != 18):
                    joint_idx = mapping[1]
                    break
                
        if joint_idx is None:
            print(f"Warning: Could not find joint index for landmarks {landmark_ids}")
            return 0
                
        # Map to joint range
        max_abduction = np.pi/8  # Maximum abduction angle, adjust based on robot
        angle = sign * normalized_spread * max_abduction
        
        return self.map_angle_to_joint(angle, joint_idx, -np.pi/8, np.pi/8)
    
    def map_angle_to_joint(self, angle, joint_idx, min_angle, max_angle):
        """Map a calculated angle to the appropriate joint control range"""
        # Normalize the angle to a 0-1 range based on min/max angles
        normalized = (angle - min_angle) / (max_angle - min_angle)
        normalized = np.clip(normalized, 0, 1)
        
        # Map to the joint's control range
        joint_min = self.joint_ranges[joint_idx]['min']
        joint_max = self.joint_ranges[joint_idx]['max']
        
        return joint_min + normalized * (joint_max - joint_min)
        
    def process_frame(self, frame):
        """
        Process a video frame and update robot control values
        
        Args:
            frame: Video frame from camera
            
        Returns:
            frame: Processed frame with visualizations
            controls: Array of control values for robot joints
        """
        # Process hand tracking
        frame = self.tracker.find_hands(frame)
        landmark_list = self.tracker.find_positions(frame)
        
        # Initialize controls with current values
        controls = np.zeros(self.model.nu)
        
        # If hand is detected
        if landmark_list and len(landmark_list) >= 21:
            # Convert landmark list to a more usable format
            # Each entry in processed_landmarks will be [x, y, landmark_id]
            processed_landmarks = []
            for landmark in landmark_list:
                processed_landmarks.append([landmark[1], landmark[2], landmark[0]])
            
            # Apply each mapping to calculate control values
            for landmarks_indices, joint_index, conversion_function in self.mapping:
                # Verify all landmarks are available
                if all(idx < len(processed_landmarks) for idx in landmarks_indices):
                    # Extract the relevant landmarks
                    points = [processed_landmarks[idx] for idx in landmarks_indices]
                    
                    # Apply the conversion function with unpacked points
                    try:
                        control_value = conversion_function(*points)
                        # Assign to the control array
                        controls[joint_index] = control_value
                    except Exception as e:
                        print(f"Error calculating control for joint {joint_index}: {e}")
            
            # Apply smoothing to reduce jitter
            controls = self.smooth_controls(controls)
            
            # Draw additional visualizations on the frame
            if self.tracker.results.multi_hand_landmarks:
                # Display joint control values on frame
                for i, ctrl in enumerate(controls):
                    cv2.putText(frame, f"J{i}: {ctrl:.2f}", (10, 120 + i*20), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame, controls
    
    def smooth_controls(self, new_controls):
        """Apply smoothing to control values to reduce jitter"""
        smoothed = self.smoothing_factor * new_controls + (1 - self.smoothing_factor) * self.previous_controls
        self.previous_controls = smoothed
        return smoothed
    
    def run(self):
        """Main function to run the bridge"""
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        # Check if webcam opened successfully
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("Starting MuJoCo viewer...")
        
        # On macOS, we need to handle OpenCV and MuJoCo in separate threads
        import threading
        
        # Flag to signal when to stop
        running = True
        
        # Function to run MuJoCo viewer in separate thread
        def run_mujoco():
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                print("Viewer launched successfully!")
                print("Press ESC in the MuJoCo window to quit")
                
                # Run MuJoCo viewer until the user exits
                while running and viewer.is_running():
                    # Update the viewer periodically
                    viewer.sync()
                    time.sleep(0.01)  # Small delay to prevent high CPU usage
        
        # Start MuJoCo viewer in a separate thread
        mujoco_thread = threading.Thread(target=run_mujoco)
        mujoco_thread.daemon = True  # Thread will exit when main program exits
        mujoco_thread.start()
        
        # Wait a moment for the viewer to initialize
        time.sleep(1)
        
        # Main loop for OpenCV and hand tracking
        try:
            while cap.isOpened() and running:
                # Read frame from webcam
                success, frame = cap.read()
                if not success:
                    print("Failed to capture frame from camera")
                    break
                
                # Process frame and get controls
                try:
                    frame, controls = self.process_frame(frame)
                    
                    # Apply controls to MuJoCo model
                    self.data.ctrl[:] = controls
                    
                    # Step the simulation
                    mujoco.mj_step(self.model, self.data)
                    
                    # Display the frame with hand tracking
                    cv2.imshow("Hand Control", frame)
                except Exception as e:
                    print(f"Error processing frame: {e}")
                
                # Check for key press (use a short wait time)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    running = False
                    break
                    
        except Exception as e:
            print(f"Error in main loop: {e}")
        finally:
            # Signal the MuJoCo thread to stop
            running = False
            
            # Wait for the MuJoCo thread to finish
            if mujoco_thread.is_alive():
                mujoco_thread.join(timeout=1.0)
            
            # Release resources
            cap.release()
            cv2.destroyAllWindows()
            print("Cleanup complete")


def main():
    # Path to your MuJoCo XML model
    # Make sure to save your MuJoCo model from paste.txt as robot.xml in the same directory
    model_path = "mujoco_demo/robot.xml"
    
    # Create and run the bridge
    bridge = HandToRobotBridge(model_path)
    bridge.run()


if __name__ == "__main__":
    main()