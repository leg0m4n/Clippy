import cv2
import mediapipe as mp
import numpy as np
import time

class HandTracker:
    def __init__(self, static_mode=False, max_hands=2, min_detection_conf=0.5, min_tracking_conf=0.5):
        """
        Initialize the hand tracker with MediaPipe
        
        Args:
            static_mode: If set to False, the solution treats the input images as a video stream
            max_hands: Maximum number of hands to detect
            min_detection_conf: Minimum confidence value for hand detection to be considered successful
            min_tracking_conf: Minimum confidence value for the hand landmarks to be considered tracked successfully
        """
        self.static_mode = static_mode
        self.max_hands = max_hands
        self.min_detection_conf = min_detection_conf
        self.min_tracking_conf = min_tracking_conf
        
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.static_mode,
            max_num_hands=self.max_hands, 
            min_detection_confidence=self.min_detection_conf,
            min_tracking_confidence=self.min_tracking_conf
        )
        
        # MediaPipe drawing utilities
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_draw_styles = mp.solutions.drawing_styles
        
        # Hand landmark connections for custom visualization
        self.HAND_CONNECTIONS = self.mp_hands.HAND_CONNECTIONS
        
        # List of 21 hand landmarks and their names
        self.HAND_LANDMARKS = {
            0: "WRIST",
            1: "THUMB_CMC", 2: "THUMB_MCP", 3: "THUMB_IP", 4: "THUMB_TIP",
            5: "INDEX_FINGER_MCP", 6: "INDEX_FINGER_PIP", 7: "INDEX_FINGER_DIP", 8: "INDEX_FINGER_TIP",
            9: "MIDDLE_FINGER_MCP", 10: "MIDDLE_FINGER_PIP", 11: "MIDDLE_FINGER_DIP", 12: "MIDDLE_FINGER_TIP",
            13: "RING_FINGER_MCP", 14: "RING_FINGER_PIP", 15: "RING_FINGER_DIP", 16: "RING_FINGER_TIP",
            17: "PINKY_MCP", 18: "PINKY_PIP", 19: "PINKY_DIP", 20: "PINKY_TIP"
        }
        
        # Define phalangeal joints for angle calculation
        # Each tuple contains (start, mid, end) points for angle calculation and a name
        self.finger_joints = [
            (1, 2, 3, "Thumb MCP"),    # Thumb metacarpophalangeal joint
            (2, 3, 4, "Thumb IP"),     # Thumb interphalangeal joint
            (5, 6, 7, "Index PIP"),    # Index proximal interphalangeal joint
            (6, 7, 8, "Index DIP"),    # Index distal interphalangeal joint
            (9, 10, 11, "Middle PIP"), # Middle proximal interphalangeal joint
            (10, 11, 12, "Middle DIP"),# Middle distal interphalangeal joint
            (13, 14, 15, "Ring PIP"),  # Ring proximal interphalangeal joint
            (14, 15, 16, "Ring DIP"),  # Ring distal interphalangeal joint
            (17, 18, 19, "Pinky PIP"), # Pinky proximal interphalangeal joint
            (18, 19, 20, "Pinky DIP")  # Pinky distal interphalangeal joint
        ]
        
        # Colors for visualization
        self.landmark_color = (0, 255, 0)  # Green
        self.connection_color = (255, 0, 255)  # Purple
        self.fingertip_color = (255, 0, 0)  # Red for fingertips
        self.angle_color = (255, 255, 0)  # Yellow for angle text
        
    def find_hands(self, img, draw=True, flip_type=True):
        """
        Process image/frame to find hands
        
        Args:
            img: Image to process (BGR format from OpenCV)
            draw: Whether to draw landmarks on the image
            flip_type: Whether to flip the image horizontally (for webcam)
            
        Returns:
            img: Processed image with drawings if draw=True
        """
        # Flip the image horizontally for a more intuitive selfie-view display
        if flip_type:
            img = cv2.flip(img, 1)
            
        # Convert the BGR image to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Process the RGB image and get hand landmarks
        self.results = self.hands.process(img_rgb)
        
        # Draw hand landmarks if detected
        if self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img, 
                    hand_landmarks, 
                    self.HAND_CONNECTIONS,
                    self.mp_draw_styles.get_default_hand_landmarks_style(),
                    self.mp_draw_styles.get_default_hand_connections_style()
                )
                
        return img
    
    def find_positions(self, img, hand_no=0, draw=True):
        """
        Find the positions of hand landmarks
        
        Args:
            img: Image to process
            hand_no: Which hand to get positions for (if multiple detected)
            draw: Whether to draw points on the image
            
        Returns:
            landmark_list: List of landmark positions [id, x, y]
        """
        img_height, img_width, _ = img.shape
        landmark_list = []
        
        # Check if any hands were detected
        if self.results.multi_hand_landmarks:
            # Get specified hand (if exists)
            if len(self.results.multi_hand_landmarks) > hand_no:
                hand = self.results.multi_hand_landmarks[hand_no]
                
                # Get landmark positions
                for id, lm in enumerate(hand.landmark):
                    # Convert normalized coordinates to pixel coordinates
                    cx, cy = int(lm.x * img_width), int(lm.y * img_height)
                    landmark_list.append([id, cx, cy])
                    
                    # Draw landmarks with special highlighting for fingertips
                    if draw:
                        radius = 5
                        color = self.landmark_color
                        
                        # Highlight fingertips with different color and size
                        if id in [4, 8, 12, 16, 20]:  # Fingertips
                            radius = 8
                            color = self.fingertip_color
                            
                        cv2.circle(img, (cx, cy), radius, color, cv2.FILLED)
                        
                        # Add landmark name as text
                        if id in [0, 4, 8, 12, 16, 20]:  # Only show text for key points
                            cv2.putText(img, self.HAND_LANDMARKS[id], (cx, cy - 10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return landmark_list
    
    def find_world_positions(self, hand_no=0):
        """Extracts true 3D metric coordinates (x, y, z) in meters."""
        landmark_list_3d = []
        # Notice we use world_landmarks here!
        if self.results.multi_hand_world_landmarks:
            if len(self.results.multi_hand_world_landmarks) > hand_no:
                hand = self.results.multi_hand_world_landmarks[hand_no]
                for id, lm in enumerate(hand.landmark):
                    # We keep x, y, and z exactly as they are (in meters)
                    landmark_list_3d.append([id, lm.x, lm.y, lm.z])
        return landmark_list_3d
    
    def count_fingers(self, landmark_list):
        """
        Count raised fingers based on hand landmarks
        
        Args:
            landmark_list: List of landmark positions
            
        Returns:
            fingers: List of which fingers are up [thumb, index, middle, ring, pinky]
            count: Total number of raised fingers
        """
        if not landmark_list or len(landmark_list) < 21:
            return [0, 0, 0, 0, 0], 0
            
        fingers = []
        
        # Thumb: Compare x positions (horizontal position)
        # For right hand, if thumb tip is right of thumb IP, thumb is up
        # We need to check based on which hand is detected
        if landmark_list[4][1] > landmark_list[3][1]:
            fingers.append(1)
        else:
            fingers.append(0)
            
        # For other 4 fingers: compare y positions (vertical position)
        # If fingertip is above finger pip, finger is up
        tips = [8, 12, 16, 20]  # Fingertips
        pips = [6, 10, 14, 18]  # Finger PIPs (second joint)
        
        for tip, pip in zip(tips, pips):
            if landmark_list[tip][2] < landmark_list[pip][2]:
                fingers.append(1)
            else:
                fingers.append(0)
                
        return fingers, sum(fingers)
    
    def detect_gesture(self, fingers):
        """
        Detect basic hand gestures based on raised fingers
        
        Args:
            fingers: List of which fingers are up [thumb, index, middle, ring, pinky]
            
        Returns:
            gesture: String describing the detected gesture
        """
        if fingers == [0, 0, 0, 0, 0]:
            return "Fist"
        elif fingers == [0, 1, 0, 0, 0]:
            return "Pointing"
        elif fingers == [0, 1, 1, 0, 0]:
            return "Peace"
        elif fingers == [1, 1, 1, 1, 1]:
            return "Open Hand"
        elif fingers == [0, 0, 0, 0, 1]:
            return "Pinky"
        elif fingers == [1, 0, 0, 0, 1]:
            return "Rock On"
        elif fingers == [1, 1, 0, 0, 0]:
            return "Thumb Up"
        else:
            return "Unknown"
            
    def calculate_distance(self, point1, point2):
        """
        Calculate Euclidean distance between two points
        
        Args:
            point1: First point (x, y)
            point2: Second point (x, y)
            
        Returns:
            distance: Euclidean distance between points
        """
        return np.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)
        
    def calculate_finger_angles(self, landmark_list):
        """
        Calculate angles between finger segments
        
        Args:
            landmark_list: List of landmark positions
            
        Returns:
            angles_dict: Dictionary of joint angles
        """
        angles_dict = {}
        
        if not landmark_list or len(landmark_list) < 21:
            return angles_dict
        
        for start_idx, mid_idx, end_idx, joint_name in self.finger_joints:
            # Get coordinates
            start = (landmark_list[start_idx][1], landmark_list[start_idx][2])
            mid = (landmark_list[mid_idx][1], landmark_list[mid_idx][2])
            end = (landmark_list[end_idx][1], landmark_list[end_idx][2])
            
            # Calculate angle
            angle = self._calculate_angle(start, mid, end)
            angles_dict[joint_name] = angle
                    
        return angles_dict
        
    def draw_finger_angles(self, img, landmark_list):
        """
        Calculate and draw angles between finger segments
        
        Args:
            img: Image to draw on
            landmark_list: List of landmark positions
            
        Returns:
            img: Image with angle drawings
            angles_dict: Dictionary of joint angles
        """
        angles_dict = {}
        
        if not landmark_list or len(landmark_list) < 21:
            return img, angles_dict
        
        # Calculate and draw angles for each phalangeal joint
        for start_idx, mid_idx, end_idx, joint_name in self.finger_joints:
            # Get coordinates
            start = (landmark_list[start_idx][1], landmark_list[start_idx][2])
            mid = (landmark_list[mid_idx][1], landmark_list[mid_idx][2])
            end = (landmark_list[end_idx][1], landmark_list[end_idx][2])
            
            # Calculate angle
            angle = self._calculate_angle(start, mid, end)
            angles_dict[joint_name] = angle
            
            # Draw angle text near the middle point
            # Add a small offset to prevent text overlap
            offset_x = 15 if mid_idx % 4 == 0 else -15  # Alternate x offset based on finger
            offset_y = -15 if mid_idx in [3, 7, 11, 15, 19] else 15  # Different y offset for DIP joints
            
            text_position = (mid[0] + offset_x, mid[1] + offset_y)
            
            # Draw a small filled circle at the joint
            cv2.circle(img, mid, 8, self.angle_color, -1)
            
            # Draw the angle text with a dark background for better visibility
            text = f"{int(angle)}°"
            text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, 
                         (text_position[0] - 5, text_position[1] - text_size[1] - 5),
                         (text_position[0] + text_size[0] + 5, text_position[1] + 5),
                         (0, 0, 0), -1)
            
            cv2.putText(img, text, text_position, 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.angle_color, 2, cv2.LINE_AA)
                        
        return img, angles_dict
        
    def _calculate_angle(self, start, mid, end):
        """
        Calculate angle between three points
        
        Args:
            start: Start point (x, y)
            mid: Middle point (x, y)
            end: End point (x, y)
            
        Returns:
            angle: Angle in degrees
        """
        # Calculate vectors
        vector1 = np.array([start[0] - mid[0], start[1] - mid[1]])
        vector2 = np.array([end[0] - mid[0], end[1] - mid[1]])
        
        # Calculate dot product
        dot_product = np.dot(vector1, vector2)
        
        # Calculate magnitudes
        magnitude1 = np.linalg.norm(vector1)
        magnitude2 = np.linalg.norm(vector2)
        
        # Calculate angle
        if magnitude1 * magnitude2 == 0:
            return 0
            
        cos_angle = dot_product / (magnitude1 * magnitude2)
        
        # Handle floating point errors
        cos_angle = min(1.0, max(-1.0, cos_angle))
        
        # Convert to degrees
        angle = np.degrees(np.arccos(cos_angle))
        
        return angle


def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Check if webcam opened successfully
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    # Set camera resolution (adjust as needed)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Initialize hand tracker
    tracker = HandTracker(max_hands=2)
    
    # Variables for FPS calculation
    prev_time = 0
    curr_time = 0
    fps_values = []
    smooth_fps = 0
    
    # Main loop
    while True:
        # Read frame from webcam
        success, img = cap.read()
        
        if not success:
            print("Error: Failed to capture image from webcam")
            break
        
        # Find hands and landmarks
        img = tracker.find_hands(img)
        landmark_list = tracker.find_positions(img)
        
        # Process hand gestures if landmarks found
        if landmark_list:
            # Count raised fingers
            fingers, count = tracker.count_fingers(landmark_list)
            
            # Detect gesture
            gesture = tracker.detect_gesture(fingers)
            
            # Draw gesture information
            cv2.putText(img, f"Fingers: {count}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (255, 0, 0), 2)
            cv2.putText(img, f"Gesture: {gesture}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (255, 0, 0), 2)
            
            # Calculate and draw finger angles
            img, joint_angles = tracker.draw_finger_angles(img, landmark_list)
            
            # Example of distance between thumb and index finger
            if len(landmark_list) >= 9:  # Make sure we have enough landmarks
                thumb_tip = (landmark_list[4][1], landmark_list[4][2])
                index_tip = (landmark_list[8][1], landmark_list[8][2])
                
                # Draw line between thumb and index fingertips
                cv2.line(img, thumb_tip, index_tip, (0, 255, 255), 2)
                
                # Calculate and display distance
                distance = tracker.calculate_distance(thumb_tip, index_tip)
                center_x = (thumb_tip[0] + index_tip[0]) // 2
                center_y = (thumb_tip[1] + index_tip[1]) // 2
                cv2.putText(img, f"{int(distance)}px", (center_x, center_y), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                
                # Change color based on pinch gesture (close thumb and index finger)
                if distance < 40:  # Threshold for pinch detection
                    cv2.putText(img, "PINCH!", (center_x - 50, center_y - 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time
        
        # Smooth FPS display (moving average)
        fps_values.append(fps)
        if len(fps_values) > 10:
            fps_values.pop(0)
        smooth_fps = sum(fps_values) / len(fps_values)
        
        # Display FPS
        cv2.putText(img, f"FPS: {int(smooth_fps)}", (img.shape[1] - 150, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display frame
        cv2.imshow("Hand Tracking", img)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()