# --- 1. THE "WE DON'T NEED PYRENDER" PATCH ---
import sys
from unittest.mock import MagicMock
sys.modules['pyrender'] = MagicMock()

# --- 2. THE SAFE CHUMPY & NUMPY 2.0 PATCH ---
import inspect
if not hasattr(inspect, 'getargspec'):
    inspect.getargspec = inspect.getfullargspec

import numpy as np
np.bool = np.bool_
np.int = np.int32
np.float = np.float64
np.complex = np.complex128
np.object = object
np.unicode = np.str_
np.str = np.str_
# ---------------------------------------------

import cv2
import torch
import socket
import json
from pathlib import Path

# HaMeR Imports
from hamer.models import load_hamer, DEFAULT_CHECKPOINT
from hamer.utils import recursive_to
from hamer.datasets.vitdet_dataset import ViTDetDataset
from vitpose_model import ViTPoseModel 


def draw_wireframe_hand(img, vertices_2d, faces, color=(0, 255, 0), thickness=1):
    """
    Draws a 3D wireframe mesh on a 2D image using pure OpenCV.
    """
    # Convert vertices to integer pixel coordinates
    pts = np.round(vertices_2d).astype(np.int32)
    
    # Extract the triangles based on MANO faces
    triangles = pts[faces]
    
    # Draw all triangles at once for speed
    cv2.polylines(img, triangles, isClosed=True, color=color, thickness=thickness)
    
    return img

def make_batch_mps_friendly(batch, device):
    """Recursively casts float64 to float32 before moving to Apple MPS."""
    if isinstance(batch, dict):
        return {k: make_batch_mps_friendly(v, device) for k, v in batch.items()}
    elif isinstance(batch, torch.Tensor):
        if batch.dtype == torch.float64:
            batch = batch.to(torch.float32)
        return batch.to(device)
    return batch

class HamerUDPTracker:
    def __init__(self, udp_ip="127.0.0.1", udp_port=5005):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.target_address = (udp_ip, udp_port)
        self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        
        print(f"Loading HaMeR on {self.device}...")
        self.model, self.model_cfg = load_hamer(DEFAULT_CHECKPOINT)
        self.model = self.model.to(self.device).eval()
        self.detector = ViTPoseModel(self.device)

        # Re-indexing MANO (HaMeR) to MediaPipe format (for your MuJoCo solver)
        self.mano_to_mediapipe = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]

    def run(self):
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            success, img = cap.read()
            if not success: break
            
            img_rgb = cv2.cvtColor(cv2.flip(img, 1), cv2.COLOR_BGR2RGB)
            bboxes = self.detector.predict(img_rgb)
            
            if bboxes is not None and len(bboxes) > 0:
                is_right = np.array([True]) # Tell the model to treat this as a Right hand
                dataset = ViTDetDataset(self.model_cfg, img_rgb, bboxes, is_right)
                raw_batch = next(iter(torch.utils.data.DataLoader(dataset)))
                batch = make_batch_mps_friendly(raw_batch, self.device)
                
                with torch.no_grad():
                    out = self.model(batch)
                    
                # --- 1. EXTRACT DATA FOR MUJOCO ---
                pred_3d = out['pred_keypoints_3d'].cpu().numpy()[0]
                flat_keypoints = pred_3d[self.mano_to_mediapipe].flatten().tolist()
                
                # Send to Physics Node
                self.sock.sendto(json.dumps(flat_keypoints).encode('utf-8'), self.target_address)
                
                # --- 2. EXTRACT DATA FOR VISUALIZATION ---
                pred_vertices = out['pred_vertices'][0].cpu().numpy()
                pred_cam = out['pred_cam'][0].cpu().numpy()
                
                # Get bounding box center and size for projection
                x, y, w, h = bboxes[0]
                center_x = x + (w / 2.0)
                center_y = y + (h / 2.0)
                # MediaPipe box is tight; HaMeR expands it (usually by a factor around 1.2)
                box_size = max(w, h) * 1.2 
                
                # Weak perspective projection math
                scale = pred_cam[0]
                tx = pred_cam[1]
                ty = pred_cam[2]
                
                # Translate, scale, and map back to pixel coordinates
                vertices_2d = pred_vertices[:, :2] + np.array([tx, ty])
                vertices_2d = vertices_2d * scale
                vertices_2d = (vertices_2d * (box_size / 2.0)) + np.array([center_x, center_y])
                
                # Draw the wireframe directly onto the original image
                mano_faces = self.model.mano.faces
                img = draw_wireframe_hand(img, vertices_2d, mano_faces, color=(0, 255, 150), thickness=1)
                
                cv2.putText(img, "HaMeR MESH ACTIVE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 150), 2)

            # Show the final image with the overlay
            cv2.imshow("HaMeR Tracking", img)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
            
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = HamerUDPTracker()
    app.run()