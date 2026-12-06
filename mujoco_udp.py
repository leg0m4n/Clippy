import mujoco
import mujoco.viewer
import time
import socket
import json
import numpy as np
from dex_retargeting.retargeting_config import RetargetingConfig

def setup_retargeter(urdf_path="mujoco_demo/robot.urdf"):
    robot_link_names = [
        "joint12_link", # Thumb Tip 
        "joint17_link", # Index Tip 
        "joint18_link", # Middle Tip 
        "joint19_link", # Ring Tip 
        "joint20_link"  # Pinky Tip
    ]
    dummy_indices = np.array([0, 1, 2, 3, 4])
    
    config = RetargetingConfig(
        urdf_path=urdf_path,
        type="position",
        target_link_names=robot_link_names,
        target_link_human_indices=dummy_indices,
    )
    return config.build()

def run_optimized_mujoco(xml_path="mujoco_demo/robot.xml", urdf_path="mujoco_demo/robot.urdf", udp_ip="127.0.0.1", udp_port=5005):
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    retargeter = setup_retargeter(urdf_path)
    
    # Map actuators to solver (same as before)
    actuator_joint_ids = [model.actuator_trnid[i][0] for i in range(model.nu)]
    actuator_joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) for jid in actuator_joint_ids]
    solver_joint_names = retargeter.joint_names
    solver_name_to_idx = {name: i for i, name in enumerate(solver_joint_names)}
    
    actuator_to_solver_map = []
    for name in actuator_joint_names:
        actuator_to_solver_map.append(solver_name_to_idx.get(name, None))

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((udp_ip, udp_port))
    sock.setblocking(False) 
    
    print(f"Optimizer running. Listening on {udp_ip}:{udp_port}")
    
    # --- NEW: FILTERING & SCALING PARAMETERS ---
    smoothed_fingertips = None
    smoothing_factor = 0.3  # Lower = smoother/slower. Higher = faster/jittery.
    robot_scale_factor = 0.7 # Shrinks your hand data so the robot doesn't over-extend.
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            
            try:
                message, _ = sock.recvfrom(4096)
                flat_keypoints = json.loads(message.decode('utf-8'))
                
                human_keypoints_3d = np.array(flat_keypoints).reshape((21, 3))
                target_indices = [4, 8, 12, 16, 20]
                fingertips_3d = human_keypoints_3d[target_indices]
                
                # 1. Localize to the wrist
                wrist_3d = human_keypoints_3d[0]
                local_fingertips = fingertips_3d - wrist_3d
                
                # 2. Scale the hand down to match the robot's physical reach
                scaled_fingertips = local_fingertips * robot_scale_factor
                
                # 3. Apply Exponential Moving Average (EMA) to kill the jitter
                if smoothed_fingertips is None:
                    smoothed_fingertips = scaled_fingertips
                else:
                    smoothed_fingertips = (smoothing_factor * scaled_fingertips) + ((1 - smoothing_factor) * smoothed_fingertips)
                
                # Feed the smoothed, scaled points to the solver
                qpos_optimal = retargeter.retarget(smoothed_fingertips)
                
                for i in range(model.nu):
                    solver_idx = actuator_to_solver_map[i]
                    if solver_idx is not None:
                        data.ctrl[i] = qpos_optimal[solver_idx]
                
            except BlockingIOError:
                pass 
            except json.JSONDecodeError:
                pass 
            except Exception as e:
                print(f"IK Solver Error: {e}")
                
            mujoco.mj_step(model, data)
            viewer.sync()
            
            time_until_next = model.opt.timestep - (time.time() - step_start)
            if time_until_next > 0:
                time.sleep(time_until_next)

if __name__ == "__main__":
    run_optimized_mujoco()