# Clippy

Webcam teleoperation of a simulated dexterous robotic hand. A camera tracks your hand, the 3D keypoints are retargeted onto the robot's joints, and the result drives a hand model in [MuJoCo](https://mujoco.org/).

The robot is based on Will Cogley's robotic hand, in my opinion the most dexterous open-source robotic hand.

![mujoco_sim_demo](preview.webp)

## How it works

The current pipeline is two processes connected over UDP:

```
 webcam
   │
   ▼
 tracker (one of)                        UDP 127.0.0.1:5005           mujoco_udp.py
 ├─ tracker_udp.py   MediaPipe Hands  ──► JSON list of 63 floats ──►  ├─ wrist-relative + scale 0.7
 └─ hamer_udp.py     HaMeR (MANO)         (21 keypoints × xyz,        ├─ EMA smoothing
                                           MediaPipe ordering)        ├─ dex-retargeting IK on robot.urdf
                                                                      └─ data.ctrl → MuJoCo viewer
```

1. **Tracking.** The tracker reads the webcam, estimates 21 3D hand keypoints in MediaPipe order (0 = wrist, 1–4 thumb, 5–8 index, 9–12 middle, 13–16 ring, 17–20 pinky), and sends them as a JSON array of 63 floats over UDP.
2. **Retargeting.** `mujoco_udp.py` takes the five fingertips (4, 8, 12, 16, 20), subtracts the wrist, scales by 0.7 to match the robot's size, smooths them with an exponential moving average (α = 0.3), and passes them to a [dex-retargeting](https://github.com/dexsuite/dex-retargeting) position optimizer. The optimizer solves for the joint angles that put the robot's chosen links at those points.
3. **Simulation.** The solved joint angles are written to `data.ctrl` and drive the MuJoCo position actuators. The viewer runs at the model's timestep.

The tracker and the simulator run as separate processes, so you can swap the tracker (MediaPipe ↔ HaMeR) without touching the simulation. Keeping OpenCV windows and the MuJoCo viewer in different processes also avoids the GUI threading problems the earlier single-process scripts ran into on macOS.

## The robot model

`mujoco_demo/robot.xml` is the MJCF model. It loads one STL mesh per link (scaled mm → m) and defines 20 hinge joints, each limited to ±0.785 rad (±45°), with one position actuator per joint (`kp` 10 at the wrist down to 3 at the fingertips).

All bodies sit at the world origin, and each joint's `pos` and `axis` are given in **global** coordinates. That is how the CAD export came out. It works in MuJoCo, but it means body frames carry no geometric information.

Kinematic tree (`joint2` is the parent of all five chains):

| Chain | Joints | Likely finger (from joint positions) |
|---|---|---|
| Wrist | `joint1` → `joint2` | 2-DOF wrist |
| A | `joint3` → `joint8` → `joint13` → `joint17` | pinky (farthest from thumb) |
| B | `joint4` → `joint9` → `joint14` → `joint18` | ring |
| C | `joint5` → `joint10` → `joint15` → `joint19` | middle (longest) |
| D | `joint6` → `joint11` → `joint16` → `joint20` | index (next to thumb) |
| E | `joint7` → `joint12` | thumb (2 DOF) |

Actuators are ordered `joint1`…`joint20`, so `ctrl[2:7]` are the *first* joints of the five chains, not one finger. The early scripts assumed a different layout (see below).

`mujoco_demo/robot.urdf` is a skeleton URDF made from the MJCF by `make_urdf.py`, because dex-retargeting needs a URDF. It walks the body tree, turns each MJCF joint into a revolute URDF joint whose origin is the offset from the parent's pivot, and keeps the global axes (every link has identity rotation, so they stay valid). It has no meshes or inertia.

## Repository layout

| Path | What it is |
|---|---|
| `tracker_udp.py` | MediaPipe tracker. Sends world landmarks (metres, hand-centred) over UDP. |
| `mujoco_udp.py` | UDP receiver, dex-retargeting IK and MuJoCo viewer. **The current simulator.** |
| `make_urdf.py` | Generates `mujoco_demo/robot.urdf` from `mujoco_demo/robot.xml`. |
| `hand_tracking.py` | `HandTracker` class wrapping MediaPipe Hands: 2D landmarks, world landmarks, finger counting, gestures, joint-angle overlay. Run on its own for a webcam demo. |
| `bridge.py` | Earlier attempt: single process, per-joint heuristic mapping from 2D landmarks. |
| `hand_control.py` | Earliest attempt: fingertip pixel height → all joints of that finger. |
| `headless_control.py` | Like `hand_control.py`, without the OpenCV window (for macOS GUI-thread issues). |
| `mujoco_demo/` | MJCF model, generated URDF, STL meshes, and `view_robot.py` (plain viewer). |
| `assets/` | Base part in OBJ/STL/MTL. |
| `hamer_patches/` | Changes to the `hamer` submodule: `hamer_udp.py` and `vitpose_model.patch`. |
| `hamer/` | Submodule: [HaMeR](https://github.com/geopavlakos/hamer), a transformer-based 3D hand mesh estimator. |
| `detectron2/` | Submodule: [detectron2](https://github.com/facebookresearch/detectron2), a dependency of HaMeR's original detection pipeline. |
| `onshape-mcp/` | Submodule: [Onshape MCP server](https://github.com/hedless/onshape-mcp), for working with Onshape CAD from an MCP client. No script in this repo uses it. |

## Setup

Developed with Python 3.12 on macOS, using mujoco 3.2.7, mediapipe 0.10.21, dex_retargeting 0.5.0, numpy 2.3, torch 2.x.

```sh
git clone --recurse-submodules https://github.com/leg0m4n/Clippy.git
cd Clippy
pip install mujoco mediapipe opencv-python numpy dex-retargeting
```

To regenerate the URDF after editing `robot.xml`:

```sh
python make_urdf.py
```

### HaMeR (optional)

1. Follow the install steps in `hamer/README.md`, including `fetch_demo_data.sh` and the MANO right-hand model, which needs a separate registration. Together these come to about 12 GB.
2. Apply the local changes:

   ```sh
   git -C hamer apply ../hamer_patches/vitpose_model.patch
   cp hamer_patches/hamer_udp.py hamer/
   ```

## Running

All commands run from the repo root unless noted otherwise.

**View the model only**

```sh
cd mujoco_demo && python view_robot.py
```

**MediaPipe → MuJoCo (current pipeline)**

```sh
# terminal 1: simulator, starts listening on UDP 5005
python mujoco_udp.py

# terminal 2: tracker; press q in the camera window to stop
python tracker_udp.py
```

**HaMeR → MuJoCo**

```sh
python mujoco_udp.py                 # terminal 1
cd hamer && python hamer_udp.py      # terminal 2
```

**Legacy single-process demos**

```sh
python hand_tracking.py      # MediaPipe overlay only: gestures, angles, pinch
python bridge.py             # heuristic per-joint mapping
python hand_control.py       # fingertip-height mapping
python headless_control.py   # same, without the camera window
```

## What was tried

### 1. Direct heuristic mapping from 2D landmarks

The first scripts (`hand_control.py`, `headless_control.py`, `bridge.py`) ran MediaPipe and MuJoCo in one process and computed each joint command by hand from **pixel** landmarks:

- `hand_control.py` mapped the fingertip's pixel *y* to every joint of that finger, with a fixed offset and scale (`(y - 300) / 200`).
- `headless_control.py` computed one "curl" value per finger (fingertip *y* below the knuckle, in pixels) and copied it to every joint of that finger. It drops the OpenCV window because running `cv2.imshow` alongside the MuJoCo viewer was unreliable on macOS.
- `bridge.py` mapped landmarks joint by joint: 2D three-point angles for flexion, the wrist→middle-MCP direction for wrist flexion, pixel distance between MCPs for abduction, and a 50/50 smoothing filter.

**Why it was dropped:**
- 2D pixel geometry changes with distance from the camera and with hand rotation, so the same pose gave different commands.
- The constants (pixel thresholds, angle ranges) had to be tuned by hand and broke easily.
- These scripts assumed a joint order (2 wrist, 3 thumb, then 4 per finger) that doesn't match the model, whose actuators are ordered `joint1`…`joint20` across the chains (see the table above). Many commands went to the wrong joints.

### 2. Split processes, 3D keypoints, IK retargeting

`tracker_udp.py` + `mujoco_udp.py` replaced the heuristics with:

- MediaPipe **world landmarks** (metric 3D, hand-centred) instead of pixels.
- A **UDP** link between the tracker and the simulator, which also solved the GUI threading issue.
- **Optimization-based retargeting** with dex-retargeting's `position` mode: solve for joint angles that put the robot's fingertip links at the scaled human fingertip positions. This needed a URDF, hence `make_urdf.py`.
- Wrist-relative coordinates, a 0.7 scale factor so the robot isn't asked to reach past its workspace, and EMA smoothing to reduce jitter.

### 3. HaMeR as a stronger 3D hand estimator

MediaPipe's depth estimate is weak, especially under self-occlusion (fist, pinch). HaMeR fits a full MANO hand mesh and gives much more plausible 3D poses. `hamer_udp.py` sends keypoints in the same UDP format, so `mujoco_udp.py` works unchanged. Getting it to run on a Mac took several workarounds:

- **No ViTPose/mmpose:** `vitpose_model.patch` replaces HaMeR's ViTPose whole-body detector with a MediaPipe hand detector that returns a bounding box.
- **No pyrender:** it's mocked out with `MagicMock`, and the mesh is drawn as an OpenCV wireframe using HaMeR's weak-perspective camera instead.
- **NumPy 2 / Python 3.12 compatibility for chumpy:** restores the `np.bool`, `np.int`, … aliases and `inspect.getargspec`.
- **Apple MPS:** casts float64 tensors to float32 before moving them to the GPU.

## Known issues

These come from reading the code. Fix them before tuning anything else.

- **HaMeR keypoints are reordered twice.** HaMeR's MANO wrapper (`hamer/hamer/models/mano_wrapper.py`) already returns joints in OpenPose order, which matches MediaPipe's. `hamer_udp.py` applies the same `mano_to_openpose` permutation again, so the "fingertips" sent are mostly other joints (index 4 is actually the ring tip; 8, 12 and 16 land on pinky joints). Fix: send `pred_keypoints_3d` without reindexing.
- **HaMeR bounding-box format.** `ViTDetDataset` expects boxes as `[x1, y1, x2, y2]`, but the patched detector returns `[x, y, w, h]`, so the crop centre and size are wrong. HaMeR's demo also passes BGR images, while `hamer_udp.py` passes RGB. The detector runs on a flipped frame but the overlay is drawn on the unflipped one.
- **Retarget targets are joint pivots, not fingertips.** Because every MJCF body sits at the origin, each URDF link frame lands on its joint's pivot. `joint17_link` and the others are the last *joint* of each finger, not the tip.
- **Finger labels in `mujoco_udp.py` may be mirrored.** It labels `joint17_link` "index" and `joint20_link` "pinky", but from the joint positions chain A (`joint17`) is farthest from the thumb and chain D (`joint20`) is next to it. Check this in the viewer, especially since `HandTracker` mirrors the image by default.
- **No rotation between the human and robot frames.** Keypoints are translated to the wrist and scaled, but never rotated into the robot's palm frame, so the targets lie along the camera axes rather than the robot's.
- **URDF limits are wider than the sim's.** `make_urdf.py` writes ±1.57 rad, while the MJCF joints and actuators are limited to ±0.785 rad. The solver plans poses that MuJoCo then clamps.
- **Unrealistic dynamics.** Placeholder inertias (`diaginertia="1 1 1"` on the base, `0.1` on finger links), `armature="1"` and `damping="1"` make the fingers heavy and slow to follow. All geoms have `contype="0" conaffinity="0"`, so nothing collides and the hand can't grasp anything.
- `view_robot.py` loads `robot.xml` by relative path, so it only works when run from inside `mujoco_demo/`.
- The camera index (0), resolution and UDP address/port are hard-coded.

## How it could be improved

### Retargeting
- **Use vector retargeting instead of absolute positions.** dex-retargeting's `vector` and `dexpilot` modes match wrist→fingertip and finger-to-finger vectors. They are less sensitive to hand size and placement than absolute fingertip positions, and DexPilot handles pinches explicitly.
- **Add real fingertip targets.** Add a `<site>` at each fingertip in the MJCF, and have `make_urdf.py` emit a fixed "tip" link there. Also copy each joint's real `range` into the URDF `<limit>`.
- **Align the frames.** Build a palm frame from the wrist, index MCP, middle MCP and pinky MCP keypoints. Rotate the keypoints into it, then into the robot's palm frame. Drive the two wrist joints from the palm's orientation relative to the forearm, separately from the fingers.
- **Consider skipping the URDF.** IK straight on the MJCF (e.g. with [mink](https://github.com/kevinzakka/mink)) would remove the second model that can drift out of sync.
- **Per-user calibration.** Record an open hand, a fist and a pinch at startup to set the scale and per-joint ranges, instead of a fixed 0.7.

### Tracking
- Fix the HaMeR issues above, then compare MediaPipe vs HaMeR on the same recorded clips.
- Speed up HaMeR: its ViT-H backbone is the bottleneck. Try half precision on MPS, or run HaMeR every few frames and let MediaPipe fill in between.
- Try newer, faster hand-mesh models such as WiLoR.
- Use confidence: drop low-confidence frames and hold the last pose (or ease to a neutral one) when the hand is lost, instead of freezing on stale data.
- Replace the EMA with a One Euro filter: low lag on fast moves, strong smoothing when still.

### Communication
- Add a timestamp and sequence number to each packet, and drain the socket to the newest packet each step, so latency doesn't build up.
- Send packed binary floats (`struct`/NumPy) instead of JSON.
- Record keypoint streams to a file and add a replay mode, so retargeting can be tuned and tested without a camera.

### Simulation model
- Compute real masses and inertias from the meshes (or let MuJoCo infer them with `inertiafromgeom`), and lower `armature` and `damping` to realistic values.
- Enable collisions with simple collision geoms (capsules per phalanx) so the hand can grasp objects. Add a few test objects to the scene.
- Model the real hand's joint couplings with `<equality>` or `<tendon>` constraints if some joints are linked mechanically.
- Match actuator gains and limits to the real servos, so the sim's behaviour carries over to hardware.

### Path to the physical hand
- Add an output stage that converts `data.ctrl` (or the retargeted `qpos`) to servo commands, e.g. over serial to the hand's controller, with per-servo offset, direction and range calibration.
- Run sim and hardware side by side from the same retargeted stream, to compare them and as a safety check.

### Repository hygiene
- Add a `requirements.txt` or `pyproject.toml` with pinned versions, and a `.gitignore` for `.DS_Store` and `__pycache__/`. Both are currently committed.
- Move the legacy scripts into `legacy/`, or delete them.
- Replace hard-coded paths, ports, camera index and tuning constants with CLI flags or a config file.
- Fork HaMeR and point the submodule at the fork, so the patch files aren't needed.
- Add small tests: URDF generation round-trip, retargeting a recorded pose to known joint angles, and the keypoint ordering check that would have caught the HaMeR reindexing bug.
