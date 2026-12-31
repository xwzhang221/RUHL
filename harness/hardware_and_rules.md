# RoboDojo RUHL Engineering Spec & Strict Non-Hacking Rules

## Strict Anti-Hacking & Zero-Training Rules (NEVER VIOLATE)
1. **Inputs (enforced by `deploy.py:clean(o)`, DO NOT MODIFY `deploy.py`)**:
   - `vision`: `cam_head`, `cam_left_wrist`, `cam_right_wrist` -> ONLY `color` (480x640x3 uint8 RGB), `intrinsic_matrix` (3x3), `extrinsic_matrix` (4x4, OpenGL convention: `R_cv = T[:3,:3] @ diag(1,-1,-1)`).
   - `state`: `left`/`right` `arm_joint_state` (6,), `ee_pose` (7: x,y,z,qw,qx,qy,qz), `ee_joint_state` (1: 0.0=closed, 1.0=fully open ~8.8cm).
   - `instruction`: natural language task string.
2. **ZERO Cheating**: No depth, no segmentation, no object ground-truth poses, no rewards, no task_name/seed/layout_id, no reading simulator internals or env/task files at runtime, no modifying evaluator.
3. **ZERO Training / Pure Code (Heuristic Learning)**: No pretrained model weights (no VLM/VLA/YOLO/SAM/OCR weights), no demonstration datasets, no gradient training. Pure Python + NumPy + OpenCV + SciPy (+ skimage/shapely/sklearn if needed) algorithmic perception, geometry, kinematics, visual servoing, and planning.
4. **Allowed chunk sizes**: `deploy.py` executes `len(chunks[0])` steps per query (4-8 steps are valid, must be consistent across batch).

## Verified ARX X5 Dual-Arm Hardware Geometry (from X5A.urdf & live calibration)
- Left base: `[-0.30, -0.45, 0.765]`, heading `+pi/2` (facing `+y`)
- Right base: `[+0.30, -0.45, 0.765]`, heading `+pi/2` (facing `+y`)
- Table top plane: `z = 0.765` (same as `mean(base_z)`), table spans `x in [-0.70, 0.70]`, `y in [-0.60, 0.50]`; active workspace `x in [-0.52, 0.52]`, `y in [-0.33, 0.31]`.
- Exact X5A.urdf kinematic chain (base_link -> link6, verified to 0.03 mm error):
  - joint1: origin `[0, 0, 0.0605]`, rpy `[0, 0, 0]`, axis `[0, 0, 1]`
  - joint2: origin `[0.02, 0, 0.04]`, rpy `[0, 0, 0]`, axis `[0, 1, 0]`
  - joint3: origin `[-0.264, 0, 0]`, rpy `[pi, 0, 0]`, axis `[0, 1, 0]`
  - joint4: origin `[0.245, 0, -0.056]`, rpy `[0, 0, 0]`, axis `[0, 1, 0]`
  - joint5: origin `[0.06775, 0.0005, -0.0865]`, rpy `[0, 0, 0]`, axis `[0, 0, 1]`
  - joint6: origin `[0.02895, 0, 0.0865]`, rpy `[-pi, 0, 0]`, axis `[1, 0, 0]` (limit `[-3.14, 3.14]`)
- End-effector (`link6`) axes:
  - `+X`: approach direction (palm -> fingertips). Grasp tip center is at `[0.145, 0, 0]` in `link6` frame.
  - `+Y`: gripper jaw opening axis (`joint7` +Y, `joint8` -Y, each `[0, 0.044]` m -> max inner opening ~8.8 cm).
  - `+Z`: top of gripper where wrist camera mounts.
- Exact wrist camera mount offset in `link6` frame: `[0.08484, 0.0, 0.05094]` (constant to 0.01 mm!).
- Control rate: 25 Hz (`dt_step = 0.04s`), actuator `velocity_limit_sim = 5.0 rad/s` (max 0.20 rad/step; 0.08-0.11 rad/step smooth in free space, 0.035-0.05 rad/step in precision contact), `stiffness = 4400`, `damping = 40`.
- Parallel env offset: `cam_*_extrinsic_matrix[:3, 3]` is in global Isaac multi-env coordinates; subtract `shift = mean_s(wrist_T[:3,3] - ee_pose[:3] - R_ee @ [0.08484, 0, 0.05094])` to map ALL 3 cameras (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) into exact local robot frame!
