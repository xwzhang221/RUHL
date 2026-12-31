# RUHL Four-Layer Pure-Code Architecture

Unlike Code-as-Policies frameworks that orchestrate pretrained perception APIs (e.g., SAM, VLM detectors) and external motion planners, every layer of RUHL's inference stack is implemented in pure Python using only `NumPy`, `OpenCV`, and `SciPy`.

## Stack Breakdown

| Layer | Modules | Responsibility |
| :--- | :--- | :--- |
| **L0: Kinematics & Control** | `arm.py`, `motion.py` | Explicit 6-DoF ARX X5 forward kinematics (`chain()`), 14-step numerical IK (`solve_ik()`), smooth joint-space interpolation, bimanual collision-aware resets, and cross-table arm handoffs (`transfer(..., relay=True)`). |
| **L1: Pure-RGB 3D Geometry** | `eyes.py`, `vision.py`, `regions.py` | Camera intrinsics/extrinsics alignment, quadratic illumination + Lab background modeling (`background()`), contour/edge extraction, and 3D metric shape fitting (`fit_circle_3d()`, `fit_cube_3d()`). |
| **L2: Wrist Servo & Specialized Perception** | `plug_key.py`, `precision_skills.py`, `digits.py`, `dynamic_mem.py`, etc. | Two-view wrist stereo triangulation (`_stereo()`, `_fuse_sockets()`), sphere cone tangent SVD (`_mallet_rays()`), homography-rectified topological OCR (`rectify_digit()`), conveyor motion tracking, and gripper-aperture slip/miss recovery. |
| **L3: Event-Driven Coroutine Policy** | `deploy.py`, `model.py`, `policy.py`, `router.py`, `language.py`, `skills.py` | Locked input whitelist (`deploy.py`) feeding a Python generator (`yield` / `yield from`) state machine. Motion chunks execute with zero vision overhead, pausing (`yield None`) only at explicit observation barriers so steady-state inference stays under 1 ms per step on CPU. |
