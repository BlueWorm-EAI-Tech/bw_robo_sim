# robot_only

Robot-only MuJoCo scene for `std_wholebody`, separate from `pick_and_place`.

## Contents

- `scene.xml` — floor and the v1 robot; no table or manipulable objects
- `task.json` — default joint targets used when the scene is reset

## Model and actuators

Uses the product robot meshes under `products/std_wholebody/assets/robot/meshes`.
Actuated joints are the lift (`C_joint`), left and right arm Degree1–8, and head Degree1/Degree3.
Finger Degree9 follows Degree8 through the scene equality constraints.

## Default pose

`task.json` `home` sets a neutral dual-arm pose with lift at `-0.100` m.
Head targets in `home` are zero. This pose is independent of the pick-and-place task home.

## Related tools

Replay and joint-consistency checks against recorded teleop data live in
`scripts/compare_robot_only_replay.py`. Evidence outputs go under
`evidence/robot_only_compare/`.
