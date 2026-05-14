# Sim, CheatCode, logging, and observation images

This guide runs the AIC eval stack, the CheatCode policy, records a ROS 2 bag, and optionally saves frames from `/observations` (live or from the bag).

## Prerequisites

- `distrobox` with the `aic_eval` image (see project [Getting Started](../docs/getting_started.md)).
- Host workspace with Pixi for `aic_model` (e.g. `~/ws_aic/src/aic`).

## 1. Start simulation + engine (inside `aic_eval`)

Open a terminal:

```bash
distrobox enter -r aic_eval
```

Start eval with ground truth, engine-managed board/cable (do not pre-spawn board/cable from bringup), and a single-trial config such as [cheatcode_task_1.yaml](../aic_engine/config/cheatcode_task_1.yaml):

```bash
/entrypoint.sh \
  ground_truth:=true \
  start_aic_engine:=true \
  spawn_task_board:=false \
  spawn_cable:=false \
  aic_engine_config_file:=~/ws_aic/src/aic/aic_engine/config/cheatcode_task_1.yaml
```

Leave this running. Other configs:

- `cheatcode_task_2.yaml`, `cheatcode_task_3.yaml` — same task target as the demo (`sfp_port_0` → `nic_card_mount_0`); scene board pose and small layout tweaks match `cheatcode_demo_config.yaml` trials `trial_2` and `trial_3`.
- `cheatcode_demo_config.yaml` — three trials with small scene variations.

## 2. Run CheatCode policy (host, Pixi)

In a **second** terminal on the host (outside distrobox is fine):

```bash
cd ~/ws_aic/src/aic
pixi run ros2 run aic_model aic_model \
  --ros-args \
  -p use_sim_time:=true \
  -p policy:=aic_example_policies.ros.CheatCode
```

Start this shortly after entrypoint is up. You may see a brief lifecycle warning before `on_activate()`; then look for `Goal accepted` and `CheatCode.insert_cable()`.

## 3. Record a bag (second `aic_eval` terminal)

Open **another** `distrobox enter -r aic_eval` session. Every new shell needs the workspace and Zenoh client settings so `ros2` sees the same graph as entrypoint:

```bash
distrobox enter -r aic_eval
cd ~/ws_aic/src/aic
source /ws_aic/install/setup.bash

export RMW_IMPLEMENTATION=rmw_zenoh_cpp
export ZENOH_ROUTER_CONFIG_URI=/aic_zenoh_config.json5
export ZENOH_CONFIG_OVERRIDE=';transport/shared_memory/enabled=false;connect/endpoints=["tcp/127.0.0.1:7447"]'

ros2 daemon stop
ros2 topic list
```

You should see topics such as `/observations`, `/joint_states`, `/aic_controller/controller_state`. Then record:

```bash
mkdir -p ~/dataset

ros2 bag record \
  --compression-mode file \
  --compression-format zstd \
  -o ~/dataset/cheatcode_task1_run \
  /observations \
  /aic_controller/pose_commands
```

Stop with `Ctrl-C` when the trial finishes. `/observations` already bundles camera images and controller state; adding raw `/left_camera/image` etc. duplicates data and grows the bag quickly.

If the bag uses MCAP vs sqlite, check with:

```bash
ros2 bag info ~/dataset/cheatcode_task1_run
```

## 4. Save images from `/observations` in the bag

Use the container ROS Python (not `pixi run python`) so `rosbag2` plugins resolve:

```bash
distrobox enter -r aic_eval
cd ~/ws_aic/src/aic
source /ws_aic/install/setup.bash

python3 scripts/save_observation_image.py \
  --bag ~/dataset/cheatcode_task1_run \
  --storage-id mcap \
  --camera left \
  --output "$HOME/dataset/obs_frames/{camera}_{index:06d}.png" \
  --interval-sec 1.0 \
  --max-frames 10
```

Use `--storage-id sqlite3` if the bag is sqlite. `--interval-sec` uses the image message timestamp: at ~20 Hz, `1.0` saves about one frame per second of logged time.

## 5. Save images live (optional)

With entrypoint running and the same `source` + Zenoh exports as in step 3:

```bash
cd ~/ws_aic/src/aic
source /ws_aic/install/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
export ZENOH_ROUTER_CONFIG_URI=/aic_zenoh_config.json5
export ZENOH_CONFIG_OVERRIDE=';transport/shared_memory/enabled=false;connect/endpoints=["tcp/127.0.0.1:7447"]'

python3 scripts/save_observation_image.py \
  --camera left \
  --output "$HOME/dataset/obs_live/{camera}_{index:06d}.png" \
  --interval-sec 1.0 \
  --max-frames 10
```

Do not pass `--bag` for live mode.

## Related scripts

| Script | Purpose |
|--------|---------|
| [save_observation_image.py](save_observation_image.py) | Save left/center/right image from `/observations` (live or bag), optional 1 Hz by stamp. |
| [republish_observation_image.py](republish_observation_image.py) | Republish one camera field as `sensor_msgs/Image` for `rqt_image_view`. |
| [convert_cheatcode_bag_to_lerobot.py](convert_cheatcode_bag_to_lerobot.py) | Bag → LeRobot dataset (host: `pixi run --as-is` after `source` in eval if needed; see script help). |

## Troubleshooting

| Symptom | What to try |
|---------|-------------|
| `ros2 topic list` only shows `/rosout` | Ensure entrypoint is running; `source /ws_aic/install/setup.bash`; set Zenoh exports; `ros2 daemon stop`; confirm `ss -lntp \| grep 7447` shows `rmw_zenohd`. |
| `rosbag2_cpp` / `rosbag2_storage` not found with `pixi run` | For bag playback and `save_observation_image.py --bag`, use `python3` after `source /ws_aic/install/setup.bash` inside `aic_eval`, not `pixi run python`. |
| Two boards/cables | Launch with `spawn_task_board:=false spawn_cable:=false` when using `start_aic_engine:=true`. |
