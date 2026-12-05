# Final project — SO-100 cube push

Printable A3 workspace + ArUco cube, then LeRobot control / RL on the real arm.

- **Run every mode:** [docs/RUN.md](docs/RUN.md)
- **Design / progress:** [docs/PROGRESS.md](docs/PROGRESS.md)

## Layout

```
final_project/
  scripts/          # robot / sim CLIs
  playground/       # shared Python package (vision, joint map, generators)
  calib/            # twin calibration JSON (real arm)
  printables/       # PDFs/PNGs + generate_* CLIs
  Simulation/       # SO101 meshes + MJCF + scene_a3_playground.xml
  docs/             # RUN + PROGRESS
```

## Sim-only / training handoff

Default scene: **`Simulation/SO101/scene_a3_playground.xml`** (A3 mat + SO101 **new_calib** + cube + goal).

```bash
source .venv/bin/activate
python scripts/view_so100_mujoco.py   # no robot required
```

There is **no Gym/RL env wrapper yet** — build obs/action/reward on that scene. Keep joint names/convention from `playground/joint_map.py` so policies can later run on the real arm via `scripts/so100_runtime.py`. Details: [docs/PROGRESS.md](docs/PROGRESS.md).

## Environment setup

Requires **Python 3.12+**.

```bash
cd final_project

python3 -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
pip install -e .   # optional: install local `playground` package
```

Check the install:

```bash
lerobot-info
python -c "import lerobot; from playground.paths import DEFAULT_SCENE; print('OK', DEFAULT_SCENE)"
```

## Hardware (quick)

1. Power Bus Servo Adapter at **7.4 V** (USB-C alone is not enough).
2. Jumpers on the adapter → **B** (USB).
3. Linux serial permissions (`Permission denied` on `/dev/ttyACM0`):

```bash
sudo chmod 666 /dev/ttyACM0          # temporary
sudo usermod -aG dialout $USER       # permanent (re-login)
lerobot-find-port
```

## Print assets

```bash
source .venv/bin/activate
python printables/generate_a3_workspace.py   # → printables/so100_a3_workspace.pdf
python printables/generate_cube_template.py  # → printables/cube_template_a4.pdf
```

Print PDFs at **100%** (no fit-to-page).

## Next LeRobot steps

```bash
lerobot-find-port
lerobot-setup-motors --robot.type=so100_follower --robot.port=/dev/ttyACM0
# Calibrate: https://huggingface.co/docs/lerobot/so100
```

Official guide: [LeRobot SO-100](https://huggingface.co/docs/lerobot/so100)
