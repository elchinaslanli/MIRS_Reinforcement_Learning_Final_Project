# Final project — SO-100 cube push

Printable A3 workspace + ArUco cube, then LeRobot control / RL on the real arm.

See [RUN.md](RUN.md) for commands for every mode, and [PROGRESS.md](PROGRESS.md) for design decisions.

## Environment setup

Requires **Python 3.12+**.

```bash
cd final_project

# Create & activate venv
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip, then install
pip install -U pip
pip install -r requirements.txt
```

Check the install:

```bash
lerobot-info
python -c "import lerobot; print('lerobot OK')"
```

## Hardware (quick)

1. Power Bus Servo Adapter at **7.4 V** (USB-C alone is not enough).
2. Jumpers on the adapter → **B** (USB).
3. Linux serial permissions (`Permission denied` on `/dev/ttyACM0`):

```bash
# Temporary (until unplug/replug):
sudo chmod 666 /dev/ttyACM0

# Permanent (then log out and back in):
sudo usermod -aG dialout $USER

# Find port interactively:
lerobot-find-port
```

## Next LeRobot steps

After the venv works:

```bash
# 1) Identify USB port
lerobot-find-port

# 2) One-time motor IDs (follower example — use your port)
lerobot-setup-motors --robot.type=so100_follower --robot.port=/dev/ttyACM0

# 3) Calibrate (see https://huggingface.co/docs/lerobot/so100 )
# 4) Teleop smoke test with leader + follower
```

Official guide: [LeRobot SO-100](https://huggingface.co/docs/lerobot/so100)

## Print assets

```bash
source .venv/bin/activate
python generate_a3_workspace.py   # → so100_a3_workspace.pdf
python generate_cube_template.py  # → cube_template_a4.pdf
```

Print PDFs at **100%** (no fit-to-page).
