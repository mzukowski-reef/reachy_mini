# Python SDK Reference

> **💡 Reminder:** The SDK now auto-detects whether it should connect over USB/localhost or over the network, so `ReachyMini()` works out of the box. You can still force a mode with `ReachyMini(connection_mode="localhost_only" | "network")` if needed.

## Movement

### Basic Control (`goto_target`)
Smooth interpolation between points. You can control `head`, `antennas`, and `body_yaw`.

```python
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
import numpy as np

with ReachyMini() as mini:
    # Move everything at once
    mini.goto_target(
        head=create_head_pose(z=10, mm=True),    # Up 10mm
        antennas=np.deg2rad([45, 45]),           # Antennas out
        body_yaw=np.deg2rad(30),                 # Turn body
        duration=2.0,                            # Take 2 seconds
        method="minjerk"                         # Smooth acceleration
    )
```

**Interpolation methods:** `linear`, `minjerk` (default), `ease_in_out`, `cartoon`.

### Instant Control (`set_target`)
Bypasses interpolation. Use this for high-frequency control (e.g., following a joystick or generated trajectory).

### Hardware-profiled antenna movement

On a real Reachy Mini, each antenna's XL330 can execute a time-based position
profile internally. A single profile applies to both antennas, while a
right/left mapping configures them independently:

```python
from reachy_mini import AntennaMotionProfile

breathing = AntennaMotionProfile.trapezoidal(
    duration=3.0,
    acceleration_duration=1.09,
)
mini.set_target_antenna_joint_positions([-0.75, 0.75], profiles=breathing)

mini.set_target_antenna_joint_positions(
    [-0.25, 0.75],
    profiles={
        "right": AntennaMotionProfile.rectangular(duration=2.5),
        "left": AntennaMotionProfile.trapezoidal(
            duration=3.0,
            acceleration_duration=1.0,
        ),
    },
)
```

Available profiles are `step`, `rectangular`, and `trapezoidal`. The call is
nonblocking: both goals are dispatched together and the motors execute their
profiles independently. Omitting `profiles` keeps the legacy step behavior.

### Antenna motor gains

Applications that have hardware-specific calibration can set independent
position PID and feedforward gains through the SDK:

```python
from reachy_mini import AntennaMotorGains

applied = mini.set_antenna_motor_gains(
    right=AntennaMotorGains(p=350, i=0, d=400, ff1=4, ff2=0),
    left=AntennaMotorGains(p=250, i=0, d=400, ff1=8, ff2=0),
)
print(applied.right, applied.left)
```

The daemon writes both motors and verifies their register readback before the
call returns. Values must be integers from 0 through 16383. These are volatile
XL330 RAM settings: an application should reapply them after a motor power
cycle or after daemon startup restores the hardware configuration defaults.
Keep product-specific calibration in the application rather than changing the
SDK's packaged hardware YAML.

### Head motor gains

The six head motors share one set of position PID gains. With the packaged
gains (P=300) the head stops short of a pose under its own weight: a motor
stands up to 12 degrees from its goal with the head looking 28 degrees down. A
larger P gain holds the head nearer for the length of a move that needs it:

```python
from reachy_mini import HeadMotorGains

mini.set_head_motor_gains(HeadMotorGains(p=1600), seconds=0.5)
try:
    ...  # a move that needs the head to stand where it was sent
finally:
    mini.reset_head_motor_gains(seconds=0.5)
```

Given `seconds`, the gains go there in steps of even pull over that time: a head
standing short of its pose jumps when its motors turn stiff at once, and
glides when they do so over half a second.

The daemon writes the six motors and verifies their register readback before
the call returns; `reset_head_motor_gains` writes the gains of the daemon's
hardware configuration again. These are volatile XL330 RAM settings too.

Measured on one wireless robot: with P=1600 the motors stand within 2 degrees
of their goals and do not shake. An integral gain does not suit these motors:
a motor stays stuck short of its goal while the integral builds up, then jumps
past it. Stiff motors push harder on a head that is held or rests on the
housing: keep them for moves known to be free of it.

### Head motion profile

The daemon sends the head a goal each control tick (20 ms), now and then late
when the computer is busy. Soft motors smooth these steps out; stiff ones take
each goal at once, stop at a late one and jump at the next, which shows as a
stutter. A time profile has the six motors reach each goal over a ramp:

```python
from reachy_mini import HeadMotorGains, MotionProfile

mini.set_head_motor_gains(HeadMotorGains(p=1600), seconds=0.5)
mini.set_head_motion_profile(MotionProfile.rectangular(duration=0.08))
try:
    ...  # a move on stiff motors
finally:
    mini.reset_head_motion_profile()
    mini.reset_head_motor_gains(seconds=0.5)
```

A new goal starts a new ramp from where the motor's last one has got to, so a
rectangular profile a little longer than the longest gap between goals carries
the head through a late goal at an even pace, a ramp behind its goals; at a
stop it stands where it would have.

Measured on one wireless robot with P=1600, the head shifting 44 mm to the
side in 1 s while the computer was busy: its accelerometer read peaks of 3.3
to 3.8 m/s² with each goal taken at once and 2.0 to 2.1 m/s² with an 80 ms
rectangular profile, and a shake (its part faster than about 5 Hz) of 0.79 to
0.83 against 0.45 to 0.46 m/s² RMS, near the 0.39 it shows when the computer
is idle. A longer ramp smooths a little more and arrives later: 100 ms after the
move's end the joints stood 0.35° from their stop with 80 ms and 0.9° with
120 ms. Trapezoidal profiles of the same length shook more than rectangular
ones. A damping gain (D=400) did not help on its own.

Whether a motor's profile counts in time or in speed is a Drive Mode bit kept
in its EEPROM, which takes writes only with the torque off. The daemon writes
it for the head motors when it starts with them off (it stops with them off
after putting the robot to sleep), and the bit stays; a daemon started with the
head standing on motors that lack it answers 409 until a start with the motors
off. The profile itself is a volatile XL330 RAM setting: a daemon start brings
the step (each goal at once) back.

## Sensors & Media

The media architecture is described in detail in the [Media Architecture](media-architecture.md) section. Although accesssing audio and video from the SDK is similar across Reachy Mini versions, the underlying implementation differs.

### Camera 📷

The frames of the camera can be accessed as follows :

```python
from reachy_mini import ReachyMini

with ReachyMini(media_backend="default") as mini:
    frame = mini.media.get_frame()
```
The returned frame is a numpy array with shape `(height, width, 3)` and data type `uint8`.

### Head Tracking 👀

The daemon can track the closest face and turn the head to follow it (aiming at the nose). Detection runs inside the daemon.

```python
from reachy_mini import ReachyMini

with ReachyMini() as mini:
    mini.start_head_tracking()
    face = mini.get_tracked_face()  # detected, x, y in [-1, 1], roll
    mini.stop_head_tracking()
```

`start_head_tracking(weight=...)` blends tracking with application motion: `1.0` lets tracking own the head, `0.0` pauses detection (freeing the head and CPU) without stopping the tracker, so applications can toggle it cheaply per turn. See the [Head Tracking example](../examples/head_tracking.md).

### IMU 🧭

> ⚠️ The IMU is only available with the wireless version of Reachy Mini

Take a look at [this example](https://github.com/pollen-robotics/reachy_mini/tree/main/examples/imu_example.py)
```python
with ReachyMini() as mini:
    imu_data = mini.imu
    accel_x, accel_y, accel_z = imu_data["accelerometer"] # (m/s^2)
    gyro_x, gyro_y, gyro_z = imu_data["gyroscope"] # (rad/s)
    quat_w, quat_x, quat_y, quat_z = imu_data["quaternion"] # (w, x, y, z)
    temperature = imu_data["temperature"] # (°C)

```


### Audio 🎙️ 🔊

Audio inputs (microphones) and outputs (speaker) is handled as follows:

```python
from reachy_mini import ReachyMini
from scipy.signal import resample
import time

with ReachyMini(media_backend="default") as mini:
    # Initialization - After this point, both audio devices (input/output) will be seen as busy by other applications!
    mini.media.start_recording()
    mini.media.start_playing()

    # Record
    samples = mini.media.get_audio_sample()

    # Resample (if needed)
    samples = resample(samples, mini.media.get_output_audio_samplerate()*len(samples)/mini.media.get_input_audio_samplerate())

    # Play
    mini.media.push_audio_sample(samples)
    time.sleep(len(samples) / mini.media.get_output_audio_samplerate())

    # Get Direction of Arrival
    # 0 radians is left, π/2 radians is front/back, π radians is right.
    doa, is_speech_detected = mini.media.get_DoA()
    print(doa, is_speech_detected)

    # Release audio devices (input/output)
    mini.media.stop_recording()
    mini.media.stop_playing()
```

**Audio data format:**
- `get_audio_sample()` returns a numpy array with shape `(samples, 2)` and data type `float32`, sampled at 16kHz.
- `push_audio_sample()` expects a numpy array with shape `(samples, 1 or 2)` and data type `float32`, sampled at 16kHz.

In both cases, the channels and samplerate information can be reliably retrieved with `get_input/output_audio_samplerate()` and `get_input/output_channels()`.

> **⚠️ Note:** `push_audio_sample()` is non-blocking, meaning it returns immediately while audio plays in the background. If you need to wait for playback completion, calculate the duration based on sample length and sample rate.

## Media Backend Options

Choose the appropriate media backend based on your Reachy Mini version and requirements:

- `media_backend="default"` - Auto-detects the best backend: LOCAL when running on the same machine as the daemon, WEBRTC when remote (recommended for most users).
- `media_backend="local"` - Forces the LOCAL backend (GStreamer IPC camera + GStreamer audio). Use when running on the same machine as the daemon.
- `media_backend="webrtc"` - Forces the WEBRTC backend. The daemon streams H.264 video and Opus audio over WebRTC to the client.
- `media_backend="no_media"` - Deactivates the media manager and tells the daemon to release camera and audio hardware. Use this when you need direct access via OpenCV, sounddevice, or any other external library. The hardware is automatically re-acquired when the context manager exits. See [Media Architecture - Disabling Media](media-architecture.md#disabling-media--direct-hardware-access) and the [Custom Media Manager](../examples/custom_media_manager.md) example.

> **💡 Tip:** For most setups, the backend is automatically selected based on whether you're running locally or remotely. No need to specify the `media_backend` value!

> **💡 Tip:** The WebRTC backend requires GStreamer to be installed on the client machine. See [GStreamer Installation](gstreamer-installation.md). For now only Linux is fully supported as a remote client. Other platforms (Windows, macOS) will be supported in [future releases](https://github.com/pollen-robotics/reachy_mini/issues/572).

## Recording Moves
You can record a motion by moving the robot (compliant mode) or sending commands, and save it for later replay.

```python
from reachy_mini import ReachyMini
with ReachyMini() as mini:
    mini.start_recording()
    # ... robot moves ...
    recorded_data = mini.stop_recording()
```

## Next Steps
* **[Browse the Examples Folder](https://github.com/pollen-robotics/reachy_mini/tree/main/examples)**
* **[AI Integrations](integration.md)**: Connect LLMs, build Apps, and publish to Hugging Face.
* **[Core Concepts](core-concept.md)**: Architecture, coordinate systems, and safety limits.

## ❓ Troubleshooting

Encountering an issue? 👉 **[Check the Troubleshooting & FAQ Guide](../troubleshooting.md)**
