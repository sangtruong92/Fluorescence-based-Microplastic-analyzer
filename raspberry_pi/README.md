# Raspberry Pi camera service

Lets the desktop app on your PC use a camera attached to a Raspberry Pi: live
preview, camera settings, and full-resolution pictures over the local network.

## Install on the Raspberry Pi

```bash
sudo apt update
sudo apt install -y python3-picamera2 python3-venv
cd raspberry_pi
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python camera_server.py
```

`--system-site-packages` is needed so the environment can see Picamera2.

## Connect from the PC

1. Put the PC and the Raspberry Pi on the same network.
2. Run `hostname -I` on the Pi to find its address.
3. In the desktop app, open **Camera**, choose **Raspberry Pi**, enter
   `http://<address>:8000` and press **Connect**.

The service has no password. Only run it on a network you trust.

## API

| Request | Result |
|---|---|
| `GET /api/status` | Camera model, resolution and readiness |
| `GET /api/controls` | Settings the camera supports, with their ranges and values |
| `POST /api/controls` with `{"name": "ExposureTime", "value": 20000}` | Changes and saves one setting |
| `GET /api/preview` | One small JPEG for the live view |
| `POST /api/capture` | One full-resolution JPEG |

Settings are kept in `camera_settings.json` next to the service and restored
when it starts.
