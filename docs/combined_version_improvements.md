# Combined version: what changed and what comes next

This version joins three lines of work in one program:

| Source | What it contributed |
|---|---|
| `Fluorescence-based Microplastic Analyzer` | Camera settings for USB and Raspberry Pi cameras, precision-focused Deep Analysis, YOLO dataset benchmarks, clearer report charts |
| `Fluorescence-based-Microplastic-analyzer-updated` | REST API, ML benchmark corrections, YOLO evaluation (already merged on 2026-11-15) |
| `Microplastic_Interface_TruyenDuong` | Desktop interface, Windows packaging, model import, image viewer |

There are two ways to start it, and both use the same analysis code:

- `python desktop_app.py`: the new interface, recommended.
- `python main.py --gui`: the classic PyQt window.

## Improvements

### Cameras

- **USB cameras in the new interface.** Live preview, lossless PNG pictures, and
  the exposure, focus, white balance and image settings the camera offers.
- **Raspberry Pi over the network.** The new service in `raspberry_pi/` gives a
  live preview, camera settings and full-resolution pictures.
- **Settings are saved for each camera** and restored the next time.
- Manual exposure on the Raspberry Pi starts from the value auto exposure had
  chosen, and applies to the picture as well as the preview.
- The classic window keeps its own camera setup, including direct use of a
  camera when the program itself runs on a Raspberry Pi.

### Analysis

- Deep Analysis uses the precision-focused `basic` method by default in the new
  interface, the API and the command-line benchmark, as in the classic window.
- The Quick and Deep parameter panels in the new interface now change the
  analysis. Before, their values were shown but not used.
- The fluorescent and brightfield buttons apply the classic window's presets.

### Benchmark

- **Run Benchmark** works in the new interface: choose a dataset folder and get
  precision, recall, F1 score and a full report.
- A YOLO dataset's test images are found automatically, and boxes missing from
  older ground-truth files are read from the YOLO label files.
- The packaged `.exe` keeps its reports in
  `%LOCALAPPDATA%\MicroplasticAnalyzer\benchmark_results`. Before, they were
  deleted when the program closed.

### Calibration, exports and synthetic images

- **Calibrate Camera** works in the new interface: measure an object of known
  size with the mouse, enter the width of the visible area, or estimate from
  camera and lens data. Results then also show diameter, area and perimeter in
  micrometers. The calibration is remembered, and a warning appears when a
  picture has a different resolution than the one used to calibrate.
- **Export YOLO Dataset** creates training, validation and test pictures in a
  folder you choose and shows its progress.
- **Export Results** saves the table (CSV), all data (JSON) or the marked
  picture. The CSV now contains every measured property.
- The synthetic image parameters now change the generated picture.

### Menus

- **File**, **Edit**, **Tools**, **Machine Learning** and **Help** open as drop-down menus
  with the same functions as the toolbar and side panel. Items that need a
  picture or results are grey until there is one.
- **Edit** opens the camera settings and the Quick, Deep and synthetic image
  parameters right under the menu bar, while the picture stays visible.

### Corrections

- "Nanoplastic" now means smaller than 1 µm, the usual definition, instead of
  10 µm. Particles from 1 to 100 µm are "Small Microplastic". Results exported
  earlier with sizes in micrometers used the old limit.
- Exported files are saved in the desktop window. Before, it dropped them
  without a message.
- Dataset export and benchmarks work in folders with accents in their names.

- The ML log counters show real values instead of always 0.
- The classic window can load YOLO models on Windows with Python 3.13. PyTorch
  failed when Qt was loaded first.
- The interface fills the window at any size or zoom level, and icons are shown.

## Benchmark result

`yolo26m_v2`, 100 test images of the simulated dataset, IoU 0.50, confidence
0.25, measured on 2026-12-25:

| Method | Precision | Recall | F1 score |
|---|---|---|---|
| Quick | 0.863 | 0.617 | 0.720 |
| Deep (`basic`) | 0.864 | 0.618 | 0.720 |
| ML | 0.977 | 0.983 | 0.980 |

These are simulated images like those used for training, so expect lower scores
on real samples. Quick and Deep are nearly equal because both now use `basic`;
choose `advanced` for Deep to find more particles at the cost of more false ones.

## Not yet tested on hardware

The camera code was tested with simulated cameras only. Please check:

1. A real USB camera: preview, each setting, and the picture.
2. A real Raspberry Pi camera with the new service, including a long exposure.
3. **Colors in the classic window on a Raspberry Pi.** Picamera2's `RGB888`
   format delivers blue first, while the program treats it as red first, so red
   and blue may be swapped. Photograph a blue object to check. If it looks red,
   change `RGB888` to `BGR888` in `_capture_from_ai_camera`.

## Suggested next steps

1. Label a set of real fluorescence images and benchmark on them.
2. Compare the ground truth of a single image in the interface.
3. Include the icons and fonts in the program so they also work offline.
4. Add a password to the Raspberry Pi service before using it on a shared network.
