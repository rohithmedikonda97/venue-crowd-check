# Venue Crowd Check

A small Flask app that estimates how many people are in a photo, and compares the estimate with a venue limit.
Deep Learning Applications, Milestone 03. Rohith Medikonda, student ID A00093376.

The model is a CSRNet with a VGG-16 frontend, trained on ShanghaiTech Part B. It makes a density map, and the sum of the map is the number of people.

**What it is for:** a rough first look at one photo. It is a student project and it makes mistakes. Do not use it to decide if a place is safe.

**Live version:** https://venue-crowd-check.onrender.com (free server, so one photo can take a minute or more)

## Run it on Windows (Python 3.11 or newer)

```
git clone https://github.com/rohithmedikonda97/venue-crowd-check.git
cd venue-crowd-check
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

## What is where

| Path | What it does |
|---|---|
| `app.py` | Web routes and error messages |
| `crowd_model.py` | Checks the photo, prepares it, runs the model and adds up the map |
| `model_files/` | `features.onnx`, `density.onnx` and `settings.json`, all written by the notebook |
| `notebook/` | Training, validation and export |
| `templates/`, `static/` | The pages |
| `tests/check_app.py` | All the checks for the report |

## Run the checks

```
python tests/check_app.py
```

Two sets of photos are not in this repository, because they show real people:

- **Parity photos:** the last part of the notebook copies three validation photos to `samples/parity`.
- **Unseen photos:** put at least three photos that are not from ShanghaiTech in `samples/unseen`. If you counted the people yourself, put the number at the end of the name, for example `station_34.jpg`.

## Credits

- Dataset: Zhang et al. (2016), Single-Image Crowd Counting via Multi-Column Convolutional Neural Network, CVPR.
- Model: Li, Zhang and Chen (2018), CSRNet, CVPR.
- Font: Barlow, SIL Open Font License (`static/fonts/OFL.txt`).
