"""Web routes for Venue Crowd Check. The model work is in crowd_model.py."""
import base64
import io
import os

from flask import Flask, jsonify, render_template, request

from crowd_model import CrowdModel, PhotoError, heat_map, open_photo

MAX_UPLOAD_MB = 15

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
model = CrowdModel()  # loaded once, when the app starts


def read_upload():
    """Return the photo and the venue limit from the form."""
    upload = request.files.get("photo")
    if upload is None or not upload.filename:
        raise PhotoError("No photo was chosen. Choose one first.")
    text = request.form.get("limit", "").strip()
    if not text:
        return open_photo(upload.read()), None
    if not (text.isascii() and text.isdigit() and 1 <= int(text[:9]) <= 100_000 and len(text) <= 6):
        raise PhotoError("The limit must be a whole number from 1 to 100000, or left empty.")
    return open_photo(upload.read()), int(text)


def compare(estimate, limit):
    """Use the whole range, not only the middle number, to decide if the limit is passed."""
    if limit is None:
        return "none"
    if estimate.high <= limit:
        return "under"
    if estimate.low > limit:
        return "over"
    return "close"


def as_data_uri(image):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@app.context_processor
def shared_values():
    return {"facts": model.settings}


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/count")
def count_page():
    photo, limit = read_upload()
    photo = model.fit_size(photo)
    estimate = model.count(photo)
    # The bar ends a bit after the biggest number that has to fit on it
    scale = max(estimate.high, limit or 0, 10) * 1.12
    return render_template(
        "result.html", estimate=estimate, limit=limit, status=compare(estimate, limit), scale=scale,
        photo=as_data_uri(photo), heat=as_data_uri(heat_map(photo, estimate.density)),
        busiest=max(max(row) for row in estimate.zones),
    )


@app.post("/api/count")
def count_json():
    photo, limit = read_upload()
    estimate = model.count(photo)
    return jsonify(count=estimate.count, low=estimate.low, high=estimate.high, zones=estimate.zones,
                   limit=limit, status=compare(estimate, limit), unusual=estimate.unusual)


@app.get("/health")
def health():
    return jsonify(status="ok")


def error_reply(message, code):
    if request.path.startswith("/api/"):
        return jsonify(error=message), code
    return render_template("index.html", error=message), code


@app.errorhandler(PhotoError)
def bad_photo(error):
    return error_reply(str(error), 400)


@app.errorhandler(413)
def too_large(_):
    return error_reply(f"That file is too large. The limit is {MAX_UPLOAD_MB} MB.", 413)


@app.errorhandler(404)
def not_found(_):
    return error_reply("That page does not exist. You can check a photo here.", 404)


@app.errorhandler(405)
def wrong_method(_):
    return error_reply("Choose a photo here first.", 405)


@app.errorhandler(500)
def crashed(_):
    return error_reply("Something went wrong while counting. Try again with another photo.", 500)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
