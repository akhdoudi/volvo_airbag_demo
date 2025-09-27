# -*- coding: utf-8 -*-
"""
Created on Sat Sep 27 16:42:47 2025

@author: Ai-inside
"""

import base64
import io
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
from PIL import Image
import numpy as np
import cv2
from ultralytics import YOLO

# ----------------- Load model -----------------
model = YOLO("volvo_model.pt")  # update with your path

# ----------------- Dash app -----------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG])
app.title = "Adient Assenede Volvo"

server = app.server 

app.layout = dbc.Container(
    [
        # Title + Status box side by side
        dbc.Row(
            [
                dbc.Col(html.H2("FSAB bandage defect detection", className="text-start my-4"), width=8),
                dbc.Col(html.Div(id="status-box"), width=4, className="d-flex align-items-center justify-content-end"),
            ],
            align="center",
        ),

        dcc.Upload(
            id="upload-image",
            children=html.Div([
                "Drag and Drop or ",
                html.A("Select an Image")
            ]),
            style={
                "width": "100%",
                "height": "80px",
                "lineHeight": "80px",
                "borderWidth": "2px",
                "borderStyle": "dashed",
                "borderRadius": "10px",
                "textAlign": "center",
                "margin": "10px",
            },
            multiple=False
        ),

        html.Div(id="output-image"),
    ],
    fluid=True
)

# ----------------- Helpers -----------------
def parse_contents(contents):
    """Convert base64-encoded file to PIL image."""
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    return Image.open(io.BytesIO(decoded)).convert("RGB")

def process_predictions(results, conf_thresh=0.45):
    """Extract best prediction class name & confidence."""
    best_pred = None

    for r in results:
        if not r.boxes:
            continue
        # Pick detection with highest confidence
        best_box = max(r.boxes, key=lambda b: float(b.conf[0]))
        conf = float(best_box.conf[0])
        if conf < conf_thresh:
            continue
        cls = int(best_box.cls[0])
        class_name = r.names[cls]
        best_pred = (class_name, conf, best_box, r.names)
    return best_pred

def draw_predictions(image, best_pred):
    """Draw bounding box + label for best prediction only."""
    img = np.array(image)

    if best_pred is None:
        return img

    class_name, conf, best_box, names = best_pred
    label = f"{class_name} {conf:.2f}"
    x1, y1, x2, y2 = map(int, best_box.xyxy[0])

    # Choose color based on class name
    if class_name.upper() == "NOK":
        color = (255, 0, 0)  # Red
    elif class_name.upper() == "OK":
        color = (0, 255, 0)  # Green
    else:
        color = (255, 255, 0)  # Yellow fallback

    # Draw bounding box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
    # Put text
    cv2.putText(img, label, (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    return img, class_name

# ----------------- Callbacks -----------------
@app.callback(
    [Output("output-image", "children"),
     Output("status-box", "children")],
    Input("upload-image", "contents"),
    prevent_initial_call=True
)
def update_output(contents):
    if contents is None:
        return (dbc.Alert("Please upload an image.", color="warning"), "")

    image = parse_contents(contents)
    results = model(image)  # inference
    best_pred = process_predictions(results, conf_thresh=0.45)
    img_with_boxes, class_name = draw_predictions(image, best_pred) if best_pred else (np.array(image), None)

    # Encode image back to base64
    _, buffer = cv2.imencode(".jpg", cv2.cvtColor(img_with_boxes, cv2.COLOR_RGB2BGR))
    encoded = base64.b64encode(buffer).decode("utf-8")

    # Build status box
    if class_name is None:
        status_div = html.Div("NO DETECTION",
                              style={"fontSize": "28px", "fontWeight": "bold",
                                     "color": "white", "backgroundColor": "gray",
                                     "padding": "10px 20px", "borderRadius": "8px"})
    elif class_name.upper() == "OK":
        status_div = html.Div("OK",
                              style={"fontSize": "28px", "fontWeight": "bold",
                                     "color": "white", "backgroundColor": "green",
                                     "padding": "10px 20px", "borderRadius": "8px"})
    else:
        status_div = html.Div("NOK",
                              style={"fontSize": "28px", "fontWeight": "bold",
                                     "color": "white", "backgroundColor": "red",
                                     "padding": "10px 20px", "borderRadius": "8px"})

    return (
        html.Div([
            html.Img(src="data:image/jpeg;base64," + encoded,
                     style={"maxWidth": "100%", "borderRadius": "10px", "boxShadow": "0 0 10px #444"})
        ]),
        status_div
    )


if __name__ == "__main__":
    app.run(debug=False)
