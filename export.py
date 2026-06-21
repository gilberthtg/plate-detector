from ultralytics import YOLO
# import os

# Load a model
# model = YOLO("yolo26n.pt")  # load an official model
model = YOLO("models/plate_detector.pt")  # load a custom-trained model

# Export the model
model.export(format="onnx")

