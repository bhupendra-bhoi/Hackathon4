import numpy as np
import cv2
from matplotlib import pyplot as plt
import torch
# IMPORTANT: keep the leading '.' for server deployment. Drop it only for local imports.
from .exp_recognition_model import *
from PIL import Image
import base64
import io
import os


#############################################################################################################################
#   Caution: Don't change any of the filenames, function names and definitions                                              #
#   Always use the current_path + file_name for refering any files, without it we cannot access files on the server         #
#############################################################################################################################

current_path = os.path.dirname(os.path.abspath(__file__))


def detected_face(image):
    """Return the largest detected face as a PIL.Image (grayscale), or 0 if none."""
    eye_haar = current_path + '/haarcascade_eye.xml'
    face_haar = current_path + '/haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(face_haar)
    eye_cascade = cv2.CascadeClassifier(eye_haar)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    face_areas = []
    images = []
    required_image = 0
    for i, (x, y, w, h) in enumerate(faces):
        face_cropped = gray[y:y + h, x:x + w]
        face_areas.append(w * h)
        images.append(face_cropped)
        required_image = images[np.argmax(face_areas)]
        required_image = Image.fromarray(required_image)
    return required_image


_exp_model = None


def _load_expression_model():
    global _exp_model
    if _exp_model is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        net = facExpRec(num_classes=len(classes)).to(device)
        ckpt = torch.load(current_path + '/expression_model.t7', map_location=device)
        state_dict = ckpt['net_dict'] if isinstance(ckpt, dict) and 'net_dict' in ckpt else ckpt
        net.load_state_dict(state_dict)
        net.eval()
        _exp_model = net
    return _exp_model


def get_expression(img):
    """Return the predicted expression label as a string (e.g. 'HAPPINESS')."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    face = detected_face(img)
    if face == 0:
        face = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    tensor = trnscm(face).unsqueeze(0).to(device)

    net = _load_expression_model()
    with torch.no_grad():
        logits = net(tensor)
        pred_idx = int(torch.argmax(logits, dim=1).item())

    return classes.get(pred_idx, f"Unknown class index: {pred_idx}")
