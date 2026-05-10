import numpy as np
import cv2
from matplotlib import pyplot as plt
import torch
import torch.nn.functional as F
# IMPORTANT: keep the leading '.' for server deployment. Drop it only for local imports.
from .face_recognition_model import *
from PIL import Image
import base64
import io
import os
import joblib
import pickle


###########################################################################################################################################
#         Caution: Don't change any of the filenames, function names and definitions                                                      #
#        Always use the current_path + file_name for refering any files, without it we cannot access files on the server                  #
###########################################################################################################################################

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


# Cache the loaded models in module scope so each request avoids the disk hit.
_siamese_model = None
_face_classifier = None


def _load_siamese():
    global _siamese_model
    if _siamese_model is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        net = Siamese().to(device)
        ckpt = torch.load(current_path + '/siamese_model.t7', map_location=device)
        # Support both {'net_dict': ...} and a raw state_dict checkpoint.
        state_dict = ckpt['net_dict'] if isinstance(ckpt, dict) and 'net_dict' in ckpt else ckpt
        net.load_state_dict(state_dict)
        net.eval()
        _siamese_model = net
    return _siamese_model


def _load_face_classifier():
    global _face_classifier
    if _face_classifier is None:
        for fname in ('face_classifier.sav', 'decision_tree_model.sav'):
            path = current_path + '/' + fname
            if os.path.exists(path):
                _face_classifier = joblib.load(path)
                break
    return _face_classifier


def get_similarity(img1, img2):
    """Return the dissimilarity (Euclidean distance) between the embeddings of two faces.

    Lower value => more similar. Returned as a float.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    det_img1 = detected_face(img1)
    det_img2 = detected_face(img2)
    if (det_img1 == 0 or det_img2 == 0):
        det_img1 = Image.fromarray(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY))
        det_img2 = Image.fromarray(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY))

    face1 = trnscm(det_img1).unsqueeze(0).to(device)
    face2 = trnscm(det_img2).unsqueeze(0).to(device)

    net = _load_siamese()
    with torch.no_grad():
        emb1 = net.forward_once(face1)
        emb2 = net.forward_once(face2)
        distance = F.pairwise_distance(emb1, emb2).item()

    return float(distance)


def get_face_class(img1):
    """Return the recognised face class as a string (e.g. 'Person3').

    Pipeline: detect face -> Siamese embedding -> sklearn classifier.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    det_img1 = detected_face(img1)
    if (det_img1 == 0):
        det_img1 = Image.fromarray(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY))

    face = trnscm(det_img1).unsqueeze(0).to(device)

    net = _load_siamese()
    with torch.no_grad():
        embedding = net.forward_once(face).cpu().numpy()

    classifier = _load_face_classifier()
    if classifier is None:
        return "Classifier model not found on server"

    pred_idx = int(classifier.predict(embedding)[0])
    if 0 <= pred_idx < len(classes):
        return classes[pred_idx]
    return f"Unknown class index: {pred_idx}"
