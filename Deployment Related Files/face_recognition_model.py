import os
import json
import math
import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

# Transformation applied to faces before they reach the Siamese network.
# This MUST mirror the transform used to train the network in the notebook
# (Resize 100x100 + ToTensor on a single-channel grayscale image).
trnscm = transforms.Compose([transforms.Resize((100, 100)), transforms.ToTensor()])


class Siamese(torch.nn.Module):
    """Siamese feature extractor used for face similarity / recognition.

    The architecture is identical to the SiameseNetwork trained in the
    Hackathon4a notebook so the saved state_dict (siamese_model.t7) loads
    without modification.
    """

    def __init__(self):
        super(Siamese, self).__init__()
        self.cnn1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(1, 4, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(4),

            nn.ReflectionPad2d(1),
            nn.Conv2d(4, 8, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(8),

            nn.ReflectionPad2d(1),
            nn.Conv2d(8, 8, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(8),
        )
        self.fc1 = nn.Sequential(
            nn.Linear(8 * 100 * 100, 500),
            nn.ReLU(inplace=True),
            nn.Linear(500, 500),
            nn.ReLU(inplace=True),
            nn.Linear(500, 5),
        )

    def forward_once(self, x):
        out = self.cnn1(x)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        return out

    def forward(self, input1, input2):
        return self.forward_once(input1), self.forward_once(input2)


# Default class list - overridden at runtime by face_classes.json if present.
classes = ['Person1', 'Person2', 'Person3', 'Person4', 'Person5', 'Person6', 'Person7']

_classes_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face_classes.json')
if os.path.exists(_classes_path):
    try:
        with open(_classes_path) as _f:
            _mapping = json.load(_f)
        classes = [_mapping[str(i)] for i in sorted(int(k) for k in _mapping.keys())]
    except Exception as _e:
        print('face_classes.json present but unreadable; falling back to default classes:', _e)
