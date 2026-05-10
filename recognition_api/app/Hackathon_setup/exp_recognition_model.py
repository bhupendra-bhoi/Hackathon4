import torch
import torchvision
import torch.nn as nn
from torchvision import transforms

####################################################################################################################
# Define your model and transform and all necessary helper functions here                                          #
# They will be imported to the exp_recognition.py file                                                             #
####################################################################################################################

# Class index <-> label mapping. The deployed app returns the value of this dict.
classes = {0: 'ANGER', 1: 'DISGUST', 2: 'FEAR', 3: 'HAPPINESS', 4: 'NEUTRAL', 5: 'SADNESS', 6: 'SURPRISE'}


class facExpRec(torch.nn.Module):
    """CNN trained in the Hackathon4b notebook for 7-way expression recognition.

    Input: 1 x 48 x 48 grayscale image. Output: 7 logits.
    Architecture must match the one used during training so the saved
    state_dict (expression_model.t7) loads cleanly.
    """

    def __init__(self, num_classes=7):
        super(facExpRec, self).__init__()
        self.features = nn.Sequential(
            # 1x48x48 -> 64x24x24
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # 64x24x24 -> 128x12x12
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # 128x12x12 -> 256x6x6
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def rgb2gray(image):
    return image.convert('L')


# Inference transform (must match the eval_transform used in the notebook).
trnscm = transforms.Compose([rgb2gray, transforms.Resize((48, 48)), transforms.ToTensor()])
