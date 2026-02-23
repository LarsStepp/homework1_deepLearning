import torch
from torch.utils.data import Dataset

class PushDataset(Dataset):
    def __init__(self, img_files, action_files, pos_files, img_after_files=None, predict_image=False):
        imgs = [torch.load(f) for f in img_files]
        actions = [torch.load(f) for f in action_files]
        positions = [torch.load(f) for f in pos_files]
        self.imgs = torch.cat(imgs)
        self.actions = torch.cat(actions)
        self.positions = torch.cat(positions)
        self.predict_image = predict_image
        if predict_image and img_after_files is not None:
            imgs_after = [torch.load(f) for f in img_after_files]
            self.imgs_after = torch.cat(imgs_after)
        else:
            self.imgs_after = None

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        img = self.imgs[idx].float() / 255.0
        action = self.actions[idx]
        if self.predict_image:
            img_after = self.imgs_after[idx].float() / 255.0
            return img, action, img_after
        else:
            pos = self.positions[idx]
            return img, action, pos
        

import torch.nn as nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(3*128*128 + 4, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, img, action):
        x = self.flatten(img)
        action_onehot = nn.functional.one_hot(action.long(), num_classes=4).float()
        #action_onehot = nn.functional.one_hot(action, num_classes=4).float()
        x = torch.cat([x, action_onehot], dim=1)
        return self.fc(x)
    

class CNN(nn.Module):
    def __init__(self, predict_image=False):
        super().__init__()
        self.predict_image = predict_image
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten()
        )
        if predict_image:
            self.fc = nn.Sequential(
                nn.Linear(64*16*16 + 4, 1024),
                nn.ReLU(),
                nn.Linear(1024, 3*128*128)
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(64*16*16 + 4, 128),
                nn.ReLU(),
                nn.Linear(128, 2)
            )

    def forward(self, img, action):
        x = self.conv(img)
        action_onehot = nn.functional.one_hot(action.long(), num_classes=4).float()
        #action_onehot = nn.functional.one_hot(action, num_classes=4).float()
        x = torch.cat([x, action_onehot], dim=1)
        x = self.fc(x)
        if self.predict_image:
            x = x.view(-1, 3, 128, 128)
        return x
