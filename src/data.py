"""Dataset assembly and splitting.

APTOS 2019 is split 80/20 into train/validation. Messidor-2 is filtered to
adjudicated-gradable images and split 70/30 into train/test. Training uses
APTOS-train plus Messidor-train; the Messidor test portion is touched only at
final evaluation. Both splits are stratified on grade with seed 42, which is
what the original notebook used and what reproduces the reported counts.
"""

import os
from dataclasses import dataclass

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .preprocess import HistogramMatcher, branch_a_view, branch_b_view

SEED = 42
MESSIDOR_EXTS = [".png", ".PNG", ".JPG", ".jpg", ".jpeg", ".JPEG"]


@dataclass
class Splits:
    aptos_train: pd.DataFrame
    aptos_val: pd.DataFrame
    messidor_train: pd.DataFrame
    messidor_test: pd.DataFrame
    combined_train: pd.DataFrame

    def summary(self):
        """Grade counts per partition. This is what fills Table 2 of the paper."""
        rows = []
        for name, df in [
            ("APTOS train", self.aptos_train),
            ("APTOS val", self.aptos_val),
            ("Messidor train", self.messidor_train),
            ("Messidor test", self.messidor_test),
            ("Combined train", self.combined_train),
        ]:
            counts = df["diagnosis"].value_counts().sort_index()
            rows.append({
                "partition": name,
                "n": len(df),
                **{f"G{g}": int(counts.get(g, 0)) for g in range(5)},
            })
        return pd.DataFrame(rows)


def _resolve_messidor_path(code, img_dir):
    name = str(code)
    if "." in name:
        cand = os.path.join(img_dir, name)
        if os.path.exists(cand):
            return cand
    for ext in MESSIDOR_EXTS:
        cand = os.path.join(img_dir, name + ext)
        if os.path.exists(cand):
            return cand
    return None


def build_splits(aptos_dir, messidor_root, verbose=True):
    """Reproduce the splits used for the reported results."""
    aptos = pd.read_csv(os.path.join(aptos_dir, "train.csv"))
    aptos["diagnosis"] = aptos["diagnosis"].astype(int)
    aptos["filepath"] = aptos["id_code"].apply(
        lambda x: os.path.join(aptos_dir, "train_images", f"{x}.png")
    )
    aptos["source"] = "aptos"

    aptos_train, aptos_val = train_test_split(
        aptos, test_size=0.2, random_state=SEED, stratify=aptos["diagnosis"]
    )

    mess_csv = os.path.join(messidor_root, "messidor_data.csv")
    img_dir = os.path.join(messidor_root, "messidor-2")
    mess = pd.read_csv(mess_csv)

    if "adjudicated_gradable" in mess.columns:
        mess = mess[mess["adjudicated_gradable"] == 1].copy()

    mess["diagnosis"] = mess["diagnosis"].astype(int)
    mess["source"] = "messidor"
    mess["filepath"] = mess["id_code"].apply(lambda c: _resolve_messidor_path(c, img_dir))

    missing = mess["filepath"].isna().sum()
    if missing and verbose:
        print(f"warning: {missing} Messidor ids had no file on disk and were dropped")
    mess = mess[mess["filepath"].notna()].reset_index(drop=True)

    mess_train, mess_test = train_test_split(
        mess, test_size=0.3, random_state=SEED, stratify=mess["diagnosis"]
    )

    combined = pd.concat([aptos_train, mess_train]).reset_index(drop=True)

    if verbose:
        print(f"APTOS      train/val  : {len(aptos_train)} / {len(aptos_val)}")
        print(f"Messidor   train/test : {len(mess_train)} / {len(mess_test)}")
        print(f"Combined training set : {len(combined)}")

    return Splits(aptos_train, aptos_val, mess_train, mess_test, combined)


def transforms(size, train):
    """Augmentation is training-only. Probabilities match the original run."""
    if train:
        return A.Compose([
            A.Resize(size, size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.4),
            A.RandomGamma(p=0.3),
            A.Normalize(),
            ToTensorV2(),
        ])
    return A.Compose([A.Resize(size, size), A.Normalize(), ToTensorV2()])


class DualViewDataset(Dataset):
    """Returns the two branch views of one fundus image plus its grade.

    Set ``same_preprocessing`` to run the preprocessing-diversity ablation:
    both branches then receive the Ben Graham view and differ only in
    resolution.
    """

    def __init__(self, df, tf_a, tf_b, matcher=None, same_preprocessing=False,
                 return_domain=False):
        self.df = df.reset_index(drop=True)
        self.paths = self.df["filepath"].values
        self.labels = self.df["diagnosis"].values.astype(int)
        self.sources = self.df["source"].values
        self.tf_a = tf_a
        self.tf_b = tf_b
        self.matcher = matcher
        self.same_preprocessing = same_preprocessing
        self.return_domain = return_domain

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        bgr = cv2.imread(self.paths[idx])
        if bgr is None:
            raise FileNotFoundError(self.paths[idx])
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if self.matcher is not None and self.sources[idx] == "messidor":
            img = self.matcher(img)

        view_a = branch_a_view(img)
        view_b = view_a if self.same_preprocessing else branch_b_view(img)

        xa = self.tf_a(image=view_a)["image"]
        xb = self.tf_b(image=view_b)["image"]
        y = int(self.labels[idx])

        if self.return_domain:
            domain = 0 if self.sources[idx] == "aptos" else 1
            return xa, xb, y, domain
        return xa, xb, y


def balanced_sampler(df):
    """Inverse-frequency sampling, with replacement, over the training set."""
    counts = df["diagnosis"].value_counts().sort_index()
    weights = df["diagnosis"].map(1.0 / counts).values
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def make_loaders(splits, matcher, batch_size=16, num_workers=0,
                 same_preprocessing=False):
    tf_a_train = transforms(224, train=True)
    tf_b_train = transforms(300, train=True)
    tf_a_eval = transforms(224, train=False)
    tf_b_eval = transforms(300, train=False)

    train_ds = DualViewDataset(splits.combined_train, tf_a_train, tf_b_train,
                               matcher=matcher, same_preprocessing=same_preprocessing)
    val_ds = DualViewDataset(splits.aptos_val, tf_a_eval, tf_b_eval,
                             matcher=None, same_preprocessing=same_preprocessing)
    test_ds = DualViewDataset(splits.messidor_test, tf_a_eval, tf_b_eval,
                              matcher=matcher, same_preprocessing=same_preprocessing)

    common = dict(num_workers=num_workers, pin_memory=True)
    return (
        DataLoader(train_ds, batch_size=batch_size,
                   sampler=balanced_sampler(splits.combined_train), **common),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, **common),
    )
