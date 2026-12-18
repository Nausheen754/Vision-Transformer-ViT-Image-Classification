"""
Final ViT-Tiny demonstration GUI (single-image inference).

Does NOT retrain. Does NOT modify experiment outputs or split.csv.
Leaves legacy app.py untouched.

Default checkpoint:
  experiments/vit_original/outputs/best_vit_model.pth

Run from project root:
  python final_vit_gui.py
"""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image, ImageTk
from torchvision import transforms

# ---------------------------------------------------------------------------
# Project paths / experiment defaults
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "experiments" / "vit_original" / "outputs" / "best_vit_model.pth"
)
SPLIT_CSV = PROJECT_ROOT / "experiments" / "vit_original" / "outputs" / "split.csv"

# Exact training class order (verified from split.csv class_idx + config.CLASS_NAMES)
CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

MODEL_NAME = "vit_tiny_patch16_224"
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def resolve_class_names_from_split(split_csv: Path) -> List[str]:
    """Rebuild class_idx -> class_name order from the experiment split.csv."""
    import csv

    mapping = {}
    with split_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["class_name"]
            idx = int(row["class_idx"])
            if name not in mapping:
                mapping[name] = idx
    ordered = [name for name, _ in sorted(mapping.items(), key=lambda x: x[1])]
    if len(ordered) != 10:
        raise ValueError(f"Expected 10 classes in split.csv, found {len(ordered)}")
    return ordered


def create_vit_tiny_for_inference(num_classes: int = 10) -> nn.Module:
    """Build ViT-Tiny architecture matching training (weights loaded from checkpoint)."""
    model = timm.create_model(MODEL_NAME, pretrained=False)
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[nn.Module, List[str], str]:
    """
    Load best_vit_model.pth (experiment format) or a raw state_dict.

    Returns: (model, class_names, status_message)
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found:\n{checkpoint_path}")

    obj = torch.load(checkpoint_path, map_location=device, weights_only=False)

    class_names = list(CLASS_NAMES)
    meta_bits = []

    if isinstance(obj, dict) and "model_state_dict" in obj:
        state = obj["model_state_dict"]
        if obj.get("class_names"):
            class_names = list(obj["class_names"])
        if "model_name" in obj:
            meta_bits.append(f"model={obj['model_name']}")
        if "epoch" in obj:
            meta_bits.append(f"epoch={obj['epoch']}")
        if "val_accuracy" in obj:
            meta_bits.append(f"val_acc={float(obj['val_accuracy']):.2f}%")
    elif isinstance(obj, dict):
        # Raw state_dict (OrderedDict of tensors)
        state = obj
        meta_bits.append("raw_state_dict")
    else:
        raise ValueError(f"Unsupported checkpoint type: {type(obj)}")

    # Prefer split.csv order if available (source of truth for the experiment).
    if SPLIT_CSV.exists():
        split_names = resolve_class_names_from_split(SPLIT_CSV)
        if class_names != split_names:
            # Checkpoint class_names should match split; if missing, use split.
            if "class_names" not in (obj if isinstance(obj, dict) else {}):
                class_names = split_names
            elif list(obj.get("class_names", [])) != split_names:
                raise ValueError(
                    "Checkpoint class_names do not match split.csv ordering.\n"
                    f"Checkpoint: {obj.get('class_names')}\n"
                    f"split.csv:  {split_names}"
                )

    if len(class_names) != 10:
        raise ValueError(f"Expected 10 class names, got {len(class_names)}")

    model = create_vit_tiny_for_inference(num_classes=len(class_names))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        # Head/backbone mismatch is a hard error for demo reliability.
        raise RuntimeError(
            "Checkpoint is not compatible with vit_tiny_patch16_224 (10 classes).\n"
            f"Missing keys: {missing}\nUnexpected keys: {unexpected}"
        )

    # Strict re-load after compatibility check
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    status = f"Loaded: {checkpoint_path.name}"
    if meta_bits:
        status += "  |  " + ", ".join(meta_bits)
    status += f"  |  device={device}"
    return model, class_names, status


def predict_image(
    model: nn.Module,
    class_names: Sequence[str],
    image_path: Path,
    device: torch.device,
    top_k: int = 3,
) -> Tuple[str, float, List[Tuple[str, float]]]:
    image = Image.open(image_path).convert("RGB")
    tensor = TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)

    conf, pred_idx = torch.max(probs, dim=0)
    predicted_class = class_names[int(pred_idx.item())]
    confidence = float(conf.item()) * 100.0

    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(class_names)))
    top3 = [
        (class_names[int(i.item())], float(p.item()) * 100.0)
        for p, i in zip(top_probs, top_indices)
    ]
    return predicted_class, confidence, top3


class FinalViTGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("EuroSAT ViT-Tiny Classifier — Final Demo")
        # Sized for common laptop displays (e.g. 1366x768).
        self.root.geometry("1000x680")
        self.root.configure(bg="#f5f7fa")
        self.root.minsize(860, 560)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[nn.Module] = None
        self.class_names: List[str] = list(CLASS_NAMES)
        self.checkpoint_path = DEFAULT_CHECKPOINT
        self.image_path: Optional[Path] = None
        self.preview_photo: Optional[ImageTk.PhotoImage] = None

        self._build_ui()
        self._try_load_default_checkpoint()

    def _build_ui(self) -> None:
        # Header
        header = tk.Frame(self.root, bg="#1f4e79", height=70)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header,
            text="Satellite Land-Cover Classification",
            font=("Segoe UI", 20, "bold"),
            fg="white",
            bg="#1f4e79",
        ).pack(side="left", padx=24, pady=16)
        tk.Label(
            header,
            text="ViT-Tiny  |  vit_tiny_patch16_224",
            font=("Segoe UI", 11),
            fg="#d6e4f0",
            bg="#1f4e79",
        ).pack(side="right", padx=24)

        # Status bar
        status_frame = tk.Frame(self.root, bg="#e8eef5")
        status_frame.pack(fill="x")
        self.status_var = tk.StringVar(value="Model: not loaded")
        tk.Label(
            status_frame,
            textvariable=self.status_var,
            font=("Segoe UI", 10),
            fg="#1f4e79",
            bg="#e8eef5",
            anchor="w",
        ).pack(fill="x", padx=16, pady=8)

        body = tk.Frame(self.root, bg="#f5f7fa")
        body.pack(fill="both", expand=True, padx=20, pady=16)

        # Left: image preview + permanently visible action buttons
        left = tk.Frame(body, bg="white", highlightbackground="#c5d0de", highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        # Pack buttons FIRST at the bottom so they never get pushed off-screen
        # when a large preview image is shown.
        btn_row = tk.Frame(left, bg="white")
        btn_row.pack(side="bottom", fill="x", padx=16, pady=(8, 14))

        tk.Button(
            btn_row,
            text="Select Image",
            command=self.select_image,
            font=("Segoe UI", 11, "bold"),
            bg="#1f4e79",
            fg="white",
            activebackground="#163a5a",
            activeforeground="white",
            relief="flat",
            padx=18,
            pady=10,
            cursor="hand2",
        ).pack(side="left")

        tk.Button(
            btn_row,
            text="Predict Image",
            command=self.classify_image,
            font=("Segoe UI", 11, "bold"),
            bg="#2e7d32",
            fg="white",
            activebackground="#1b5e20",
            activeforeground="white",
            relief="flat",
            padx=18,
            pady=10,
            cursor="hand2",
        ).pack(side="left", padx=10)

        tk.Button(
            btn_row,
            text="Load Checkpoint...",
            command=self.browse_checkpoint,
            font=("Segoe UI", 10),
            bg="#607d8b",
            fg="white",
            activebackground="#455a64",
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=10,
            cursor="hand2",
        ).pack(side="right")

        tk.Label(
            left,
            text="Selected Image",
            font=("Segoe UI", 13, "bold"),
            bg="white",
            fg="#1f4e79",
        ).pack(anchor="w", padx=16, pady=(14, 6))

        self.filename_var = tk.StringVar(value="No image selected")
        tk.Label(
            left,
            textvariable=self.filename_var,
            font=("Segoe UI", 10),
            bg="white",
            fg="#555555",
            wraplength=420,
            justify="left",
        ).pack(anchor="w", padx=16)

        # Fixed-height preview area so buttons remain visible on laptops.
        preview_frame = tk.Frame(left, bg="#edf1f7", height=320)
        preview_frame.pack(fill="both", expand=True, padx=16, pady=12)
        preview_frame.pack_propagate(False)

        self.image_label = tk.Label(preview_frame, bg="#edf1f7")
        self.image_label.pack(expand=True)

        # Right: results
        right = tk.Frame(
            body, bg="white", width=300, highlightbackground="#c5d0de", highlightthickness=1
        )
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(
            right,
            text="Prediction",
            font=("Segoe UI", 13, "bold"),
            bg="white",
            fg="#1f4e79",
        ).pack(anchor="w", padx=18, pady=(18, 10))

        tk.Label(right, text="Predicted class", font=("Segoe UI", 10), bg="white", fg="#666").pack(
            anchor="w", padx=18
        )
        self.pred_var = tk.StringVar(value="—")
        tk.Label(
            right,
            textvariable=self.pred_var,
            font=("Segoe UI", 18, "bold"),
            bg="white",
            fg="#1f4e79",
            wraplength=320,
            justify="left",
        ).pack(anchor="w", padx=18, pady=(2, 14))

        tk.Label(right, text="Confidence", font=("Segoe UI", 10), bg="white", fg="#666").pack(
            anchor="w", padx=18
        )
        self.conf_var = tk.StringVar(value="—")
        tk.Label(
            right,
            textvariable=self.conf_var,
            font=("Segoe UI", 16, "bold"),
            bg="white",
            fg="#2e7d32",
        ).pack(anchor="w", padx=18, pady=(2, 18))

        tk.Label(
            right,
            text="Top-3 predictions",
            font=("Segoe UI", 11, "bold"),
            bg="white",
            fg="#1f4e79",
        ).pack(anchor="w", padx=18, pady=(4, 8))

        self.top3_vars = [tk.StringVar(value="—") for _ in range(3)]
        for var in self.top3_vars:
            tk.Label(
                right,
                textvariable=var,
                font=("Segoe UI", 11),
                bg="white",
                fg="#333333",
                anchor="w",
                justify="left",
            ).pack(fill="x", padx=18, pady=3)

        tip = (
            "Tip: Select any RGB satellite image\n"
            "(original, hazy, or enhanced).\n"
            "This GUI does not enhance images."
        )
        tk.Label(
            right,
            text=tip,
            font=("Segoe UI", 9),
            bg="white",
            fg="#777777",
            justify="left",
        ).pack(side="bottom", anchor="w", padx=18, pady=18)

    def _try_load_default_checkpoint(self) -> None:
        if self.checkpoint_path.exists():
            self._load_model(self.checkpoint_path)
        else:
            self.status_var.set(
                "Model: NOT LOADED — place best_vit_model.pth in "
                "experiments/vit_original/outputs/  or click 'Load Checkpoint...'"
            )

    def _load_model(self, path: Path) -> None:
        try:
            self.model, self.class_names, status = load_checkpoint(path, self.device)
            self.checkpoint_path = path
            self.status_var.set(status)
        except Exception as exc:
            self.model = None
            self.status_var.set(f"Model: FAILED to load — {exc}")
            messagebox.showerror("Checkpoint Error", str(exc))

    def browse_checkpoint(self) -> None:
        path = filedialog.askopenfilename(
            title="Select best_vit_model.pth",
            filetypes=[("PyTorch checkpoint", "*.pth *.pt"), ("All files", "*.*")],
            initialdir=str(DEFAULT_CHECKPOINT.parent),
        )
        if path:
            self._load_model(Path(path))

    def select_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select satellite RGB image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        self.image_path = Path(path)
        self.filename_var.set(self.image_path.name)

        try:
            img = Image.open(self.image_path).convert("RGB")
            # Keep preview modest so layout fits 1366x768 screens.
            img.thumbnail((300, 300))
            self.preview_photo = ImageTk.PhotoImage(img)
            self.image_label.configure(image=self.preview_photo)
        except Exception as exc:
            messagebox.showerror("Image Error", f"Could not open image:\n{exc}")
            return

        # Reset previous prediction display
        self.pred_var.set("—")
        self.conf_var.set("—")
        for var in self.top3_vars:
            var.set("—")

    def classify_image(self) -> None:
        if self.model is None:
            messagebox.showwarning(
                "Model not loaded",
                "Load best_vit_model.pth first (Load Checkpoint...).",
            )
            return
        if self.image_path is None:
            messagebox.showwarning("No image", "Please select an image first.")
            return

        try:
            pred, conf, top3 = predict_image(
                self.model, self.class_names, self.image_path, self.device, top_k=3
            )
        except Exception as exc:
            messagebox.showerror("Inference Error", str(exc))
            return

        self.pred_var.set(pred)
        self.conf_var.set(f"{conf:.2f}%")
        for i, var in enumerate(self.top3_vars):
            if i < len(top3):
                name, p = top3[i]
                var.set(f"{i + 1}. {name}  —  {p:.2f}%")
            else:
                var.set("—")


def main() -> None:
    # Ensure project root is on path when launched as a script.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    root = tk.Tk()
    FinalViTGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
