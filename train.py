import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm
from tqdm import tqdm

DATA_DIR = "../MORPH"
OUTPUT_DIR = "../results_morph"
MODEL_OUTPUT_DIR = "../models_morph"

IMG_SIZE = 224
BATCH_SIZE = 32

PHASE1_EPOCHS = 10
TOTAL_EPOCHS = 150
PATIENCE = 15

PHASE1_LR = 1e-3
PHASE2_LR = 1e-5

CS_THRESHOLD = 5

# GPU only
DEVICE = torch.device("cuda")
print("Using GPU:", torch.cuda.get_device_name(0))


MODELS = {
    "EfficientNetV2B0": "tf_efficientnetv2_b0",
    "ConvNeXtV2Tiny": "convnextv2_tiny",
    "InceptionNeXt": "inception_next_tiny",
    "MobileNetV3Large": "mobilenetv3_large_100",
    "RepVGG": "repvgg_a0",
    "RegNetY": "regnety_004",
    "DenseNet201": "densenet201",
}


class MORPHDataset(Dataset):
    def __init__(self, image_dir, csv_path, transform=None):
        self.image_dir = Path(image_dir)
        self.csv_path = Path(csv_path)
        self.transform = transform

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image folder not found: {self.image_dir}")
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")

        self.samples = []
        skipped = 0

        with open(self.csv_path, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)

            required_columns = {"age", "filename"}
            if not required_columns.issubset(set(reader.fieldnames or [])):
                raise ValueError(
                    f"CSV must contain columns: {required_columns}. "
                    f"Found columns: {reader.fieldnames}"
                )

            for row in reader:
                try:
                    age = float(row["age"])
                    filename = row["filename"].strip()
                except Exception:
                    skipped += 1
                    continue

                image_path = self._find_image(filename)

                if image_path is None:
                    skipped += 1
                    continue

                self.samples.append((image_path, age))

        print(
            f"{self.csv_path}: valid images = {len(self.samples)}, "
            f"skipped = {skipped}"
        )

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No valid MORPH images found using {self.csv_path} "
                f"and folder {self.image_dir}"
            )

    def _find_image(self, filename):
        # CSV filename example: 00013_00M19.JPG
        # Actual files may be .JPG, .jpg, .jpeg, .png etc.
        direct_path = self.image_dir / filename
        if direct_path.exists():
            return direct_path

        stem = Path(filename).stem
        possible_exts = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

        for ext in possible_exts:
            candidate = self.image_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate

        # Last fallback: search case-insensitively by stem
        matches = list(self.image_dir.glob(f"{stem}.*"))
        if len(matches) > 0:
            return matches[0]

        return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, age = self.samples[idx]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        age = torch.tensor(age, dtype=torch.float32)

        return image, age

common_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def evaluate_model(model, loader, cs_threshold=CS_THRESHOLD):
    model.eval()

    total_abs_error = 0.0
    total_squared_error = 0.0
    correct_cs = 0
    total_samples = 0

    with torch.no_grad():
        for images, ages in loader:
            images = images.to(DEVICE)
            ages = ages.to(DEVICE).view(-1, 1)

            outputs = model(images)

            abs_error = torch.abs(outputs - ages)

            total_abs_error += torch.sum(abs_error).item()
            total_squared_error += torch.sum((outputs - ages) ** 2).item()
            correct_cs += torch.sum(abs_error <= cs_threshold).item()
            total_samples += ages.size(0)

    mae = total_abs_error / total_samples
    rmse = (total_squared_error / total_samples) ** 0.5
    cs = correct_cs / total_samples

    return mae, rmse, cs


def train_one_epoch(model, loader, optimizer, criterion, display_name, epoch, total_epochs, phase_name):
    model.train()

    train_abs_error = 0.0
    train_samples = 0

    loop_name = f"{display_name} {phase_name} Epoch {epoch}/{total_epochs}"

    for images, ages in tqdm(loader, desc=loop_name):
        images = images.to(DEVICE)
        ages = ages.to(DEVICE).view(-1, 1)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, ages)

        loss.backward()
        optimizer.step()

        train_abs_error += torch.sum(torch.abs(outputs.detach() - ages)).item()
        train_samples += ages.size(0)

    train_mae = train_abs_error / train_samples

    return train_mae


def freeze_backbone_train_head(model):
    for param in model.parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        if (
            "classifier" in name.lower()
            or "head" in name.lower()
            or "fc" in name.lower()
        ):
            param.requires_grad = True


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True

def model_already_in_final_csv(final_csv, display_name):
    if not final_csv.exists():
        return False

    with open(final_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Model") == display_name:
                return True

    return False


def get_last_epoch_from_log(log_file):
    if not log_file.exists():
        return 0

    last_epoch = 0
    with open(log_file, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                last_epoch = max(last_epoch, int(row["Epoch"]))
            except Exception:
                pass

    return last_epoch


def get_best_values_from_log(log_file):
    best_valid_mae = float("inf")
    best_epoch = 0
    best_train_mae = 0.0
    best_valid_rmse = 0.0
    best_valid_cs = 0.0
    patience_counter = 0
    epochs_since_best = 0

    if not log_file.exists():
        return (
            best_valid_mae,
            best_epoch,
            best_train_mae,
            best_valid_rmse,
            best_valid_cs,
            patience_counter
        )

    with open(log_file, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                epoch = int(row["Epoch"])
                train_mae = float(row["Train MAE"])
                valid_mae = float(row["Validation MAE"])
                valid_rmse = float(row["Validation RMSE"])
                valid_cs = float(row["Validation CS@5"])
            except Exception:
                continue

            if valid_mae < best_valid_mae:
                best_valid_mae = valid_mae
                best_epoch = epoch
                best_train_mae = train_mae
                best_valid_rmse = valid_rmse
                best_valid_cs = valid_cs
                epochs_since_best = 0
            else:
                epochs_since_best += 1

    patience_counter = epochs_since_best

    return (
        best_valid_mae,
        best_epoch,
        best_train_mae,
        best_valid_rmse,
        best_valid_cs,
        patience_counter
    )


def save_resume_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    scheduler,
    epoch,
    phase,
    best_valid_mae,
    best_epoch,
    best_train_mae,
    best_valid_rmse,
    best_valid_cs,
    patience_counter
):
    checkpoint = {
        "epoch": epoch,
        "phase": phase,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_valid_mae": best_valid_mae,
        "best_epoch": best_epoch,
        "best_train_mae": best_train_mae,
        "best_valid_rmse": best_valid_rmse,
        "best_valid_cs": best_valid_cs,
        "patience_counter": patience_counter,
    }

    torch.save(checkpoint, checkpoint_path)


def try_load_resume(
    model,
    model_dir,
    log_file,
    resume
):
    best_valid_mae = float("inf")
    best_epoch = 0
    best_train_mae = 0.0
    best_valid_rmse = 0.0
    best_valid_cs = 0.0
    patience_counter = 0
    start_epoch = 1
    loaded_checkpoint = None

    if not resume:
        return (
            start_epoch,
            loaded_checkpoint,
            best_valid_mae,
            best_epoch,
            best_train_mae,
            best_valid_rmse,
            best_valid_cs,
            patience_counter
        )

    checkpoint_path = model_dir / "resume_checkpoint.pth"
    last_model_path = model_dir / "last_model.pth"

    if checkpoint_path.exists():
        print(f"Resuming from full checkpoint: {checkpoint_path}")
        loaded_checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(loaded_checkpoint["model_state_dict"])

        start_epoch = int(loaded_checkpoint["epoch"]) + 1
        best_valid_mae = loaded_checkpoint.get("best_valid_mae", float("inf"))
        best_epoch = loaded_checkpoint.get("best_epoch", 0)
        best_train_mae = loaded_checkpoint.get("best_train_mae", 0.0)
        best_valid_rmse = loaded_checkpoint.get("best_valid_rmse", 0.0)
        best_valid_cs = loaded_checkpoint.get("best_valid_cs", 0.0)
        patience_counter = loaded_checkpoint.get("patience_counter", 0)

    elif last_model_path.exists():
        print(f"Full checkpoint not found. Loading weights only from: {last_model_path}")
        model.load_state_dict(torch.load(last_model_path, map_location=DEVICE, weights_only=True))

        last_epoch = get_last_epoch_from_log(log_file)
        start_epoch = last_epoch + 1

        (
            best_valid_mae,
            best_epoch,
            best_train_mae,
            best_valid_rmse,
            best_valid_cs,
            patience_counter
        ) = get_best_values_from_log(log_file)

        print(
            "Optimizer/scheduler state was not found, so optimizer will restart, "
            "but model weights will continue from last_model.pth."
        )
    else:
        print("Resume requested, but no checkpoint/last_model.pth found. Starting from epoch 1.")

    print(f"Start epoch: {start_epoch}")

    return (
        start_epoch,
        loaded_checkpoint,
        best_valid_mae,
        best_epoch,
        best_train_mae,
        best_valid_rmse,
        best_valid_cs,
        patience_counter
    )


def train_one_model(display_name, timm_name, resume=False):
    print("\n===================================")
    print(f"Training model: {display_name}")
    print("===================================")

    model_dir = Path(MODEL_OUTPUT_DIR) / display_name
    result_dir = Path(OUTPUT_DIR) / display_name

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = MORPHDataset(
        image_dir=f"{DATA_DIR}/Images/Train",
        csv_path=f"{DATA_DIR}/Index/train.csv",
        transform=common_transform
    )
    valid_dataset = MORPHDataset(
        image_dir=f"{DATA_DIR}/Images/Validation",
        csv_path=f"{DATA_DIR}/Index/validation.csv",
        transform=common_transform
    )
    test_dataset = MORPHDataset(
        image_dir=f"{DATA_DIR}/Images/Test",
        csv_path=f"{DATA_DIR}/Index/test.csv",
        transform=common_transform
    )

    print("Train images:", len(train_dataset))
    print("Valid images:", len(valid_dataset))
    print("Test images :", len(test_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model = timm.create_model(
        timm_name,
        pretrained=True,
        num_classes=1
    )

    model = model.to(DEVICE)

    criterion = nn.L1Loss()

    log_file = result_dir / "train_log.csv"
    checkpoint_path = model_dir / "resume_checkpoint.pth"

    if (not resume) or (not log_file.exists()):
        with open(log_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Epoch",
                "Phase",
                "Train MAE",
                "Validation MAE",
                "Validation RMSE",
                "Validation CS@5",
                "Learning Rate"
            ])

    (
        start_epoch,
        loaded_checkpoint,
        best_valid_mae,
        best_epoch,
        best_train_mae,
        best_valid_rmse,
        best_valid_cs,
        patience_counter
    ) = try_load_resume(model, model_dir, log_file, resume)

    # -------------------------
    # Phase 1
    # -------------------------
    if start_epoch <= PHASE1_EPOCHS:
        print("\nPhase 1: Freezing backbone and training regression head only")

        freeze_backbone_train_head(model)

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=PHASE1_LR,
            weight_decay=1e-4
        )

        if loaded_checkpoint is not None and loaded_checkpoint.get("phase") == "Phase 1":
            optimizer.load_state_dict(loaded_checkpoint["optimizer_state_dict"])

        for epoch in range(start_epoch, PHASE1_EPOCHS + 1):
            start_time = time.time()

            train_mae = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                display_name,
                epoch,
                TOTAL_EPOCHS,
                "Phase 1"
            )

            valid_mae, valid_rmse, valid_cs = evaluate_model(model, valid_loader)

            current_lr = optimizer.param_groups[0]["lr"]
            epoch_time = time.time() - start_time

            print(
                f"Epoch [{epoch}/{TOTAL_EPOCHS}] "
                f"Phase 1 | "
                f"Train MAE: {train_mae:.4f} | "
                f"Valid MAE: {valid_mae:.4f} | "
                f"Valid RMSE: {valid_rmse:.4f} | "
                f"Valid CS@5: {valid_cs:.4f} | "
                f"LR: {current_lr:.6f} | "
                f"Time: {epoch_time:.1f}s"
            )

            with open(log_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch,
                    "Phase 1",
                    train_mae,
                    valid_mae,
                    valid_rmse,
                    valid_cs,
                    current_lr
                ])

            torch.save(model.state_dict(), model_dir / "last_model.pth")

            if valid_mae < best_valid_mae:
                best_valid_mae = valid_mae
                best_valid_rmse = valid_rmse
                best_valid_cs = valid_cs
                best_train_mae = train_mae
                best_epoch = epoch
                patience_counter = 0
                torch.save(model.state_dict(), model_dir / "best_model.pth")
                print("Best model saved.")
            else:
                patience_counter += 1

            save_resume_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                None,
                epoch,
                "Phase 1",
                best_valid_mae,
                best_epoch,
                best_train_mae,
                best_valid_rmse,
                best_valid_cs,
                patience_counter
            )

        start_epoch = PHASE1_EPOCHS + 1

    # -------------------------
    # Phase 2
    # -------------------------
    if start_epoch <= TOTAL_EPOCHS:
        print("\nPhase 2: Unfreezing all layers and fine-tuning full model")

        unfreeze_all(model)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=PHASE2_LR,
            weight_decay=1e-4
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5
        )

        if loaded_checkpoint is not None and loaded_checkpoint.get("phase") == "Phase 2":
            optimizer.load_state_dict(loaded_checkpoint["optimizer_state_dict"])
            if loaded_checkpoint.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(loaded_checkpoint["scheduler_state_dict"])

        phase2_start = max(start_epoch, PHASE1_EPOCHS + 1)

        for epoch in range(phase2_start, TOTAL_EPOCHS + 1):
            start_time = time.time()

            train_mae = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                display_name,
                epoch,
                TOTAL_EPOCHS,
                "Phase 2"
            )

            valid_mae, valid_rmse, valid_cs = evaluate_model(model, valid_loader)

            scheduler.step(valid_mae)

            current_lr = optimizer.param_groups[0]["lr"]
            epoch_time = time.time() - start_time

            print(
                f"Epoch [{epoch}/{TOTAL_EPOCHS}] "
                f"Phase 2 | "
                f"Train MAE: {train_mae:.4f} | "
                f"Valid MAE: {valid_mae:.4f} | "
                f"Valid RMSE: {valid_rmse:.4f} | "
                f"Valid CS@5: {valid_cs:.4f} | "
                f"LR: {current_lr:.6f} | "
                f"Time: {epoch_time:.1f}s"
            )

            with open(log_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch,
                    "Phase 2",
                    train_mae,
                    valid_mae,
                    valid_rmse,
                    valid_cs,
                    current_lr
                ])

            torch.save(model.state_dict(), model_dir / "last_model.pth")

            if valid_mae < best_valid_mae:
                best_valid_mae = valid_mae
                best_valid_rmse = valid_rmse
                best_valid_cs = valid_cs
                best_train_mae = train_mae
                best_epoch = epoch
                patience_counter = 0

                torch.save(model.state_dict(), model_dir / "best_model.pth")
                print("Best model saved.")
            else:
                patience_counter += 1

            save_resume_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler,
                epoch,
                "Phase 2",
                best_valid_mae,
                best_epoch,
                best_train_mae,
                best_valid_rmse,
                best_valid_cs,
                patience_counter
            )

            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

    print(f"\nTesting best model for {display_name}...")

    model.load_state_dict(
        torch.load(
            model_dir / "best_model.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    test_mae, test_rmse, test_cs = evaluate_model(model, test_loader)

    with open(result_dir / "metrics.txt", "w") as f:
        f.write(f"Model: {display_name}\n")
        f.write(f"TIMM Model Name: {timm_name}\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Train MAE at Best Epoch: {best_train_mae:.4f}\n")
        f.write(f"Best Validation MAE: {best_valid_mae:.4f}\n")
        f.write(f"Best Validation RMSE: {best_valid_rmse:.4f}\n")
        f.write(f"Best Validation CS@5: {best_valid_cs:.4f}\n")
        f.write(f"Test MAE: {test_mae:.4f}\n")
        f.write(f"Test RMSE: {test_rmse:.4f}\n")
        f.write(f"Test CS@5: {test_cs:.4f}\n")

    print(f"\nCompleted: {display_name}")
    print(f"Best Epoch: {best_epoch}")
    print(f"Train MAE: {best_train_mae:.4f}")
    print(f"Validation MAE: {best_valid_mae:.4f}")
    print(f"Validation RMSE: {best_valid_rmse:.4f}")
    print(f"Validation CS@5: {best_valid_cs:.4f}")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test CS@5: {test_cs:.4f}")

    return [
        display_name,
        best_epoch,
        best_train_mae,
        best_valid_mae,
        best_valid_rmse,
        best_valid_cs,
        test_mae,
        test_rmse,
        test_cs
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="all",
        help="Model name to train, or 'all'"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue training from resume_checkpoint.pth or last_model.pth"
    )

    args = parser.parse_args()

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(MODEL_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    if args.model == "all":
        selected_models = MODELS
    else:
        if args.model not in MODELS:
            print("Invalid model name.")
            print("Available models:")
            for name in MODELS.keys():
                print(name)
            exit()
        selected_models = {args.model: MODELS[args.model]}


    final_csv = Path(OUTPUT_DIR) / "final_results.csv"

    if not final_csv.exists():
        with open(final_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Model",
                "Best Epoch",
                "Train MAE",
                "Validation MAE",
                "Validation RMSE",
                "Validation CS@5",
                "Test MAE",
                "Test RMSE",
                "Test CS@5"
            ])

    for display_name, timm_name in selected_models.items():

        if model_already_in_final_csv(final_csv, display_name):
            print(f"Skipping {display_name} (already completed).")
            continue

        result = train_one_model(display_name, timm_name, resume=args.resume)

        if result is None:
            continue

        with open(final_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(result)

    print("\nTraining completed.")
    print("Final results saved at ../results_morph/final_results.csv")
        
