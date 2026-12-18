import torch
import os
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def evaluate_model(model, test_loader, device, class_names, model_name):

    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(
        all_labels,
        all_predictions,
        average='weighted'
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average='weighted'
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average='weighted'
    )

    cm = confusion_matrix(
        all_labels,
        all_predictions
    )

    print("\n========== Evaluation ==========")
    print(f"Accuracy : {accuracy*100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    # Create results folder
    os.makedirs("results", exist_ok=True)

    # Plot confusion matrix
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(10, 10))

    disp.plot(
        ax=ax,
        xticks_rotation=45,
        cmap="Blues",
        colorbar=True
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        f"results/{model_name}_confusion_matrix.png"
    )

    plt.close()

    print("✅ Confusion Matrix saved!")

    return accuracy, precision, recall, f1