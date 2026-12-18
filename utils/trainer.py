import torch
import os

from utils.graph import plot_graph


def train_model(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    epochs=5,
    model_name="model"
):

    model.train()

    best_accuracy = 0.0

    train_loss = []
    train_accuracy = []

    # Create folder if it doesn't exist
    os.makedirs("saved_models", exist_ok=True)

    for epoch in range(epochs):

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Reset gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)

            # Compute loss
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            running_loss += loss.item()

            # Calculate accuracy
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = 100 * correct / total

        # Store values for graphs
        train_loss.append(epoch_loss)
        train_accuracy.append(epoch_accuracy)

        print("=" * 60)
        print(f"Epoch [{epoch + 1}/{epochs}]")
        print(f"Loss      : {epoch_loss:.4f}")
        print(f"Accuracy  : {epoch_accuracy:.2f}%")
        print("=" * 60)

        # Save best model
        if epoch_accuracy > best_accuracy:

            best_accuracy = epoch_accuracy

            torch.save(
                model.state_dict(),
                f"saved_models/{model_name}.pth"
            )

            print("✅ Best model saved!")

    # Generate graphs
    plot_graph(
        train_loss,
        train_accuracy,
        model_name
    )

    print("\n🎉 Training Completed!")
    print(f"Best Accuracy : {best_accuracy:.2f}%")
    print(f"Model saved as : saved_models/{model_name}.pth")
    print("📈 Training graphs saved in results/")