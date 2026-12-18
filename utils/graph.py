import matplotlib.pyplot as plt
import os


def plot_graph(train_loss, train_accuracy, model_name):

    os.makedirs("results", exist_ok=True)

    # Loss Graph
    plt.figure(figsize=(8, 5))
    plt.plot(train_loss, marker='o')
    plt.title(f"{model_name} Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(f"results/{model_name}_loss.png")
    plt.close()

    # Accuracy Graph
    plt.figure(figsize=(8, 5))
    plt.plot(train_accuracy, marker='o')
    plt.title(f"{model_name} Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True)
    plt.savefig(f"results/{model_name}_accuracy.png")
    plt.close()

    print("Graphs Saved Successfully!")