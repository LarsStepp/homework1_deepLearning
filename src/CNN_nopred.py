import torch
from torch.utils.data import DataLoader
from hw_1 import PushDataset, MLP, CNN
import matplotlib.pyplot as plt
from homework1 import Hw1Env
from multiprocessing import Process
from homework1 import collect

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def train_cnn_no_prediction():
    # Dateinamen
    img_files = [f"imgs_initial_{i}.pt" for i in range(4)]
    action_files = [f"actions_{i}.pt" for i in range(4)]
    pos_files = [f"positions_{i}.pt" for i in range(4)]
    img_after_files = [f"imgs_{i}.pt" for i in range(4)]

    # Für Positionsvorhersage
    dataset = PushDataset(img_files, action_files, pos_files)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = CNN(predict_image=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    # Training für Positionsvorhersage
    losses = []
    for epoch in range(10):
        for img, action, pos in loader:
            pred = model(img, action)
            loss = loss_fn(pred, pos)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        losses.append(loss.item())    
        print(f"Epoch {epoch}, Loss: {loss.item()}")

    # Plot Losses
    plt.figure()
    plt.plot(losses, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss per Epoch')
    plt.grid(True)
    plt.savefig(f"CNN_no_prediction_losses.png")
    plt.show()
    return model


def test_cnn_no_prediction(model:CNN):
    img_files = [f"test_imgs_initial_{i}.pt" for i in range(4)]
    action_files = [f"test_actions_{i}.pt" for i in range(4)]
    pos_files = [f"test_positions_{i}.pt" for i in range(4)]

    test_dataset = PushDataset(img_files, action_files, pos_files)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    model.eval()
    loss_fn = torch.nn.MSELoss()
    total_loss = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for img, action, pos in test_loader:
            pred = model(img, action)
            loss = loss_fn(pred, pos)
            total_loss += loss.item() * img.size(0)
            all_preds.append(pred)
            all_targets.append(pos)

    avg_loss = total_loss / len(test_dataset)
    print(f"Test MSE Loss: {avg_loss:.6f}")

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    errors = torch.norm(preds - targets, dim=1)  # L2-Abstand pro Sample
    print(f"Mean L2 Error: {errors.mean().item():.6f}")
    print(f"Median L2 Error: {errors.median().item():.6f}")

    # Fehlerverteilung plotten
    plt.figure()
    plt.hist(errors.numpy(), bins=30)
    plt.xlabel("L2 Error")
    plt.ylabel("Count")
    plt.title("Distribution of L2 Errors (Test Set)")
    plt.savefig("CNN_no_prediction_test_error_hist.png")
    plt.show()


if __name__ == "__main__":
    processes = []
    for i in range(4):
        p = Process(target=collect, args=(i, 10))
        p.start()
        processes.append(p)
        for p in processes:
            p.join()
        print("Datensammlung abgeschlossen.")
    model = train_cnn_no_prediction()
    test_cnn_no_prediction(model)

    
