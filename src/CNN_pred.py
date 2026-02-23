import os
import torch
from torch.utils.data import DataLoader
from hw_1 import PushDataset, MLP, CNN
import matplotlib.pyplot as plt

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Dateinamen
img_files = [f"imgs_initial_{i}.pt" for i in range(4)]
action_files = [f"actions_{i}.pt" for i in range(4)]
pos_files = [f"positions_{i}.pt" for i in range(4)]
img_after_files = [f"imgs_{i}.pt" for i in range(4)]



# ------------------------------------------
# Funktionen für Training und Test
# ------------------------------------------

def train_cnn_prediction(img_files, action_files, pos_files, img_after_files,
                         epochs=6, batch_size=8, lr=1e-3):
    dataset = PushDataset(img_files, action_files, pos_files, img_after_files,
                          predict_image=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = CNN(predict_image=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    losses = []
    for epoch in range(epochs):
        for img, action, imgs_after in loader:
            pred = model(img, action)
            loss = loss_fn(pred, imgs_after)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
        print(f"Epoch {epoch}, Loss: {loss.item()}")

    # Plot losses
    plt.figure()
    plt.plot(losses, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss per Epoch (Image Prediction)')
    plt.grid(True)
    plt.savefig("CNN_prediction_losses.png")
    plt.show()

    return model, losses


def test_cnn_prediction(model: CNN):
    """Evaluates ein trainiertes Modell auf den Testdaten und zeigt eine
    Beispielvorhersage im Vergleich zur tatsächlichen Nachher-Bild.

    Gibt den durchschnittlichen MSE-Loss zurück."""
    test_img_files = [f"test_imgs_initial_{i}.pt" for i in range(4)]
    test_action_files = [f"test_actions_{i}.pt" for i in range(4)]
    test_pos_files = [f"test_positions_{i}.pt" for i in range(4)]
    test_after_files = [f"test_imgs_{i}.pt" for i in range(4)]

    test_dataset = PushDataset(test_img_files, test_action_files, test_pos_files,
                                test_after_files, predict_image=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    model.eval()
    loss_fn = torch.nn.MSELoss()
    total_loss = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for img, action, imgs_after in test_loader:
            pred = model(img, action)
            loss = loss_fn(pred, imgs_after)
            total_loss += loss.item() * img.size(0)
            all_preds.append(pred)
            all_targets.append(imgs_after)

    avg_loss = total_loss / len(test_dataset)
    print(f"Test MSE Loss: {avg_loss:.6f}")

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    errors = (preds - targets).view(preds.size(0), -1).norm(dim=1)
    print(f"Mean L2 Error: {errors.mean().item():.6f}")
    print(f"Median L2 Error: {errors.median().item():.6f}")

    # Visual comparison für erstes Beispiel
    idx = 0
    initial = test_dataset.imgs[idx]
    actual_after = targets[idx]
    predicted_after = preds[idx]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(initial.permute(1, 2, 0))
    axes[0].set_title('Initial Image')
    axes[0].axis('off')

    axes[1].imshow(actual_after.permute(1, 2, 0))
    axes[1].set_title('Actual After')
    axes[1].axis('off')

    axes[2].imshow(predicted_after.permute(1, 2, 0))
    axes[2].set_title('Predicted After')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig('CNN_prediction_comparison.png')
    plt.show()

    return avg_loss


# ------------------------------------------
# Hauptskript
# ------------------------------------------

if __name__ == '__main__':
    # Dataset-Dateinamen für Training
    img_files = [f"imgs_initial_{i}.pt" for i in range(4)]
    action_files = [f"actions_{i}.pt" for i in range(4)]
    pos_files = [f"positions_{i}.pt" for i in range(4)]
    img_after_files = [f"imgs_{i}.pt" for i in range(4)]

    trained_model, training_losses = train_cnn_prediction(
        img_files, action_files, pos_files, img_after_files,
        epochs=6, batch_size=8, lr=1e-3)

    test_loss = test_cnn_prediction(trained_model)
