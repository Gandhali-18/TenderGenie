import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import v2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# 1. Load FashionMNIST dataset
transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True)
])

training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

# 2. Split training data into training and validation
train_data, val_data = random_split(
    training_data,
    [55000, 5000],
    generator=torch.Generator().manual_seed(42)
)

# 3. Create DataLoaders
train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=64,
    shuffle=False
)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False
)

# 4. Define CNN architecture
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

# 5. Initialize model, loss and optimizer
model = CNN()
loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# 6. Training and validation loop
epochs = 12
best_val_loss = float("inf")
best_epoch = 0

for epoch in range(epochs):

    # Training phase
    model.train()
    train_loss = 0

    for images, labels in train_loader:
        predictions = model(images)
        loss = loss_fn(predictions, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Validation phase
    model.eval()
    val_loss = 0

    with torch.no_grad():
        for images, labels in val_loader:
            predictions = model(images)
            loss = loss_fn(predictions, labels)
            val_loss += loss.item()

    val_loss /= len(val_loader)

    # Display loss
    print(f"\nEpoch {epoch + 1}/{epochs}")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")

    # Save best checkpoint
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            "best_model.pth"
        )

        print(f"Best checkpoint saved at Epoch {best_epoch}!")

# 7. Reload best checkpoint
print("\nReloading best checkpoint...")

model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

print("Best checkpoint loaded successfully!")

# 8. Evaluate on test dataset
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        predictions = model(images)
        predicted_labels = predictions.argmax(dim=1)

        correct += (predicted_labels == labels).sum().item()
        total += labels.size(0)

# 9. Calculate test accuracy
accuracy = (correct / total) * 100

print("\nFinal Test Results")
print(f"Best Epoch: {best_epoch}/{epochs}")
print(f"Best Validation Loss: {best_val_loss:.4f}")
print(f"Test Accuracy: {accuracy:.2f}%")
