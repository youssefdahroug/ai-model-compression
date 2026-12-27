"""Train the baseline CNN on Fashion-MNIST; checkpoint chosen on the validation split."""
import json, os, sys, time
import torch, torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

torch.manual_seed(0)
torch.set_num_threads(1)

DATA = "/downloads/ai-model-compression/data"
OUT = "/downloads/ai-model-compression"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 3

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
full = datasets.FashionMNIST(DATA, train=True, download=True, transform=tf)
datasets.FashionMNIST(DATA, train=False, download=True, transform=tf)

g = torch.Generator().manual_seed(0)
train_ds, val_ds = random_split(full, [55000, 5000], generator=g)
train_dl = DataLoader(train_ds, batch_size=128, shuffle=True, generator=g)
val_dl = DataLoader(val_ds, batch_size=512)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def accuracy(model, dl):
    model.eval()
    correct = n = 0
    with torch.no_grad():
        for x, y in dl:
            correct += (model(x).argmax(1) == y).sum().item()
            n += y.numel()
    return correct / n


model = Net()
if os.path.exists(f"{OUT}/last.pt"):
    model.load_state_dict(torch.load(f"{OUT}/last.pt"))
log = json.load(open(f"{OUT}/train_log.json")) if os.path.exists(f"{OUT}/train_log.json") else []
start_epoch = len(log)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

best_val = max([r["val_acc"] for r in log], default=0.0)
for ep in range(start_epoch, EPOCHS):
    t0 = time.time()
    model.train()
    for x, y in train_dl:
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    val = accuracy(model, val_dl)
    log.append({"epoch": ep + 1, "val_acc": round(val, 4), "seconds": round(time.time() - t0, 1)})
    torch.save(model.state_dict(), f"{OUT}/last.pt")
    if val > best_val:
        best_val = val
        torch.save(model.state_dict(), f"{OUT}/best.pt")
    json.dump(log, open(f"{OUT}/train_log.json", "w"), indent=1)
    print(json.dumps(log[-1]), flush=True)

print("done", json.dumps(log), flush=True)
