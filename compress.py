"""Measure float32 vs int8 quantization vs magnitude pruning: accuracy, file size, CPU latency."""
import copy, io, json, statistics, time
import torch, torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

torch.manual_seed(0)
torch.set_num_threads(1)
OUT = "/downloads/ai-model-compression"
tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
full = datasets.FashionMNIST(f"{OUT}/data", train=True, download=False, transform=tf)
test = datasets.FashionMNIST(f"{OUT}/data", train=False, download=False, transform=tf)
g = torch.Generator().manual_seed(0)
train_ds, val_ds = random_split(full, [55000, 5000], generator=g)
val_dl = DataLoader(val_ds, batch_size=512)
test_dl = DataLoader(test, batch_size=512)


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


def acc(model, dl):
    model.eval()
    c = n = 0
    with torch.no_grad():
        for x, y in dl:
            c += (model(x).argmax(1) == y).sum().item(); n += y.numel()
    return c / n


def size_kb(obj):
    buf = io.BytesIO(); torch.save(obj, buf); return round(buf.tell() / 1024, 1)


def latency_ms(model, n=200):
    model.eval()
    x = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        for _ in range(20):
            model(x)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); model(x); ts.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(ts), 2)


base = Net(); base.load_state_dict(torch.load(f"{OUT}/best.pt")); base.eval()

# linear baseline: one dense layer on raw pixels, same 7-epoch budget
lin = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
opt = torch.optim.Adam(lin.parameters(), lr=1e-3); lf = nn.CrossEntropyLoss()
dl = DataLoader(train_ds, batch_size=128, shuffle=True, generator=g)
for _ in range(7):
    lin.train()
    for x, y in dl:
        opt.zero_grad(); lf(lin(x), y).backward(); opt.step()

variants = {}
variants["float32"] = copy.deepcopy(base)
variants["linear baseline"] = lin

dyn = torch.quantization.quantize_dynamic(copy.deepcopy(base), {nn.Linear}, dtype=torch.qint8)
variants["dynamic int8"] = dyn

class QNet(nn.Module):
    """QuantStub/DeQuantStub wrapper so static int8 sees quantized inputs."""

    def __init__(self, inner):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.inner = inner
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        return self.dequant(self.inner(self.quant(x)))


static = QNet(copy.deepcopy(base)).eval()
static.qconfig = torch.ao.quantization.get_default_qconfig("fbgemm")
torch.ao.quantization.prepare(static, inplace=True)
with torch.no_grad():
    for i, (x, y) in enumerate(val_dl):
        static(x)
        if i >= 2:
            break
torch.ao.quantization.convert(static, inplace=True)
variants["static int8"] = static

for amount in (0.5, 0.8):
    m = copy.deepcopy(base)
    prune.global_unstructured(
        [(mod, "weight") for mod in m.modules() if isinstance(mod, (nn.Conv2d, nn.Linear))],
        pruning_method=prune.L1Unstructured, amount=amount)
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            prune.remove(mod, "weight")
    variants[f"pruned {int(amount*100)}%"] = m
    if amount == 0.8:
        variants["pruned 80% + dynamic int8"] = torch.quantization.quantize_dynamic(
            copy.deepcopy(m), {nn.Linear}, dtype=torch.qint8)

zeros = total = 0
for mod in variants["pruned 80%"].modules():
    if isinstance(mod, (nn.Conv2d, nn.Linear)):
        zeros += int((mod.weight == 0).sum()); total += mod.weight.numel()

rows = []
for name, m in variants.items():
    rows.append({"variant": name, "val_acc": round(acc(m, val_dl), 4),
                 "size_kb": size_kb(m), "latency_ms": latency_ms(m)})

for r in rows:
    r["test_acc"] = round(acc(variants[r["variant"]], test_dl), 4)

json.dump({"rows": rows, "pruned80_sparsity": round(zeros / total, 4),
           "train_log": json.load(open(f"{OUT}/train_log.json"))},
          open(f"{OUT}/results.json", "w"), indent=1)
print(json.dumps(rows, indent=1))
print("sparsity at 80%:", round(zeros / total, 4))
