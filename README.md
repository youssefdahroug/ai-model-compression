# AI Model Compression Study (Day 32)

What int8 quantization and magnitude pruning actually do to a small CNN: accuracy, file size and CPU latency, measured on Fashion-MNIST.

## Dataset and split

- Fashion-MNIST: 70,000 28x28 grayscale images, 10 clothing classes (60,000 train / 10,000 official test).

- The 60,000 training images are split 55,000 train / 5,000 validation with a fixed seed (0).

- **Which split did the selecting:** the number of training epochs, the compression variants kept, and every configuration choice were made on the 5,000-image validation split. The 10,000-image official test split was scored once, after the variants were fixed.

## Model

A small CNN: Conv(1->16, 3x3) - ReLU - MaxPool, Conv(16->32, 3x3) - ReLU - MaxPool, FC(1568->128) - ReLU - Dropout(0.2) - FC(128->10). Trained 9 epochs with Adam (lr 1e-3, batch 128); the checkpoint kept is the one with the best validation accuracy (epoch 7, 91.88%). Trained on one CPU core.

## Results (official test split, scored once)

| Variant | Val acc | Test acc | Size | CPU latency / image |
| --- | --- | --- | --- | --- |
| float32 | 91.88% | 91.48% | 814.9 KB | 0.15 ms |
| linear baseline | 85.44% | 84.40% | 33.4 KB | 0.01 ms |
| dynamic int8 | 91.86% | 91.52% | 224.0 KB | 0.19 ms |
| static int8 | 91.78% | 91.32% | 215.7 KB | 0.19 ms |
| pruned 50% | 91.80% | 91.42% | 815.0 KB | 0.15 ms |
| pruned 80% | 89.80% | 89.59% | 815.0 KB | 0.16 ms |
| pruned 80% + dynamic int8 | 89.86% | 89.49% | 224.0 KB | 0.17 ms |

Size is the serialized PyTorch model in KB. Latency is the median of 200 single-image forward passes on one CPU core after 20 warm-up runs.

## What the numbers say

- **int8 quantization buys memory, not speed.** Dynamic int8 is 3.6x smaller (814.9 KB -> 224.0 KB) and its test accuracy is unchanged within noise (91.48% -> 91.52%). On this CPU it is slightly *slower* per image (0.15 ms -> 0.19 ms): at this model size the quantize/dequantize overhead outweighs the cheaper arithmetic. The usual "int8 is 4x faster" claim does not hold here.

- **Static int8 is not better than dynamic here.** 215.7 KB and 91.32% - a slightly smaller file and a slightly lower score, for a calibration step that needs representative data.

- **Pruning 80% of the weights costs 1.9 accuracy points and saves nothing on disk.** Unstructured pruning leaves zeros in a dense tensor, so the file stays 815 KB. It only pays off with a sparse format or hardware support, which this project does not claim.

- **The linear baseline is the size story.** A single dense layer gets 84.40% at 33.4 KB and 0.01 ms. If deployment size is the constraint, the architecture, not the compression, is where the win is.

## Caveats

- One seed, one CPU core, one dataset. Latency numbers are for this machine and this build of PyTorch, not a phone or an accelerator.

- Dynamic quantization was applied to the Linear layers only; the convolutions stay float32. Static quantization covers the whole graph.

- No sparse kernel, no structured pruning, no quantization-aware training. Each of those would change the conclusion and none of them was run.

## Run it

```
pip install -r requirements.txt
python train.py 9     # trains, keeps the best-on-validation checkpoint
python compress.py    # quantizes, prunes, measures, writes results.json
```
