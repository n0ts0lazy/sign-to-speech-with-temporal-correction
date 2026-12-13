# MViT, Windows V1-optimized

## What the two snapshots mean

The finalized [paper-match](https://github.com/n0ts0lazy/sign-to-speech-with-temporal-correction/releases/download/v1.0-optimized/paper_version.zip) and [optimized](https://github.com/n0ts0lazy/sign-to-speech-with-temporal-correction/releases/download/v1.0-optimized/optimized_version.zip) folders each contain `resnet.pt`, `mvit.pt` and `dual.onnx`. The combined graph accepts `resnet_input` and `mvit_input` and returns separate `resnet_output` and `mvit_output` logits. Recorded replay timings used separate sessions before packaging. The table below uses the trainer’s original filenames.

The paper's Figure 5 and section 4.1 on page 9 show **training** peaks. [The original MViT log](results/training_log_mvit_WLASL.csv) gives 73.04% at epoch 116. Its highest measured pooled score was 3.21% at epoch 90. The paper's 53.13% unseen-data result describes the system as a whole.

| File | Selection rule |
| --- | --- |
| `paper.pt` | Smallest absolute distance from the training peak, 73.04% for MViT and approximately 100% for ResNet |
| `best.pt` | Highest measured standalone validation top-1 accuracy |

Ties keep the first saved epoch. Each file carries the model state, ordered classes, epoch and scores. Both roles can select the same weights. The MViT trainer embeds optimizer state in these two files. Test data never selects the best model. These are local PyTorch snapshots and require a matching export for ONNX.

For ResNet the [selection record](results/windows/resnet_selection.json) uses only retained weights. Epoch 37 was closest to the paper among retained checkpoints. Epoch 27 had a slightly higher training score but its weights were never saved. Epoch 7 first achieved 100% validation.

## Dataset and label contract

The complete WLASL v0.3 split has 14,289 train, 3,916 validation and 2,878 test samples. All 2,000 glosses occur in training. Training strips and lowercases glosses and sorts the resulting unique vocabulary. The same ordered names must appear in the checkpoint and runtime map. A cache hit shares RGB pixels only. The sample ID determines its label and split.

There are 19,998 distinct transcoded video hashes for 21,083 IDs. Of 900 repeated hashes, 846 have multiple glosses. The split contains 285 validation and 156 test entries sharing a hash with training. The supplemental score excludes those 285 validation examples. It does not guarantee signer independence or remove near-duplicates. The larger dataset and different splits limit direct comparisons with the paper's 1,990-class run.

## Single-epoch benchmark

The pilot uses 16 sampled RGB frames at 224×224, batch 6, weighted cross entropy, fused AdamW and the original first-epoch warmup and freezing rule. Ten I/O threads prefetch up to 24 batches into pinned memory. Cached pixels cross to CUDA as bytes and are scaled on device. BF16 autocast changes numerical precision. Weights and optimizer state remain FP32.

The timing trial uses 32 warmup batches and eight alternating blocks of 64 batches. Each clip trains once. The buffered mode uses asynchronous transfers and reports metrics every eight updates. Training selects the faster median for the rest of the pilot. The additional validation pass is inference only. Pilot metrics and weights are isolated from final snapshots.

The historical PyTorchVideo MViT-B initialization matches just 58 of 397 torchvision MViT-v2-S tensors, all normalization parameters. Only 22,272 of 35,768,144 state elements transfer. The first timing pilot used that initialization. Training took 592.60 seconds at 24.11 clips/s. The original first epoch took 488.8 seconds on roughly 8,328 samples. Validation scored 3/3,916, including 3/3,631 after excluding exact training matches.

## Full trainer

The December 12 run uses the approved torchvision Kinetics-400 MViT-v2-S download. SHA-256 is `ae3be16733081f6d1cd40e4ab980ca23d6df6dc6486d15ada05a5e8ab8c9b975`. All 395 backbone tensors load strictly. Only the 2,000-class classifier starts fresh. The model input hook normalizes RGB values from [0,1] with mean 0.45 and standard deviation 0.225. This hook is not part of the state dictionary. Apply the stored `training_state.input` normalization exactly once when loading or exporting these snapshots. The historical BGR webcam preprocessing remains a separate reconstruction path.

The full trainer uses all available processors without process-level CPU, RAM or VRAM quotas. The fresh run uses a 500-epoch maximum and matching cosine schedule, batch size 6 and training-based patience of 50. Training and validation show separate progress bars every epoch. Each completed epoch adds one row to `training_log_mvit.csv` with both losses, accuracies, phase timings and selected epochs. Selection uses the official validation split. The overlap-filtered score is reported separately. The pilot weights were cleared after the audit. Only the pilot settings and label checks are read on startup.

Median clips/s in three short same-batch trials with the compatible weights, including forward, backward and optimizer updates, excluding disk reads and validation:

| Phase | Stock | Cached indices and BF16 softmax | Fused attention |
| --- | ---: | ---: | ---: |
| Initial freezing | 24.09 | 29.05 | 31.65 |
| Unfrozen configuration | 20.22 | 24.62 | 26.60 |

The selected compact path keeps the model's attention equation and stores softmax output in BF16. With the backbone unfrozen, gradient cosine similarity to stock was 0.994 versus 0.931 for fused attention on the comparison batch. Short trials measure throughput and numerical agreement, not final accuracy. The model starts from fresh Kinetics weights after benchmarking. Pilot and benchmark results are separate from the two rolling full-run files.
