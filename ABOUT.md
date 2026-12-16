**Team:** Siwar Ben Mustapha. Master BDIA, Université Paris-Dauphine PSL. Course: Deep Learning for Image Analysis.

### The problem
500 training photos (100 per class), 5 classes, photos taken in very different places and already rotated, flipped and recoloured.
Many items are ambiguous (paper vs cardboard, glass vs plastic), so a small, noisy validation set can mislead.

### How we measured
A single 100-image validation split is noisy (one image = 1 point). We use **5-fold stratified cross-validation on the 500
training images**: every number below comes from 500 predictions on images the network never trained on.
All the experiments are listed at the bottom of this page, straight from the log file `runs/results.jsonl`.

### What we did
1. **Transfer learning, all layers free** (lecture 3). ImageNet weights, a new head (dropout + Linear), no frozen layer.
2. **Differential learning rates.** New head at 1e-3, old layers at a fraction of it. This was the most useful setting we found:
   EfficientNet-B0 went from 76.0% (old layers at 0.2x) to 78.6% (0.5x); at 1.0x it fell back to 76.8%.
   ResNet-18 prefers the opposite: 75.4% at 0.2x but only 73.4% at 0.5x. So **each architecture has its own value**
   (EfficientNet 0.5x, ResNet-18 0.2x). Our first submitted model (v1) used 0.5x for both and scored 81.0% on the live
   leaderboard; the final model (v2) uses the tuned values.
3. **Strong augmentation**, because 400 images per training are few: random crops, flips, *quarter-turns* (rubbish has no "up"),
   small rotations, colour jitter (the photos are recoloured), grayscale, blur, random erasing.
4. **CutMix / MixUp, label smoothing (0.1), AdamW with weight decay, 1 warm-up epoch then cosine decay**, mixed precision.
5. **Ensemble of 4 networks** (2 x EfficientNet-B0, 2 x ResNet-18, different seeds). Averaging the out-of-fold probabilities of EfficientNet-B0 and ResNet-18
   gave 78.2% (baseline settings, vs 76.0% for the best single network) and 79.6% with the better learning rate (vs 78.6%).
   The exact 4-network ensemble is trained on all the data, so it has no cross-validation score of its own.
6. **Test-time augmentation:** every image is seen in 8 views (4 quarter-turns x flip) and the probabilities are averaged.
7. **Final training on all 500 images** with the recipe fixed by cross-validation (20 epochs, no early stopping on a validation set).

### What did not help
MobileNetV3-small was the weakest architecture (72.0%) and is not in the final ensemble.
Larger images (320 px: 77.2% vs 78.6% at 256 px) and longer training (35 epochs: 78.6%, same as 20) gave nothing.

### The app
It tells you which **bin** to use, says **"not sure"** below 50% confidence instead of guessing, and shows a **Grad-CAM** heat map
of what the network looked at. Only the three allowed architectures, with their ImageNet weights, and only `data/train` are used.

### Reproduce
`python train.py` (final ensemble, `model.pt`), `python predict_test.py` (predictions), `streamlit run app.py`.
Experiments: `python train.py --cv --model efficientnet_b0 --mult 0.5 --tag my_run`.
