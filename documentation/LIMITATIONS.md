# Limitations and what is not built

- Development uses 160 of the 489 labelled KiTS23 patients (112 train / 24 val / 24 test). The test
  set is a local hold-out, **not** the official challenge test set.
- Training volumes are resampled to 3.0 x 1.5 x 1.5 mm (z, y, x): very small lesions lose detail.
- 3D models use 48x96x96 patches and 24 base channels (memory limit of a shared 24 GB machine).
  Short schedules (6000 steps) and one seed each: small differences between models are not meaningful.
- Learning rate is 3e-4 with cosine decay (not the 1e-4 starting point suggested in the brief).
- 3D upsampling is a separable pair of 2D transposed convolutions (MPS has no ConvTranspose3d).
- **Not implemented:** official nnU-Net benchmark; histopathology (whole-slide) classification and
  viewer; subtype classifier; multimodal fusion (no matched CT+pathology patients prepared);
  longitudinal registration module; local language-model assistant; Grad-CAM-style attribution for
  the classifiers; trained image-quality classifier (the input gate is rule-based);
  deep ensembles; grouped cross-validation of the segmenters; CT window comparison.
- No clinical validation of any kind.
