# Datasets and licences

| dataset | used for | licence | status |
|---|---|---|---|
| KiTS23 (neheller/kits23; imaging from huggingface.co/datasets/neheller/KiTS-Challenge-Imaging) | training, validation, internal test, benign/malignant labels | data CC BY-NC-SA (non-commercial, share-alike); code MIT | subset acquired |
| RCC-AID v2 (zenodo.org/records/20719257) | external test only | annotations CC BY 4.0; images derived from TCIA under CC BY 3.0 | acquired by scripts/acquire_rccaid.py |
| KiTS19, KiTS21 | not used | see their repositories | their cases are contained in the KiTS23 training cohort, so they cannot serve as external validation |
| TCGA-KIRC/KIRP/KICH imaging (TCIA) | only through RCC-AID | verify on TCIA before other use | not downloaded directly |
| GDC whole-slide images | histopathology | verify on GDC before use | **not acquired** |

Because KiTS23 is non-commercial share-alike, the trained weights and Core ML packages are kept
out of version control and should be treated as non-commercial research artefacts.

KiTS23 commit used: see `kits23_commit.txt`. The per-annotator `instances/` folders and `.git`
were removed from the local clone to save disk.

Citation for KiTS: Heller et al., Medical Image Analysis (KiTS19 challenge) and the KiTS21 report
listed in the kits23 README.
