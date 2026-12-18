# TORAL dataset

Street-view images of buildings from the December 2021 U.S. Midwest tornado outbreak, with
bounding boxes labeled by IN-CORE damage state (DS0 Undamaged to DS4 Complete).

The dataset is hosted on Hugging Face, where access for research use is granted on request:
<https://huggingface.co/datasets/crumeike/toral-datasets>. It is licensed under CC BY-NC-SA 4.0.
Once access is approved, download it into this folder:

```bash
huggingface-cli login
huggingface-cli download crumeike/toral-datasets --repo-type dataset --local-dir data/TORAL
```

The experiments use the split below (3,333 images, 8,890 boxes).

| Split | Images | Boxes | DS0 | DS1 | DS2 | DS3 | DS4 |
|-------|-------:|------:|----:|----:|----:|----:|----:|
| train | 2,333 | 6,184 | 1,271 | 1,816 | 1,455 | 708 | 934 |
| valid |   499 | 1,342 |   328 |   348 |   290 | 174 | 202 |
| test  |   501 | 1,364 |   288 |   402 |   324 | 163 | 187 |
| total | 3,333 | 8,890 | 1,887 | 2,566 | 2,069 | 1,045 | 1,323 |

Expected layout (YOLO format); `data/toral.yaml` points to it:

```
data/TORAL/
  train/images  train/labels
  valid/images  valid/labels
  test/images   test/labels
```

Label class indices: 0 = DS1-Slight, 1 = DS2-Moderate, 2 = DS3-Extensive, 3 = DS4-Complete,
4 = DS0-Undamaged. The ordinal losses map these to damage ranks with `toral/classes.py`.
