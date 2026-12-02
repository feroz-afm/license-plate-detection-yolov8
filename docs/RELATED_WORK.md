# Related Work

Automatic License Plate Recognition (ALPR) usually has three stages:
1. **Plate detection**, where this project fits
2. **Character segmentation**
3. **Character recognition (OCR)**

## Earlier work

| Work | Method | Data | Reported result | Relation to this project |
|---|---|---|---|---|
| Laroca et al., IJCNN 2018 | YOLO-based multi-stage ALPR (vehicle → plate → characters), fine-tuned CNNs per stage | UFPR-ALPR, 4,500 annotated images (introduced in the paper) | 78.33 % recognition rate at 35 FPS; commercial systems < 70 % | Shows YOLO is suitable for real-time plate detection; uses temporal redundancy across video frames |
| Silva & Jung, ECCV 2018 | WPOD-NET: detects plates and rectifies distorted / tilted plates | Unconstrained scenarios | Strong results on oblique plates | Plate rectification is a natural next step before OCR |
| Xu et al., ECCV 2018 | End-to-end detection + recognition (RPnet) | CCPD, 250k+ Chinese plate images | Large public benchmark | Example of the large-scale data this project does not have yet |
| Shomee & Sams, DICTA 2021 | YOLOv4 detection → ESRGAN super-resolution → YOLO recognition | Bangla LPDB-A | Multi-step Bangladeshi ALPR | Same task for Bangla plates (see my YOLOv9 Bangla project) |
| Moussaoui et al., Scientific Reports 2024 | YOLOv8 detection, then image processing and OCR | Own dataset | 99 % detection, 98 % character recognition | Same detector family; adds the OCR stage planned here |
| Amin et al., arXiv 2025 | YOLOv8 variants for plates and characters, x-axis character sequencing | Two datasets | YOLOv8n plates: precision 0.964, mAP50 0.918 | Shows even small YOLOv8 models work well; a reference for training metrics |
| Grounding DINO + YOLOv8, arXiv 2025 | YOLOv8 trained on pseudo-labels from Grounding DINO | UFPR-ALPR, CENPARMI | AP50:95 66.96 % (UFPR-ALPR), 79.67 % (CENPARMI) | Pseudo-labelling could grow this project's dataset faster than manual annotation |

## What this project adds
- A **fully custom pipeline**: dataset collection and annotation in Roboflow, then training, then video output. It is
  built step by step as a learning project.
- A **measurement of the output video** (coverage, confidence and plate size) when the training metrics are not
  available. It shows *where* the model is reliable and what to fix before adding OCR.

## Gap and next steps
- Most published systems report detection mAP on a held-out test set. This repo now includes `src/train.py` to
  produce those metrics in the next run.
- OCR, plate rectification and tracking (for temporal voting across frames, as in Laroca et al.) are the
  planned next stages.
