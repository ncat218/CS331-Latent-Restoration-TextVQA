# Source audit

NB06 train_llm.py SHA256 78aadc4f465ce8c4c9e42564ab451d44c3f25da41cb83ca575bd93da9bf1d8ad matches NB06 fingerprint. The exact NB06 trainer source is SHA256 7216d71ade0be3420e736735a4c24ede5e693d2740f5e04f86b5857428fb9e54. NB06 no-PSU best checkpoint: step 300, SHA256 57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54.

Tuan LR4 source qlrg/data.py: SHA256 7948f7c5ea344f893b3f762fd033966f6b6d306bb8a77857159f1adba511e4d8. Runtime Pillow 11.3.0 matches its declared protocol. LR4 is generated from the same clean images and returned at the original size.

6,400 exposure seeds and 150 dev seeds map to TextOCR annotations. Train/dev/eval image sets are disjoint. Evaluation has 1,000 questions/images, 980 ROI and 20 full-image fallbacks; every bbox is in bounds.
