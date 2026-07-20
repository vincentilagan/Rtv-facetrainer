# RTV-FaceTraining

Standalone harvesting and `.rtv` character-training application from Rich Talent Vision.

This repository contains the **trainer only**. It does not include harvested faces, videos, trained identities, test renders, or the RTV face-swap application.

## Current material trainer

- Lighting-neutral identity albedo: scene light is not baked into the character.
- Real skin detail, beard, freckles, pores, and age bump cues.
- Reference iris colour with target eyelid geometry.
- Eighteen-view pose/expression bank using yaw, mouth opening, and eye openness.
- Profile-aware far-eye visibility.
- Visible preprocessing progress before epoch 0.
- Raw aligned harvest mode avoids the old rectangular forehead colour patch.

## Windows installation

1. Download or clone this repository.
2. Double-click `Install-RTV-FaceTraining-Windows.bat`.
3. After installation, use `RTV-FaceTraining.bat` to launch the app.

The installer creates a local `.venv`, installs the requirements, downloads the required MediaPipe face-landmarker model, selects CUDA PyTorch when an NVIDIA GPU is detected, validates the Python files, and starts the trainer. The modern glass interface uses PyQt6 and does not require Tkinter.

### Stop and export safely

During character training, **Stop & Export .rtv** finishes the current batch and writes the model through an atomic temporary file. The existing valid `.rtv` is never overwritten by a partial save. The exported metadata records the completed steps and that training stopped early.

## Linux and BSD

Open `INSTALL-LINUX-BSD.txt` and copy the command block for your operating system.

## Workflow

1. Open the **HARVEST** tab and select a folder containing source `.mp4` videos.
2. Enter a clear character name and choose an empty output folder.
3. Keep **Lighting-neutral material trainer** enabled.
4. Harvest at the resolution you intend to train, normally 512 or 768.
5. Inspect the harvested character before training. Reject contaminated, blurred, or incorrect identities.
6. Open **TRAIN**, select the character, choose GPU/CPU, batch, and full epochs.
7. Start with 5 epochs for validation. Typical production runs are 20–40 epochs; 80 is an extended final run.
8. The exported `<CharacterName>.rtv` is written to the selected models folder.

One full epoch means one complete pass over every harvested crop. At 3,532 crops and actual batch 4, one epoch is approximately 883 optimizer steps.

## Folder safety

`data/`, `models/`, `.rtv`, `.npz`, videos, and images are ignored by Git. Do not publish identity datasets or trained character files without the subject's permission.

## Optional multiple-person separation

The basic trainer does not require dlib. To enable automatic separation of mixed harvested people:

```bash
python -m pip install dlib face-recognition-models
```

## Credits

RTV-FaceTraining  
Author: Vincent Ilagan  
Rich Talent Vision / RTV Software Development

See `THIRD-PARTY-NOTICES.txt` for dependency notices.
