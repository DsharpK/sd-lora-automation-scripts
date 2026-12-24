# Stable Diffusion LoRA Training Automation Scripts and Work Logs

[한국어 ReadMe](README.ko.md)

> Personal tooling around kohya_ss for preparing and running SDXL LoRA training (a caption-editing and training UI, a chained-training watcher), plus two work logs from the training and generation experiments.

## What and why

This repository is the result of repeatedly training SDXL style LoRAs and generating images with ComfyUI on a single personal PC (RTX 3080 Ti, VRAM 12GB), and replacing the steps that used to be done by hand with scripts, one at a time.

This public copy contains only the training-side tools (`training/`) and two work logs (`docs/`). The batch generation scripts, the comparison experiment scripts, the tag extraction tool and the workflow files made in the same work are kept private for personal research use.

It is not a single finished program. What this repository is meant to show is the process rather than how finished the code is.

- Define the problem. (Example: hand rendering quality)
- Change only one condition and compare with the same seed.
- Keep a record of the result and the judgment, and change direction if there is no effect.

The code was written by Claude Code. The division of roles is described in [Development process](#development-process--how-it-was-built-with-claude-code).

## Structure

### training/ - Preparing and running LoRA training

| File | What it does |
|---|---|
| `lora_trainer_ui.py` | A Gradio web UI. It handles the following on one screen: selecting the training type (art style / character), presets and advanced settings, folder scan (showing thumbnails and existing captions), per-image metadata editing and saving caption files, generating the dataset TOML and the training batch file, running kohya_ss's `sdxl_train_network.py` and showing its log, and stopping and cleaning up the output files. |
| `run_lora_trainer_ui.bat` | A batch file for launching the UI above. |
| `auto_queue.py` | A watcher script that starts the next training run once the final file of the previous run appears and its size has not changed for 10 seconds. |
| `configs/example_style_config.toml` | An example kohya_ss dataset config. |

### docs/ - Work logs

| File | Contents |
|---|---|
| `docs/lora_training_guide.md` (Korean) | The 9-step training procedure, default parameters, actual time taken, tuning criteria. |
| `docs/hand_fix_log.md` (Korean) | The 4 approaches tried on the hand quality problem and their results, the final choice, and the side issues. |

## Workflow

```
Training image folder
   |  Automatic caption generation: the WD14 tagger script included in kohya_ss (outside this repository)
   v
training/lora_trainer_ui.py
   Folder scan -> per-image metadata editing -> save captions
   -> generate dataset TOML + training batch file -> run sdxl_train_network.py
   |
   |  (if consecutive training is needed) training/auto_queue.py detects that the previous run finished and starts the next run
   v
Copy the LoRA file to ComfyUI's loras folder
   v
Generate in ComfyUI; compare settings, base models and LoRA combinations with the same seed
   (the generation and comparison scripts are not in this public copy; the process and results are in docs/hand_fix_log.md)
```

## Usage

The prerequisites are as follows.

- Windows. The batch files and the path notation assume Windows.
- kohya_ss must be installed, and `uv run python sd-scripts/sdxl_train_network.py` must work in its folder.
- Prepare the base model (checkpoint) yourself.

Install locations are set with constants at the top of each script. There are no command-line arguments or config files. The places that originally held absolute paths on my personal PC have been replaced with `<WORK_DIR>`, so change them to your own paths.

| File | Constants to change |
|---|---|
| `training/lora_trainer_ui.py` | `KOHYA_DIR`, `CHECKPOINTS_DIR` |
| `training/auto_queue.py` | `OUTPUT_DIR`, `FINAL_FILE`, `KOHYA_DIR`, and the model and config paths in the training command |
| `training/configs/example_style_config.toml` | `image_dir` |
| `training/run_lora_trainer_ui.bat` | The folder after `cd /d` |

There is no requirements file. `lora_trainer_ui.py` uses gradio, toml, pandas and Pillow, and `auto_queue.py` uses the standard library only.

An example run:

```bat
:: Training UI (after copying it into the kohya_ss folder). Default port 7861. If it is in use, the next port is searched for up to 7900.
uv run python lora_trainer_ui.py
```

The training UI lists the folders that follow the `training_data/<dataset>/<subfolder>` structure. For a folder that is not in the list, enter its path directly.

## Development process — How it was built with Claude Code

I was the one who set the goals and the criteria for judgment, looked at the output, and chose the next direction. Claude Code wrote the code, ran the scripts, and wrote the work logs. I did not write the code in this repository myself. The two documents in `docs/` are records that Claude Code left right after the work, copied over for public release, and their original headers name Claude Code as the worker (claude-sonnet-4-6 and claude-opus-4-6, respectively).

The training guide contains a natural-language instruction to hand to Claude Code when starting the same work again. With one or two sentences along the lines of "train a style LoRA with the images in this folder, and when it is done, generate with these tags", everything from caption generation through image generation is run in sequence.

### Case. Hand rendering quality (2026-04-08 ~ 04-09)

This is what is recorded in `docs/hand_fix_log.md` (Korean). With the combination of the trained LoRA and the base model used at the time, errors in finger length, count, and shape kept appearing.

| Approach | Method | Recorded result |
|---|---|---|
| 1 | Find the area with a hand detection model and regenerate it partially (denoise 0.4) | Slight improvement, no fundamental fix |
| 2 | Depth map estimated from a hand mesh + Depth ControlNet | Worse than approach 1. The model was trained on photographic hand data, so the mesh is inaccurate on anime hands. Discarded |
| 3 | Adjust the partial regeneration parameters, A/B with the same seed | Almost no difference |
| 4 | Replace the base model, A/B with the same seed and prompt | Improvement in hand quality confirmed. Adopted |

On approach 2, the log left this lesson: "Before proposing a method, verify what it applies to (photographic or anime)."

Approach 4 created a new problem. The existing LoRA had been trained on the previous base model, so style reproduction dropped on the new model. The LoRA was therefore retrained on the new base model. The recorded figures are 93 training images, 20 epochs, about 4 hours 50 minutes, and a final loss of 0.0838.

Two side issues were recorded during this process.

- When ComfyUI and training were run at the same time, VRAM contention slowed 1 step from 1.78 seconds to 23 seconds. This was solved by closing ComfyUI and running only the training.
- When the base model is changed, the latent cache saved on disk has to be deleted.

After retraining, 8 images were generated to check, and the result is written as "improved over before, some problems such as thumb position remain".

The scripts used for the comparisons are not in this public copy. The log only records which script was used for which approach.

### Documenting the training procedure (2026-04-07)

`docs/lora_training_guide.md` (Korean) is a document that writes up a training run that was completed once, so that it can be repeated the same way next time. It contains the 9-step procedure, the default parameters (network_dim 32, alpha 16, AdamW8bit, learning rate 5e-5, cosine_with_restarts, 20 epochs), the time taken in an actual case (40 images, 20 epochs, about 4 hours 15 minutes), and the criteria for adjusting to the number of images and overfitting, and to a VRAM shortage. These defaults are the same as the values of the standard preset in `lora_trainer_ui.py`.

## Not in this repository

| What is missing | Reason |
|---|---|
| Batch generation scripts, comparison experiment scripts, the tag extraction tool, environment setup scripts, workflow JSON files | Kept private for personal research use. This includes the experiment scripts that `docs/hand_fix_log.md` names. |
| Training images and captions | They are images that cannot be redistributed. |
| Model files such as trained LoRAs and base models | The LoRAs are outputs derived from the images above and are several hundred MB per file. The base models and auxiliary models follow the licenses of their respective distributors. |
| Generated images | They are outputs made with the models above, so they are not uploaded for the same reason. |
| Names of the training subjects, character tags, prompt examples | They were removed when the two documents in `docs/` were copied over for public release. The procedures and figures are the same as the originals. |
| Training config files and training batch files dedicated to specific art styles | These files contain nothing but dataset paths and subject names. An example in the same format is in `training/configs/`. |
| Absolute paths on my personal PC | Replaced with the `<WORK_DIR>` placeholder. |
| ComfyUI, kohya_ss, custom nodes | They are other projects' code. This repository contains only the scripts that run on top of them. |
| Download logs, training logs | They contain only progress output and paths from my personal environment, so there is nothing to publish. |

## Limitations and known issues

- Paths and model file names are written as constants inside the scripts. To use them in another environment, the code has to be edited.
- There are no automated tests.
- `auto_queue.py` is not a general-purpose queue. It is a link between two jobs, with the file to watch and the next training command fixed in the code.
- `lora_trainer_ui.py`
  - The dataset TOML file is named after the parent folder of the image folder. Datasets that share the same parent folder overwrite each other's config file.
  - "파일 삭제" (Delete files) after stopping deletes the output files that start with the output name and the logs whose path contains the output name. Earlier outputs with an overlapping name can be deleted as well.
  - The per-image blocks are read by splitting on `---`, so if a caption body contains `---`, saving goes out of alignment.
- The hand problem has not been fully solved. The work log also says that some problems remain.
- Only Windows and a single-GPU environment were assumed.

## Work period

2026-04-03 ~ 2026-05-16, based on file modification times. The table lists only what is in this public copy.

| Date | What was done |
|---|---|
| 04-03 ~ 04-06 | Consecutive training script, dataset config |
| 04-07 | Writing the training guide |
| 04-08 ~ 04-09 | Hand quality experiments, base model replacement and LoRA retraining, writing the work log |
| 04-09 ~ 05-06 | Using and modifying the training UI (last modified 05-06) |
| 05-16 | Ran training with the training UI (the last use that can be confirmed from files) |
