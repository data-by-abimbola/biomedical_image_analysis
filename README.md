# Biomedical nuclei analysis

**A five-notebook portfolio pipeline that segments synthetic fluorescence microscopy nuclei, compares an Otsu baseline with a small U-Net, and asks a local vision-language model to narrate counts computed in code.**

## Problem

Each image needs a nucleus mask, an object count, and a short description that can be checked later. Ground-truth masks exist for every image, including clustered cases where nuclei touch and a single threshold merges them. The notebooks compare classical thresholding, a trained U-Net, and a local vision-language model (llama3.2-vision through Ollama). Python produces the measurements. The language model writes the narrative from those measurements.

## Data

Fully synthetic fluorescence microscopy nuclei, in the style of the 2018 Data Science Bowl, with a known mask for every image. `ensure_dataset()` in `src/biomedical_utils.py` clones [Nickolay-K/Assingnment-3-dataset](https://github.com/Nickolay-K/Assingnment-3-dataset) (the repository name is spelled that way) and unzips `nuclei_dataset.zip`.

The dataset README printed in `notebooks/01_task1_setup_eda.ipynb` reports 112 RGB images at 256 x 256 (80 train, 20 validation, 12 test), blurred and low-contrast copies in `test_corrupted/images`, binary masks, and four density regimes (sparse, normal, dense, clustered). Metadata object counts run from 5 to 85. `results/data/01_integrity_check.csv` records matching filenames in every split. Preprocessing (`results/data/01_preprocessing_log.json`) converts colour with `0.2989R + 0.5870G + 0.1140B` and stores 256 x 256 binary masks.

## Methods

Shared code is `src/biomedical_utils.py` (seed 42, Dice, IoU, Otsu, and the U-Net). Notebooks run in this order.

| Step | Notebook | What it does |
| --- | --- | --- |
| 1 | `notebooks/01_task1_setup_eda.ipynb` | Download, split checks, sample grid, intensity histogram |
| 2 | `notebooks/02_task1_vision_language_prompting.ipynb` | Naive prompt vs JSON-only prompt on llama3.2-vision (Ollama 0.24.0). Five repeats. Clean, blur, and low contrast on `test_000` |
| 3 | `notebooks/03_task2_classical_segmentation.ipynb` | Otsu, radius-1 opening and closing, drop objects under 8 pixels, connected components, region measurements. Dice and IoU on every split. Numbers-only prompt, no image attached |
| 4 | `notebooks/04_task3_u_net.ipynb` | 3-level U-Net (483,153 parameters), BCE plus Dice, Adam at `1e-3`, batch size 8, 15 epochs. Keep the best validation Dice checkpoint |
| 5 | `notebooks/05_task4_hybrid_pipeline.ipynb` | U-Net mask at probability 0.5, region summary, nearest training median density class, quality flags, LLM narrative from the numbers. Blur and low contrast on `test_000` and `test_004` |

Training density centres for step 5 (`results/data/05_density_centres.csv`): sparse 8, normal 27, clustered 45, dense 59.

## Key results

Numbers are taken from notebook outputs and `results/data/`. Those files are already saved, so the metrics can be read without rerunning Colab.

- **U-Net, 12 test images.** Notebook 04 prints mean Dice 0.994667 (std 0.000801) and mean IoU 0.989391 (std 0.001586). `results/data/04_unet_test_metrics.json` stores the same run as mean Dice 0.9946667665788583 and mean IoU 0.9893913824525625. Best validation checkpoint: Dice 0.9952, IoU 0.9904, epoch 13 of 15 (Tesla T4).
- **Otsu.** Notebook 03 prints test Dice 0.977601 and IoU 0.956208 (train Dice 0.979669, validation Dice 0.978271). Those means are stored at full precision in `results/data/03_otsu_split_summary.csv`. Printed mean Dice by density runs from 0.978295 (dense) to 0.980482 (sparse); see `results/data/03_otsu_density_summary.csv`. Mean count error on the test split is -13.083333 (found minus true). On the representative training image, Otsu found 26 components against a ground-truth count of 29.
- **Vision-language prompts** (`results/data/02_vlm_results.json`): 5 of 5 constrained runs returned valid JSON. Image quality was good in 4 runs and "uncertain" in run 5. Low contrast on `test_000` was marked uncertain. The blurred copy was still called "good".
- **Numbers-only reply** (`results/data/03_numbers_only_response.json`): validation status is `JSON parse failed: Expecting value: line 1 column 1 (char 0)`.
- **Hybrid test set** (`results/data/05_hybrid_pipeline_results.csv`): all 12 deterministic quality flags are `none`. The free-text comment is `analysis not perfect` on `test_002` only.
- **U-Net robustness** (`results/data/05_robustness_comparison.csv`), Dice against the clean prediction: blur is 0.6764 (`test_000`, 8 objects to 7) and 0.6729 (`test_004`, 43 objects to 9, density class clustered to sparse). Low contrast falls to 0.0455 and 0.3545, both flagged `foreground occupies most of the image`. Blur keeps quality flag `none`. Plots: `results/figures/04_robustness_test_000.png`, `results/figures/04_robustness_test_004.png`.

## Repository structure

```
notebooks/01_task1_setup_eda.ipynb
notebooks/02_task1_vision_language_prompting.ipynb
notebooks/03_task2_classical_segmentation.ipynb
notebooks/04_task3_u_net.ipynb
notebooks/05_task4_hybrid_pipeline.ipynb
src/biomedical_utils.py
report/report.pdf
requirements.txt
results/figures/     plots from the notebooks
results/data/        csv and json metrics
results/models/04_unet_nuclei_best.pth
```

Other figures: `results/figures/01_sample_grid.png`, `results/figures/01_intensity_histogram.png`, `results/figures/03_otsu_threshold.png`, `results/figures/03_morphology_cleanup.png`, `results/figures/03_connected_components.png`, `results/figures/03_otsu_dice_by_density.png`, `results/figures/04_training_curves.png`, `results/figures/04_qualitative_validation.png`. The written discussion is `report/report.pdf`.

## How to run

The notebooks target Google Colab. Run them from `01` to `05`. Later notebooks read files written by earlier ones. `requirements.txt` lists `numpy`, `pandas`, `matplotlib`, `scikit-image`, `torch`, `Pillow`, and `ollama`. Each notebook installs what it needs with `pip`.

1. Open the notebook in Colab. In the setup cell, `USE_DRIVE = True` mounts Google Drive and writes to `/content/drive/MyDrive/biomedical_image_project`. Copy `src/biomedical_utils.py` into that project's `src/` folder, or upload it when asked. Set `USE_DRIVE = False` to skip Drive and upload files again each session.
2. Run all cells from the top. `ensure_dataset()` clones the dataset repository into the runtime.
3. Notebooks 02, 03, and 05 install Ollama 0.24.0 and pull `llama3.2-vision` (notebook 02 records a 7.8 GB download).
4. Notebook 04 saves `unet_nuclei_best.pth`. Notebook 05 loads that filename and raises `FileNotFoundError` if it is missing. The weights in this repo are `results/models/04_unet_nuclei_best.pth`. Upload that file under the name `unet_nuclei_best.pth` if you skip retraining.
