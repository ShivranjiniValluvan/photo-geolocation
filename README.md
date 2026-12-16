# Photo Geolocation

Predicts where in the world a street photo was taken, using CLIP features and the OpenStreetView-5M dataset.

## Overview

The model takes one street-level photo and guesses its latitude and longitude. The error is measured in kilometres.

CLIP is used as a frozen feature extractor, so no large network is trained. Each photo becomes 512 numbers, the world is split into 500 cells, and a small linear layer picks the most likely cell. The final guess is an average of the most likely cells.

## Data

OpenStreetView-5M (Astruc et al., CVPR 2024, https://arxiv.org/abs/2404.18873), on Hugging Face as `osv5m/osv5m`, licensed CC BY-SA 4.0. It has about 4.9 million train photos and 210,122 test photos from 225 countries and territories.

The full dataset is 259 GB, so only a subset is used:

- 2 of the 98 train zips (100,000 photos, about 2% of the train set)
- 1 of the 5 test zips (50,000 photos)

Each zip was compared with the full metadata, and its country mix is about as close to the full set as a random sample's. The photos and the dataset CSV files are not in this repository. No photo is labelled Namibia in either file.

## Method

1. **Features.** Every photo goes through a frozen CLIP ViT-B/32 (OpenCLIP, LAION-2B weights) once, and the 512 numbers per photo are saved.
2. **Validation split.** 4,979 train photos are held out for validation. The split is by sequence (the drive a photo belongs to), not by photo. Photos from one drive look almost identical, so a random split would put near-copies on both sides. 416 photos from the second train zip were dropped because their drive was in the validation set. That leaves 94,605 photos for fitting.
3. **Cells.** The train coordinates are clustered into 500 cells with k-means on the globe (3D points, not raw degrees). Only the fit photos are used for the cells.
4. **Model.** A linear layer from the 512 numbers to the 500 cells, trained with cross-entropy (AdamW, 30 epochs). The epoch with the lowest validation loss is kept, because later epochs overfit.
5. **Guess.** Take the 5 most likely cells, keep the ones within 500 km of the best cell, and average their positions weighted by probability.

Two baselines are used for comparison: always guessing the most common cell, and nearest neighbour (the location of the most similar train photo in CLIP space).

## Results

Distances are in km. The oracle row is the best any model could reach with these cells: it picks the right cell every time and answers with the cell's centre. Geoscore is the metric from the paper, 5000 × exp(-distance / 1492.7), averaged over photos.

Validation (4,979 photos from the train set):

| model | mean km | median km | geoscore | country acc. |
|---|---|---|---|---|
| oracle (ceiling) | 78.9 | 61.4 | 4,751.4 | 92.3% |
| most common cell | 7,344.2 | 8,183.2 | 561.1 | 25.7% |
| nearest neighbour | 2,593.2 | 671.1 | 2,808.1 | 51.3% |
| linear head, best cell | 1,958.3 | 381.5 | 3,202.7 | 59.7% |
| linear head, weighted top-5 | 1,949.9 | 336.5 | 3,222.5 | 59.7% |
| MLP head, weighted top-5 | 1,858.5 | 307.7 | 3,277.8 | 60.6% |

Test (50,000 photos from the test set, one run, linear head with weighted top-5):

| model | mean km | median km | within 200 km | geoscore | country acc. |
|---|---|---|---|---|---|
| oracle (ceiling) | 276.9 | 187.4 | 53.1% | 4,216.9 | 78.7% |
| most common cell | 9,095.9 | 9,531.2 | 0.1% | 357.4 | 11.4% |
| nearest neighbour | 4,476.6 | 2,166.2 | 16.8% | 1,831.4 | 34.9% |
| linear head, weighted top-5 | 3,945.0 | 1,523.5 | 15.4% | 2,025.7 | 38.9% |

These numbers can't be compared directly with the paper's, because the training data here is far smaller and the test set is a 50,000-photo sample. The paper's own tables give its results.

## Findings

- The linear head beats both baselines on mean error, median error, geoscore and country accuracy, on validation and on test. Nearest neighbour is better at the most precise guesses (test: 4.9% within 25 km against 0.6%, and 16.8% within 200 km against 15.4%), because it returns exact coordinates and not a cell centre.
- Test is much worse than validation (3,945 km against 1,950 km mean error). Two likely reasons: the test set is spread more evenly over the world than train (the US is 24.9% of train photos but 11.4% of test photos), and the cell grid costs more on test (the oracle is 277 km on test and 79 km on validation).
- The model leans towards the US when it is unsure. 31.4% of the Argentina test photos and 25.2% of the Mexico test photos were labelled as the US.
- The overall numbers hide the weak countries. Country accuracy on test is 38.9% overall, but 16.3% when every country counts the same, and the mean error goes from 3,945 km to 4,623 km. 23 test countries have no photo in the training subset.
- India has 1,478 test photos. The country was right 42% of the time, with a mean error of 3,491 km and a median of 1,421 km, from only 970 training photos. The most common wrong answers were Pakistan (6.6%), Bangladesh (4.8%) and Thailand (4.6%).
- More training data kept helping. The mean validation error fell from 2,750 km with 5,000 photos to 1,956 km with all 94,605 (average of 3 seeds), and it was still going down.
- 200, 500 and 1,000 cells gave similar results. 500 was kept, chosen earlier with fewer photos. With all 94,605 photos, 1,000 cells looks about as good: better geoscore and country accuracy, slightly worse mean error.
- With all 94,605 photos, the MLP head (one hidden layer) beat the linear head on validation (1,866 against 1,958 km for the best-cell answer), but this is a single run. With fewer photos it did not help. The linear head is the one tested, because it was chosen before the test run. The MLP was not scored on the test set.

## Limitations

- About 2% of the training photos and one 50,000-photo test sample are used.
- The test result comes from one run with one seed.
- Each cell takes the country that appears most often in it, so cells that cross a border lose some country accuracy (the oracle's country accuracy is only 78.7% on test).
- Train, validation and test have different country mixes, so validation numbers look better than test numbers.

## Next steps

- Balance the training set by country, to reduce the US bias.
- Score the MLP on a test zip that has not been opened yet.
- Add more training zips, since the learning curve is still falling.

## Files

```
data_audit.ipynb               metadata checks, train vs test countries
clip_features.ipynb            CLIP features for 3 zips
models_and_experiments.ipynb   cells, baselines, models, experiments (validation)
test_and_error_analysis.ipynb  final test run, errors by country
src/geo.py                     helper functions (distance, geoscore, ...)
results/                       result tables as CSV
figures/                       charts from the notebooks
requirements.txt               libraries and versions
```

The notebooks run in the order above, and each one reads files saved by the one before it. They were run on Google Colab (`clip_features.ipynb` needs a GPU) and save their files to a Drive folder called `photo-geolocation`.

## Credits

- OpenStreetView-5M dataset and paper: Astruc et al., CVPR 2024. Official code: https://github.com/gastruc/osv5m
- CLIP (Radford et al.), loaded through the OpenCLIP library
