# FASILA-Date-palm

Dataset and analysis code for **Fasila: Image-Based Classification of Date Palm Cultivars Using a Hybrid CNN–Transformer Model**, a Graduation Project 1 (DS491) at Taibah University, Madinah.

The project aims to identify date palm cultivars from images of young offshoots (fasila), before the palm bears fruit. This repository contains the pilot data collected from Madinah farms, the supporting survey and expert-agreement results, and the code used for the pilot analysis.

## Cultivars

- Ajwa
- Safawi
- Rothanah

## Repository structure

```
README.md
metadata.csv
palms.csv
pilot/
  Ajwa/
  Rothanah/
  Safawi/
analysis/
code/
docs/
  survey_summary.pdf
  kappa_results.pdf
```

- `pilot/`: pilot images, organized by cultivar (four photos per palm, 68 images in total).
- `palms.csv`: one row per palm (cultivar and palm-level information).
- `metadata.csv`: one row per image, linking each image to its palm and cultivar through its relative path.
- `analysis/`: outputs of the pilot analysis (feature statistics, plots, sample-size results).
- `code/`: the notebook used to run the pilot analysis.
- `docs/survey_summary.pdf`: summary of the public awareness survey (548 responses).
- `docs/kappa_results.pdf`: expert-agreement results (Fleiss' kappa) for the cultivar labels of 17 offshoots, rated by three experts.

## Image notes

Images are compressed to 960×1280 pixels to keep the repository size manageable. Cultivar labels were verified by experts (`expert_verified = True` for all samples).

## Reproducing the pilot analysis

1. Clone or download this repository.
2. Open the notebook in `code/` and run it from inside the `code/` folder, because it reads the data from the repository root (`DATA_DIR = '..'`).
3. Results are written to `analysis/`.

The pilot analysis gives a sample size of 5 offshoots per cultivar under a conservative estimate, and 6 with a 20% margin.

## Data collection and privacy

- Images were collected from three farms in Madinah with the farm owners' consent.
- Consent forms are not published in this repository.
- The survey data contains no names, contact details, or other personal identifiers.

## License

The dataset is released under **CC BY-NC 4.0**: you may share and adapt it with attribution, for non-commercial use only. https://creativecommons.org/licenses/by-nc/4.0/

## Citation

If you use this data, please cite:

> Fasila Team. *Fasila: Image-Based Classification of Date Palm Cultivars Using a Hybrid CNN–Transformer Model.* Graduation Project 1 report, Department of Data Science, Taibah University, 2026.

## Team

Taibah University, Data Science program.

- Remas Mohammed ALmohammdi
- Huda Emad Alturki
- Reema Bakr Alahmadi
- Razan Hashem Al-Juhani
- Fatimah Abdullah Alnakhli
- Jana Alaa Abdulrazaq
- Ebtihaj Mohammed Abdullsattar Abdullah
