---
license: other
language:
- en
task_categories:
- image-classification
multilinguality: monolingual
size_categories:
- 1K<n<10K
tags:
- "africa"
- "electric-sheep-africa"
- "open-data"
- "metadata-backed"
- "health"
- "imagefolder"
- "image"
- "biology"
- "xray"
- "bacteria"
- "pneumonia"
- "ehr"
pretty_name: "Multimodal Chest X ray dataset for Normal and Bacterial Pneumonia in Africans | Africa (Electric Sheep Africa metadata inventory)"
---

# Multimodal Chest X ray dataset for Normal and Bacterial Pneumonia in Africans | Africa (Electric Sheep Africa metadata inventory)

**Size category:** `1K<n<10K` - **Formats:** `imagefolder` - **Sector:** health - *Engineered by [Electric Sheep Africa](https://huggingface.co/electricsheepafrica)*

![size](https://img.shields.io/badge/size-1K%3Cn%3C10K-blue)
![sector](https://img.shields.io/badge/sector-health-green)
![downloads](https://img.shields.io/badge/HF_downloads-309-orange)
![license](https://img.shields.io/badge/license-other-lightgrey)

## TL;DR

This dataset is part of the Electric Sheep Africa catalog on Hugging Face. It is indexed for African data discovery with standardized metadata, loading guidance, provenance notes, and analyst-oriented context.

## What This Dataset Covers

Health datasets help researchers examine disease burden, service delivery, risk factors, outcomes, and public-health program performance.

Dataset context from the existing Hugging Face card: African Diseases Multimodal Dataset Dataset Description This is a synthetic multimodal dataset of chest X-ray images for Normal and Bacterial Pneumonia. It includes synthetic Electronic Health Records (EHR) to provide additional modalities for multimodal learning. Dataset Summary Total Samples: 4353 Labels: Normal (1576), Pnemonia (2777) Modality: Multimodal (Images, Text, Tabular) Source: Based on Coronahack Chest X-Ray Dataset, filtered to Normal and… See the full description on the dataset page: https://huggingface.co/datasets/electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans.

## Dataset Profile

| Field | Value |
|---|---|
| Hugging Face repo | [`electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans`](https://huggingface.co/datasets/electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans) |
| Sector | health |
| Topic tags | biology, xray, bacteria, pneumonia, ehr |
| Modalities | `image` |
| Formats | `imagefolder` |
| Size category | `1K<n<10K` |
| Countries | Africa-wide or source-defined African coverage |
| ISO3 coverage | `not declared` |
| Last modified on HF | `2025-08-31 15:36:59+00:00` |
| Inventory snapshot | `2026-07-16T16:00:34Z` |

## How To Read This Dataset

- Start from the repository files and the dataset viewer when available.
- Treat the README context as a fast orientation layer; confirm variable definitions and units in the data files before modeling.
- Use explicit country columns when present. When geography is only implied by the title or source metadata, document that assumption in downstream analysis.
- Preserve missing values until you have a defensible imputation rule.

## Usage

```python
from datasets import load_dataset

ds = load_dataset("electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans")
print(ds)

split_name = next(iter(ds))
table = ds[split_name]
print(table.features)
print(table[:3])
```

### Convert To Pandas When Tabular

```python
from datasets import Dataset

first_split = ds[next(iter(ds))]
if isinstance(first_split, Dataset):
    df = first_split.to_pandas()
    print(df.head())
```

## Data Quality Notes

- This card was standardized from the Electric Sheep Africa Hugging Face metadata inventory.
- Exact schema, row counts, and source files should be inspected in the repository data files.
- Metadata gaps from the inventory: country, upstream_publisher, license.
- Do not infer policy meaning from labels alone; confirm definitions, units, and methods in the source material.

## Source And Provenance

- **Source context:** Electric Sheep Africa metadata inventory
- **Publisher/source attribution:** Public dataset metadata
- **License:** Source-specific or other license
- **Hugging Face URL:** [https://huggingface.co/datasets/electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans](https://huggingface.co/datasets/electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans)
- **Inventory retrieved at:** `2026-07-16T16:00:34Z`

## Suggested Analyses

- Inspect schema and missingness before modeling.
- Profile variables by geography, time, and subgroup columns where present.
- Join with other Electric Sheep Africa datasets using explicit country, year, and indicator fields when available.
- Build reproducible notebooks that cite both the original source context and the Electric Sheep Africa Hugging Face repo.

## Citation

```bibtex
@misc{electric_sheep_africa_multimodal_chest_x_ray_dataset_for_normal_and_bacterial_pneumonia_in_africans_2026,
  title        = {Multimodal Chest X ray dataset for Normal and Bacterial Pneumonia in Africans | Africa (Electric Sheep Africa metadata inventory)},
  author       = {Public dataset metadata},
  year         = {2026},
  url          = {https://huggingface.co/datasets/electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans},
  publisher    = {Hugging Face Datasets, engineered by Electric Sheep Africa},
  howpublished = {\url{https://huggingface.co/datasets/electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans}}
}
```

## License

Released under Source-specific or other license.

Original source rights remain with the original publisher or data provider. Electric Sheep Africa engineering standardizes discovery metadata, documentation, and usage guidance for analysis on Hugging Face.

## About Electric Sheep Africa

Electric Sheep Africa publishes ML-ready African public datasets on Hugging Face.

---

Provenance: metadata-backed README standardized 2026-08-12 by the Electric Sheep Africa README system. Inventory source: `catalog/esa_metadata_inventory/master_metadata.jsonl`.
