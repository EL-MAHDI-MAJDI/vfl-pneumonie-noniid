"""Telecharge le jeu de donnees depuis Hugging Face dans data/ (images + metadonnees, ~1 Go)."""
import os
import sys

try:
    from huggingface_hub import snapshot_download
except ImportError:
    sys.exit("Installe d'abord : pip install huggingface_hub")

REPO = "electricsheepafrica/Multimodal-Chest-X-ray-dataset-for-Normal-and-Bacterial-Pneumonia-in-Africans"
racine = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
cible = os.path.join(racine, "data")

snapshot_download(
    repo_id=REPO,
    repo_type="dataset",
    local_dir=cible,
    allow_patterns=["Xray-images/*", "Comprehensive_Metadata.csv"],
)
print("Termine. Contenu de", cible)
print(sorted(os.listdir(cible)))
