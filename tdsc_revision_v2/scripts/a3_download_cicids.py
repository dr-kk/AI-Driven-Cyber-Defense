from huggingface_hub import HfApi, hf_hub_download
from pathlib import Path

repo = "c01dsnap/CIC-IDS2017"
out = Path("data/CICIDS2017")

api = HfApi()
info = api.dataset_info(repo)
revision = info.sha

files = api.list_repo_files(
    repo_id=repo,
    repo_type="dataset",
    revision=revision
)

csv_files = [
    f for f in files
    if f.lower().endswith(".csv")
]

print("Repository revision:", revision)
print("CSV files found:", len(csv_files))

for f in csv_files:
    print(f)

if not csv_files:
    raise RuntimeError("No CSV files found")

for f in csv_files:
    print("\nDownloading:", f)

    path = hf_hub_download(
        repo_id=repo,
        repo_type="dataset",
        filename=f,
        revision=revision,
        local_dir=str(out)
    )

    print("Saved:", path)

(out / "dataset_source.txt").write_text(
    f"Repository: {repo}\nRevision: {revision}\n",
    encoding="utf-8"
)

print("\nDATASET DOWNLOAD COMPLETE")

