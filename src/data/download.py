#importing os handling
import os

#importing tar extraction
import tarfile

#importing path handling
from pathlib import Path

#importing requests
import requests

#importing progress bar
from tqdm import tqdm


#setting urls
URL_PREFIX = "https://vitro-testing.com/wp-content/uploads/2022/12"

#setting files needed for v0.1
FILES_TO_DOWNLOAD = [
    "cropandweed_annotations",
    "cropandweed_images1of4",
]


#downloading file with progress
def download_file(url: str, output_path: Path):
    #skipping existing files
    if output_path.exists():
        print(f"already exists, skipping: {output_path}")
        return

    #starting request
    response = requests.get(url, stream=True)
    response.raise_for_status()

    #getting total size
    total = int(response.headers.get("content-length", 0))

    #downloading chunks
    with output_path.open("wb") as file:
        with tqdm(total=total, unit="B", unit_scale=True, desc=output_path.name) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    bar.update(len(chunk))


#extracting tar archive
def extract_tar(archive_path: Path, output_dir: Path):
    #printing status
    print(f"extracting: {archive_path}")

    #extracting archive
    with tarfile.open(archive_path, "r") as archive:
        archive.extractall(output_dir)


#main function
def main():
    #setting data root
    data_root = Path("data/raw/cropandweed")

    #setting archive directory
    archive_dir = data_root / "archives"

    #creating directories
    archive_dir.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)

    #looping over needed files
    for name in FILES_TO_DOWNLOAD:
        #setting url
        url = f"{URL_PREFIX}/{name}.tar"

        #setting archive path
        archive_path = archive_dir / f"{name}.tar"

        #downloading archive
        download_file(url, archive_path)

        #extracting archive
        extract_tar(archive_path, data_root)

    #printing done
    print("CropAndWeed v0.1 subset downloaded and extracted.")


#if running directly
if __name__ == "__main__":
    main()