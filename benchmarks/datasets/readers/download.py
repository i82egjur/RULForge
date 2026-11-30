import requests
from tqdm import tqdm


GDRIVE_URL_BASE = "https://docs.google.com/uc?export=download"


class DatasetDownload:
    @staticmethod
    def download_file(url: str, save_path: str) -> None:
        """Download an archive to the provided path.

        Parameters
        ----------
        url : str
            URL of the dataset archive to download.
        save_path : str
            Filesystem path for the operation.
        """
        response = requests.get(url, stream=True)
        if not response.status_code == 200:
            raise RuntimeError(f"Download failed. Server returned {response.status_code}")
        DatasetDownload._write_content(response, save_path)

    @staticmethod
    def download_gdrive_file(file_id: str, save_path: str) -> None:
        """Download a file by Google Drive identifier.

        Parameters
        ----------
        file_id : str
            Google Drive file identifier.
        save_path : str
            Filesystem path for the operation.
        """
        session = requests.Session()
        response = session.get(GDRIVE_URL_BASE, params={"id": file_id}, stream=True)
        if response.text.startswith("<!DOCTYPE html>"):
            params = {"id": file_id, "confirm": "t"}
            response = session.post(GDRIVE_URL_BASE, params=params, stream=True)
        if response.status_code == 429:
            raise RuntimeError(
                "Download failed. Server returned 429. "
                "This is usually caused by too many requests. "
                "Please try again later."
            )
        elif not response.status_code == 200:
            raise RuntimeError(f"Download failed. Server returned {response.status_code}")
        DatasetDownload._write_content(response, save_path)

    @staticmethod
    def _write_content(response: requests.Response, save_path: str) -> None:
        content_len = int(response.headers["Content-Length"])
        with open(save_path, mode="wb") as f:
            pbar = tqdm(unit="B", unit_scale=True, unit_divisor=1024, total=content_len)
            pbar.clear()
            for chunk in response.iter_content(chunk_size=32768):
                if chunk:
                    pbar.update(len(chunk))
                    f.write(chunk)
                    f.flush()
            pbar.close()


download_file = DatasetDownload.download_file
download_gdrive_file = DatasetDownload.download_gdrive_file
