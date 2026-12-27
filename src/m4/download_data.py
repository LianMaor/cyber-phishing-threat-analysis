"""Download the four source files from Zenodo and verify their published MD5 checksums."""
import hashlib
import urllib.request
from pathlib import Path

BASE = "https://zenodo.org/records/8339691/files/{}?download=1"
MD5 = {
    "Nazario.csv": "4022d055bb7cf8602f30f768f652e91e",
    "Nigerian_Fraud.csv": "65fd47ae7cb4ae762e4be42b11905d63",
    "SpamAssasin.csv": "d921e0b2333bfaa058bd38193e6b3fbd",
    "CEAS_08.csv": "1f0d59191eec892a709995d48cd8decb",
}
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in MD5.items():
        path = RAW_DIR / name
        if not (path.exists() and md5(path) == expected):
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(BASE.format(name), path)
        if md5(path) != expected:
            raise SystemExit(f"Checksum mismatch: {name}")
        print(f"OK {name}")


if __name__ == "__main__":
    main()
