"""Offline checks for the notebook sources, original exports and replication files."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checked_file(record):
    file = (ROOT / record["file"]).resolve()
    require(ROOT in file.parents, "Invalid path")
    require(file.stat().st_size == record["bytes"], record["file"])
    with file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(digest == record["sha256"], record["file"])
    return file


def main():
    manifest = json.loads((ROOT / "kaggle/jobs.json").read_bytes())
    checked_file(manifest["original_release"])
    jobs = manifest["jobs"]
    require(set(jobs) == {"baseline", "frontier", "validation", "reliability", "ablation", "pilot"},
            "Job inventory changed")
    for name, record in jobs.items():
        nb = json.loads(checked_file(record["notebook"]).read_bytes())
        require(nb["nbformat"] == 4 and nb["cells"], "Notebook format")
        archive = checked_file(record["archive"])
        with zipfile.ZipFile(archive) as z:
            if name == "baseline":
                report = json.loads(z.read("report.json"))
                require(report["complete"] and report["trial"] == "Completed", name)
                require(all(s["exit"] == 0 for s in report["steps"].values()), name)
            else:
                require(all(s["exit"] == 0 for s in json.loads(z.read("batch.json"))), name)
                if name in {"pilot", "validation"}:
                    inventory = json.loads(z.read("checksums.json"))
                    require(set(inventory) == set(z.namelist()) - {"checksums.json"}, name)
                    for key, digest in inventory.items():
                        require(hashlib.sha256(z.read(key)).hexdigest() == digest, key)
                if name in {"reliability", "ablation", "frontier"}:
                    key = "v4_bellman.py"
                    require(z.read(key) == (ROOT / "kaggle/solvers" / key).read_bytes(), key)
                if name == "frontier":
                    key = "v4_fixed.py"
                    require(z.read(key) == (ROOT / "kaggle/solvers" / key).read_bytes(), key)
        print("Verified", name, flush=True)
    subprocess.run([sys.executable, str(ROOT / "replication/research/v5_verify.py")], check=True)


if __name__ == "__main__":
    main()

