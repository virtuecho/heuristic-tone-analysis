"""Retrieve the pinned public files used by the IAC study and earlier proxy tasks."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

from benchmarks import attacks, iac, politeness


def sources(with_proxies=False):
    iac_base = (f"https://raw.githubusercontent.com/sl-m-lab/Internet-Argument-Corpus/{iac.REVISION}"
                "/v1/data/fourforum/annotations/mechanical_turk")
    for name, digest in iac.FILES.items():
        yield name, digest, f"{iac_base}/{name}"
    if not with_proxies:
        return
    for source, digest in politeness.ARCHIVES.items():
        stem = source + "-politeness-corpus"
        yield stem + ".zip", digest, f"https://zissou.infosci.cornell.edu/convokit/datasets/{stem}/{stem}.zip"
    for name, number in (("attack_annotated_comments.tsv", "7554634"), ("attack_annotations.tsv", "7554637")):
        yield name, attacks.FILES[name], f"https://ndownloader.figshare.com/files/{number}"


def fetch(directory, name, digest, url):
    path = directory / name
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Existing file does not match its pinned digest: {path}")
        return
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        download = Path(scratch) / name
        subprocess.run(["curl", "-fsSL", "--http1.1", "--proto", "=https", "--retry", "2",
                        "--connect-timeout", "20", "-o", str(download), url], check=True)
        if sha256(download.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected contents for {name}")
        download.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--with-proxies", action="store_true", help="Include old corpora for verification.")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(exist_ok=True, parents=True)
    for source in sources(args.with_proxies):
        try:
            fetch(directory, *source)
        except (subprocess.CalledProcessError, ValueError) as exc:
            parser.error(f"{exc}. Place a verified copy of {source[0]} in {directory} and retry.")
        print("Verified", source[0])
