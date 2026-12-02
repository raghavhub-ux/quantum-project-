"""Collect project sources, historical references and audit evidence; verify the archive."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    roots = ("research", "docs", "output", "outputs", "archived_original_outputs")
    sources = [p for p in ROOT.iterdir() if p.is_file() and p.suffix in {".py", ".md", ".txt"}]
    formats = {".py", ".md", ".txt", ".log", ".json", ".csv", ".png", ".pdf", ".docx"}
    for name in roots:
        sources.extend(p for p in (ROOT/name).rglob("*")
                       if p.is_file() and p.suffix in formats and "__pycache__" not in p.parts
                       and not p.name.startswith("~$"))
    dest = ROOT/"QSVM_research_audit.zip"
    with TemporaryDirectory(dir=ROOT) as tmp:
        archived = Path(tmp)/dest.name
        manifest = {}
        with ZipFile(archived, "w", compression=ZIP_DEFLATED) as bundle:
            for p in sorted(sources):
                payload = p.read_bytes()
                key = p.relative_to(ROOT).as_posix()
                manifest[key] = sha256(payload).hexdigest()
                bundle.writestr(key, payload)
            bundle.writestr("SHA256SUMS.txt", "".join(f"{digest}  {key}\n" for key, digest in manifest.items()))
        with ZipFile(archived) as bundle:
            for key, expected in manifest.items():
                if sha256(bundle.read(key)).hexdigest() != expected:
                    raise ValueError(f"Archive verification failed for {key}")
        archived.replace(dest)
    print(f"{dest.name}: verified {len(manifest)} files, {dest.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
