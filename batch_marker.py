from __future__ import annotations

import subprocess
import sys
from pathlib import Path

def main():

    in_dir = Path("raw_docs").resolve()
    out_dir = Path("marker_out").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(p for p in in_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {in_dir}", file=sys.stderr)
        sys.exit(1)

    for pdf in pdfs:
        print(f"-> Processing {pdf.name}")
        cmd = [
            "marker_single",
            str(pdf),
            "--output_dir", str(out_dir),
            "--output_format", "json",
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            print(f"   ! marker_single failed on {pdf.name} (exit {res.returncode})", file=sys.stderr)
        else:
            print(f"   ✓ done")

if __name__ == "__main__":
    main()