"""Restore the byte-identical length-control model from the seed 42 archive."""
from pathlib import Path
import hashlib,shutil
src=Path("weights/distilbert_42/model.safetensors")
dst=Path("weights/distilbert_len64_42/model.safetensors")
def verify(p):
    with p.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!="cd40ebafb7b249f5c2d6f1911dbd0850c5d225d0be348db76ad67efc43d2198d":
            raise ValueError(f"Unexpected checkpoint {p}")
verify(src)
if not dst.exists():
    shutil.copyfile(src,dst)
verify(dst)
print("Verified",dst)
