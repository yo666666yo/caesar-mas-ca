"""Authenticated, ordered deltas on a shared mount. Recovery key stays on the user's Mac."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import sys
import zipfile

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

DOMAIN = b"RoleMAS-Bailian-24-c63a836-v2"
WRAP = padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=DOMAIN)
FILES = {"pilot.json", "pilot.log", "diagnostics.json", "pilot_usage.json", "formal_usage.json", "baselines.log", "usage.json", "provenance.json", "verification.log", "events.log"}


def acceptable(name):
    p = PurePosixPath(name)
    return bool(name and not p.is_absolute() and ".." not in p.parts and str(p) == name
                and (name in FILES or (len(p.parts) > 1 and p.parts[0] in ("results", "websearch_cache")))
                and not re.search(r"\.(claim|tmp[^/]*)$", name))


def archive(root, names):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name in names:
            if not acceptable(name):
                raise ValueError("unsafe path")
            z.write(root / name, name)
    return buf.getvalue()


def extract(root, blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            if not acceptable(name):
                raise ValueError("invalid path in archive")
            dst = root / name
            dst.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
            if not dst.resolve().is_relative_to(root.resolve()):
                raise ValueError("bad target")
            temp = dst.with_name(dst.name + ".tmp_restore")
            temp.write_bytes(z.read(name))
            temp.replace(dst)


def put(path, data):
    tmp = path.with_name(path.name + ".writing-" + secrets.token_hex(5))
    tmp.write_bytes(data)
    if tmp.stat().st_size != len(data):
        raise OSError("short write")
    tmp.replace(path)
    if path.stat().st_size != len(data):
        raise OSError("incomplete snapshot")


class Journal:
    def __init__(self, root, store, key):
        self.root = Path(root)
        self.store = Path(store)
        self.store.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.cipher = AESGCM(key)
        self.seen = {}
        self.previous = bytes(32)
        self.number = 0

    @classmethod
    def for_job(cls, root, store, secret, pubfile):
        key = HKDF(hashes.SHA256(), length=32, salt=Path(store).name.encode(), info=DOMAIN).derive(secret.encode())
        instance = cls(root, store, key)
        public = serialization.load_pem_public_key(Path(pubfile).read_bytes())
        wrap = instance.store / "recovery.bin"
        if not wrap.exists():
            put(wrap, public.encrypt(key, WRAP))
        return instance

    def scan(self, include_cache=True):
        files = {}
        for name in FILES:
            p = self.root / name
            if p.is_file():
                files[name] = p.stat().st_mtime_ns, p.stat().st_size
        for folder in (["results", "websearch_cache"] if include_cache else ["results"]):
            for base, dirs, names in os.walk(self.root / folder):
                for name in names:
                    p = Path(base) / name
                    rel = str(p.relative_to(self.root))
                    if not acceptable(rel) or p.is_symlink() or (name.startswith("settings.") and name != "settings.json"):
                        continue
                    try:
                        st = p.stat()
                    except FileNotFoundError:
                        continue
                    files[rel] = st.st_mtime_ns, st.st_size
        return files

    def restore(self):
        names = sorted(p.name for p in self.store.glob("part-*.enc") if re.fullmatch("part-[0-9]{8}.enc", p.name))
        for n, name in enumerate(names):
            if name != f"part-{n:08d}.enc":
                raise RuntimeError("Missing archive segment")
            data = (self.store / name).read_bytes()
            body = self.cipher.decrypt(data[:12], data[12:], DOMAIN + self.previous + name.encode())
            extract(self.root, body)
            self.previous = hashlib.sha256(data).digest()
            self.number += 1
        self.seen = self.scan()
        print("RESTORED", self.number, "segments", len(self.seen), "files", flush=True)

    def save_chunk(self, items, files):
        name = f"part-{self.number:08d}.enc"
        blob = archive(self.root, items)
        nonce = secrets.token_bytes(12)
        data = nonce + self.cipher.encrypt(nonce, blob, DOMAIN + self.previous + name.encode())
        put(self.store / name, data)
        self.previous = hashlib.sha256(data).digest()
        self.number += 1
        self.seen.update({item: files[item] for item in items})

    def save(self, include_cache=True):
        files = self.scan(include_cache)
        # Completed result markers are committed after the other files.
        todo = sorted((k for k, v in files.items() if self.seen.get(k) != v),
                      key=lambda k: (k.endswith("/result.json"), k.startswith("websearch_cache/"), k))
        items, total = [], 0
        for name in todo:
            if items and total >= 32 << 20:
                self.save_chunk(items, files)
                items, total = [], 0
            items.append(name)
            total += files[name][1]
        if items:
            self.save_chunk(items, files)
        return len(todo)

    def final(self, success=True):
        names = [x for x in self.scan(False) if "/parts/" not in x]
        compressed = archive(self.root, sorted(names))
        nonce = secrets.token_bytes(12)
        packet = (self.store / "recovery.bin").read_bytes() + nonce + self.cipher.encrypt(nonce, compressed, DOMAIN + b"/results")
        put(self.store / ("results-v2.rma" if success else "partial-v2.rma"), packet)
        print("RESULTS-SEALED" if success else "PARTIAL-SEALED", len(packet), hashlib.sha256(packet).hexdigest(), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) != 4:
        sys.exit("python snapshots.py <private.pem> <results.rma or snapshot directory> <new private output>")
    keyfile, source, out = map(Path, sys.argv[1:])
    if keyfile.stat().st_mode & 0o077 or out.exists():
        sys.exit("Need a private recovery key file and a new output directory")
    key = serialization.load_pem_private_key(keyfile.read_bytes(), password=None)
    if source.is_dir():
        k = key.decrypt((source / "recovery.bin").read_bytes(), WRAP)
        Journal(out, source, k).restore()
    else:
        packet = source.read_bytes()
        n = key.key_size // 8
        k = key.decrypt(packet[:n], WRAP)
        blob = AESGCM(k).decrypt(packet[n:n+12], packet[n+12:], DOMAIN + b"/results")
        out.mkdir(mode=0o700, parents=True)
        extract(out, blob)
        print("Restored results in", out)
