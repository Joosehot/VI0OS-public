"""A FAT16 disk image for booting the VI0OS kernel in QEMU, and reading files back out of it.

QEMU can show a host folder as a FAT disk, but writes to that are unreliable (files
come back with wrong contents). The kernel writes its boot report to the boot disk,
so the tests boot from a real image instead:

    python tools/fatimg.py make  logs/boot.img  kernel.efi=EFI/BOOT/BOOTX64.EFI
    python tools/fatimg.py read  logs/boot.img  VO/REPORT.TXT  out.txt

Only what that needs: short (8.3) names when making; when reading, long-name entries
are skipped and the short name is matched.
"""
import struct
import sys

SECTOR, PER_CLUSTER, RESERVED, FATS, ROOT_ENTRIES = 512, 4, 1, 2, 512
TOTAL = 64 * 1024 * 1024 // SECTOR
FAT_SECTORS = 128
ROOT_SECTORS = ROOT_ENTRIES * 32 // SECTOR
DATA = RESERVED + FATS * FAT_SECTORS + ROOT_SECTORS
CLUSTER = SECTOR * PER_CLUSTER
DIRECTORY = 0x10


def short(name):
    """NAME.EXT as the eleven bytes of a directory entry."""
    base, _, ext = name.upper().partition(".")
    if not base or len(base) > 8 or len(ext) > 3:
        raise ValueError(f"{name!r} is not an 8.3 name")
    return base.ljust(8).encode("ascii") + ext.ljust(3).encode("ascii")


def entry(name, attributes, cluster, size):
    return struct.pack("<11sB10xHHHI", name, attributes, 0, 0x21, cluster, size)


def make(files):
    """The image holding `files`: {"DIR/NAME.EXT": bytes}."""
    fat = [0xFFF8, 0xFFFF]
    clusters = {}

    def store(data):
        """Puts data in new clusters; the first one's number (0 for nothing)."""
        count = -(-len(data) // CLUSTER)
        first = len(fat)
        for i in range(count):
            fat.append(first + i + 1 if i + 1 < count else 0xFFFF)
            clusters[first + i] = data[i * CLUSTER:(i + 1) * CLUSTER]
        return first if count else 0

    tree = {}
    for path, data in files.items():
        node = tree
        *folders, name = path.replace("\\", "/").split("/")
        for folder in folders:
            node = node.setdefault(folder, {})
        node[name] = data

    def directory(node, own, parent):
        """The entries of a directory; sub-directories are stored first, so their clusters are known."""
        out = b""
        if own is not None:
            out += entry(b".".ljust(11), DIRECTORY, own, 0) + entry(b"..".ljust(11), DIRECTORY, parent, 0)
        for name, item in node.items():
            if isinstance(item, dict):
                # A directory needs its own cluster number inside it: take it first, fill it after.
                at = store(bytes(CLUSTER))
                clusters[at] = directory(item, at, own or 0).ljust(CLUSTER, b"\0")
                if len(clusters[at]) > CLUSTER:
                    raise ValueError(f"too many entries in {name}")
                out += entry(short(name), DIRECTORY, at, 0)
            else:
                out += entry(short(name), 0x20, store(item), len(item))
        return out

    root = directory(tree, None, 0)
    if len(root) > ROOT_ENTRIES * 32 or DATA + (len(fat) - 2) * PER_CLUSTER > TOTAL:
        raise ValueError("the files do not fit in the image")

    boot = bytearray(SECTOR)
    boot[0:3] = b"\xEB\x3C\x90"
    boot[3:11] = b"VI0OS   "
    struct.pack_into("<HBHBHHBHHHII", boot, 11, SECTOR, PER_CLUSTER, RESERVED, FATS, ROOT_ENTRIES, 0, 0xF8, FAT_SECTORS, 63, 255, 0, TOTAL)
    struct.pack_into("<BBBI11s8s", boot, 36, 0x80, 0, 0x29, 0x56493030, b"VI0OS BOOT ", b"FAT16   ")
    boot[510:512] = b"\x55\xAA"

    image = bytearray(TOTAL * SECTOR)
    image[0:SECTOR] = boot
    table = struct.pack(f"<{len(fat)}H", *fat)
    for copy in range(FATS):
        at = (RESERVED + copy * FAT_SECTORS) * SECTOR
        image[at:at + len(table)] = table
    at = (RESERVED + FATS * FAT_SECTORS) * SECTOR
    image[at:at + len(root)] = root
    for number, data in clusters.items():
        at = (DATA + (number - 2) * PER_CLUSTER) * SECTOR
        image[at:at + len(data)] = data
    return bytes(image)


def read(image, path):
    """The bytes of a file in a FAT16 image, or None when it is not there."""
    sector, per_cluster, reserved, fats, root_entries = struct.unpack_from("<HBHBH", image, 11)
    fat_sectors = struct.unpack_from("<H", image, 22)[0]
    root_at = (reserved + fats * fat_sectors) * sector
    data_at = root_at + root_entries * 32

    def chain(first):
        out, at = b"", first
        while 2 <= at < 0xFFF0:
            start = data_at + (at - 2) * per_cluster * sector
            out += image[start:start + per_cluster * sector]
            at = struct.unpack_from("<H", image, reserved * sector + 2 * at)[0]
        return out

    listing = image[root_at:data_at]
    parts = path.replace("\\", "/").split("/")
    for depth, part in enumerate(parts):
        want, found = short(part), None
        for at in range(0, len(listing), 32):
            name, attributes = listing[at:at + 11], listing[at + 11]
            if name[0] == 0:
                break
            if name[0] == 0xE5 or attributes == 0x0F:
                continue
            if name == want:
                found = (attributes, struct.unpack_from("<H", listing, at + 26)[0], struct.unpack_from("<I", listing, at + 28)[0])
                break
        if found is None:
            return None
        attributes, cluster, size = found
        if depth + 1 == len(parts):
            return None if attributes & DIRECTORY else chain(cluster)[:size]
        if not attributes & DIRECTORY:
            return None
        listing = chain(cluster)


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "make":
        files = {}
        for pair in sys.argv[3:]:
            source, _, inside = pair.partition("=")
            with open(source, "rb") as f:
                files[inside] = f.read()
        with open(sys.argv[2], "wb") as f:
            f.write(make(files))
    elif len(sys.argv) == 5 and sys.argv[1] == "read":
        with open(sys.argv[2], "rb") as f:
            data = read(f.read(), sys.argv[3])
        if data is None:
            sys.exit(f"{sys.argv[3]} is not in the image")
        with open(sys.argv[4], "wb") as f:
            f.write(data)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
