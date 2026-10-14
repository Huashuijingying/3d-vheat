#!/usr/bin/env python3
"""Citation integrity check for 3D-vHeat paper."""
import re

TEX = '/home/zxy/3dvheat-full/paper/manuscript.tex'
BIB = '/home/zxy/3dvheat-full/paper/references.bib'

with open(TEX) as f:
    tex = f.read()
with open(BIB) as f:
    bib = f.read()

# Extract all in-text citation keys
cite_pattern = re.compile(r'\\cite(?:t|p|alt)?\{([^}]+)\}')
in_text_keys = set()
for m in cite_pattern.finditer(tex):
    for key in m.group(1).split(','):
        in_text_keys.add(key.strip())

# Extract all bib entry keys
bib_pattern = re.compile(r'@\w+\{(\w+),')
bib_keys = set(bib_pattern.findall(bib))

print(f"In-text citations: {len(in_text_keys)}")
print(f"Bib entries: {len(bib_keys)}")

# Check 1: every in-text citation has a bib entry
missing_in_bib = in_text_keys - bib_keys
if missing_in_bib:
    print(f"\n❌ MISSING from .bib: {sorted(missing_in_bib)}")
else:
    print(f"\n✅ All in-text citations have bib entries")

# Check 2: every bib entry is cited in text
unused = bib_keys - in_text_keys
if unused:
    print(f"\n⚠️  NOT CITED in text: {sorted(unused)}")
else:
    print(f"\n✅ All bib entries are cited")

# Check 3: verify experimental numbers
checks = [
    ("92.10", "Best test accuracy"),
    ("91.40", "Baseline accuracy"),
    ("17.2M", "Parameters small config"),
    ("0.70", "DCTAugment gain"),
]
print("\n--- Number verification ---")
for num, desc in checks:
    count = tex.count(num)
    print(f"  {desc}: '{num}' found {count} times")

print("\n--- Structure check ---")
sections = re.findall(r'\\section\{([^}]+)\}', tex)
for s in sections:
    print(f"  Section: {s}")

# Count figures
fig_count = len(re.findall(r'\\includegraphics', tex))
print(f"\nFigures: {fig_count}")
print(f"Pages (est): ~{len(tex)//4000}")

print("\n✅ Integrity check complete")
