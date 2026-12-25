#!/usr/bin/env python3
# Author: UnusMundusWave
"""Checks every compiled shader with spirv-val. check_shaders.py DIR : the .inc files written by the build (words of SPIR-V as C arrays)."""
import glob, os, re, shutil, struct, subprocess, sys, tempfile
sdk = os.environ.get('VULKAN_SDK', '')
val = shutil.which('spirv-val') or next((p for p in (os.path.join(sdk, 'Bin', 'spirv-val.exe'), os.path.join(sdk, 'bin', 'spirv-val')) if sdk and os.path.isfile(p)), None)
if not val: sys.exit('spirv-val not found: install spirv-tools, or set VULKAN_SDK')
files = sorted(glob.glob(sys.argv[1] + '/*.inc')); bad = 0
if not files: sys.exit(f'no shader in {sys.argv[1]}')
with tempfile.TemporaryDirectory(dir=sys.argv[1]) as d:
    out = os.path.relpath(os.path.join(d, 'shader.spv'))
    for f in files:
        words = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', open(f).read())]; open(out, 'wb').write(struct.pack(f'<{len(words)}I', *words))
        r = subprocess.run([val, '--target-env', 'vulkan1.3', '--scalar-block-layout', out], capture_output=True, text=True)
        if r.returncode: bad += 1; print(os.path.basename(f), (r.stdout + r.stderr).strip())
print(f'{len(files)} shaders checked, {bad} refused'); sys.exit(bad != 0)
