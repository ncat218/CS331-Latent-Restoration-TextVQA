#!/usr/bin/env bash
# Download the official SwinIR architecture file and SwinIR-M x4 classical weights into qlrg-restore2/assets.
# Run on the login node (needs internet). Records the upstream commit and SHA-256 of every file.
set -euo pipefail
R2=/datastore/dungmt/textvqa/Tuan/qlrg-restore2
A=$R2/assets/swinir
mkdir -p "$A"
cd "$A"
if [ ! -s UPSTREAM_COMMIT ]; then
  curl -sS --max-time 30 https://api.github.com/repos/JingyunLiang/SwinIR/commits/main \
    | python3 -c "import json,sys; print(json.load(sys.stdin)['sha'])" > UPSTREAM_COMMIT
fi
COMMIT=$(cat UPSTREAM_COMMIT)
echo "SwinIR upstream commit: $COMMIT"
[ -s network_swinir_upstream.py ] || curl -sSL --max-time 60 -o network_swinir_upstream.py \
  "https://raw.githubusercontent.com/JingyunLiang/SwinIR/$COMMIT/models/network_swinir.py"
[ -s 001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth ] || curl -sSL --max-time 600 -o 001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth \
  https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth
echo "--- imports in the upstream architecture file (audit)"
grep -n -E "^\s*(import|from) " network_swinir_upstream.py
# Replace only the timm import; everything else is the unmodified upstream file.
sed -E 's/^from timm\.models\.layers import .*$/from r2.timm_compat import DropPath, to_2tuple, trunc_normal_/' \
  network_swinir_upstream.py > "$R2/r2/swinir_arch.py"
grep -c "from r2.timm_compat import DropPath, to_2tuple, trunc_normal_" "$R2/r2/swinir_arch.py"
sha256sum network_swinir_upstream.py 001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth "$R2/r2/swinir_arch.py" | tee SHA256SUMS
ls -la "$A"
