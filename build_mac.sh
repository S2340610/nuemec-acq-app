#!/bin/zsh
# Build "Nuemec Acquisition.app" (macOS). Run from this folder: ./build_mac.sh
# Output: dist/Nuemec Acquisition.app and dist/NuemecAcquisition-macOS.zip
# libusb (for the UM232H) comes from Homebrew: brew install libusb
set -e
cd "${0:A:h}"
[[ -d .venv ]] || { python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pyinstaller; }
.venv/bin/pyinstaller --noconfirm --clean --windowed --name "Nuemec Acquisition" \
  --osx-bundle-identifier uk.ac.cam.nuemec.acquisition \
  --add-binary "$(realpath /opt/homebrew/lib/libusb-1.0.0.dylib):." \
  --hidden-import usb.backend.libusb1 --collect-submodules pyftdi \
  --exclude-module tkinter --exclude-module matplotlib run.py
cd dist && rm -f NuemecAcquisition-macOS.zip && ditto -c -k --keepParent "Nuemec Acquisition.app" NuemecAcquisition-macOS.zip
echo "built dist/Nuemec Acquisition.app and dist/NuemecAcquisition-macOS.zip"
