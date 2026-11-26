#!/usr/bin/env bash
# Downloads the real test video (OpenCV sample data) into data/vtest/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/vtest
curl -fL -o data/vtest/vtest.avi https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
echo "saved data/vtest/vtest.avi"
