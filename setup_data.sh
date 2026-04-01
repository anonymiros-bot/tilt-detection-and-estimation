#!/usr/bin/env bash
# setup_data.sh - Downloads benchmark data and pre-tuned parameters

set -e

FILE_ID="1rVYhiVOzvNwJvnfJHwRbuJrUifHJma2F"
FILENAME="data_and_runs.tar.gz"

if [ -d "data" ] && [ -d "runs" ]; then
    echo "data/ and runs/ already exist. Skipping download."
    exit 0
fi

if ! command -v gdown &> /dev/null; then
    echo "Installing gdown..."
    pip install gdown
fi

echo "Downloading benchmark data..."
gdown "https://drive.google.com/uc?id=${FILE_ID}" -O "$FILENAME"

echo "Extracting..."
tar -xzf "$FILENAME"

echo "Cleaning up..."
rm "$FILENAME"

echo "Done! data/ and runs/ are ready."