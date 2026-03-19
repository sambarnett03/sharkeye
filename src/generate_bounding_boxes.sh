#!/usr/bin/env bash

# Check a command line argument has been given
if [ "$#" -ne 2 ]; then
  echo "Error: exactly two arguments are required." >&2
  echo "Usage: Enter the path of the input folder and output folder" >&2
  exit 1 
fi


# Activate venv and cd into correct folder
cd ../
source venv/bin/activate
cd sharktrack-1.5-edited

# Run sharktrack and save annotated images
python app.py --input $1 --output $2 --limit 10000 --peek

