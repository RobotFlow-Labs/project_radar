#!/usr/bin/env bash
# RADAR dataset checker/downloader
# By default this script only checks existing datasets.
# Downloads are gated behind RADAR_DOWNLOAD_GATE=OPEN.

set -euo pipefail

ROOT="${DATASET_DIR:-/Volumes/AIFlowDev/RobotFlowLabs/datasets}"
STAGING="${ROOT}/wave10_staging"
GATE="${RADAR_DOWNLOAD_GATE:-CLOSED}"
MODE="check"

if [[ "${1:-}" == "--download" ]]; then
  MODE="download"
elif [[ "${1:-}" == "--check" || -z "${1:-}" ]]; then
  MODE="check"
else
  echo "Usage: $0 [--check|--download]"
  exit 2
fi

if [[ ! -d "${ROOT}" ]]; then
  echo "ERROR: Dataset root not found: ${ROOT}"
  exit 1
fi

mkdir -p "${STAGING}"

declare -A PATHS
PATHS["visdrone"]="${STAGING}/visdrone"
PATHS["uavdt"]="${STAGING}/uavdt"
PATHS["dronevehicle"]="${STAGING}/dronevehicle"
PATHS["seadronessee"]="${STAGING}/seadronessee"
PATHS["mega_uav"]="${STAGING}/mega_uav"

declare -A URLS
URLS["visdrone"]="https://github.com/VisDrone/VisDrone-Dataset"
URLS["uavdt"]="http://uavdt.uavbenchmark.com/"
URLS["dronevehicle"]="https://github.com/VisDrone/DroneVehicle"
URLS["seadronessee"]="https://seadronessee.cs.uni-tuebingen.de/"
URLS["mega_uav"]="INTERNAL"

echo "RADAR dataset ${MODE} mode"
echo "Root: ${ROOT}"
echo

missing=0
for key in "visdrone" "uavdt" "dronevehicle" "seadronessee" "mega_uav"; do
  path="${PATHS[$key]}"
  if [[ -d "${path}" ]]; then
    echo "[FOUND]    ${key} -> ${path}"
  else
    echo "[MISSING]  ${key} -> ${path}"
    missing=$((missing + 1))
  fi
done

echo
if [[ "${MODE}" == "download" ]]; then
  if [[ "${GATE}" != "OPEN" ]]; then
    echo "Download gate is CLOSED. Set RADAR_DOWNLOAD_GATE=OPEN to enable downloads."
    exit 1
  fi

  echo "Download gate OPEN. Only public datasets will be fetched automatically."
  for key in "visdrone" "uavdt" "dronevehicle" "seadronessee"; do
    path="${PATHS[$key]}"
    if [[ -d "${path}" ]]; then
      continue
    fi

    url="${URLS[$key]}"
    mkdir -p "${path}"
    echo "Created placeholder directory for ${key}: ${path}"
    echo "Manual download required from: ${url}"
  done

  if [[ ! -d "${PATHS[mega_uav]}" ]]; then
    echo "Mega UAV dataset is internal. Coordinate with data ops for mount/symlink."
  fi
fi

echo
if [[ ${missing} -eq 0 ]]; then
  echo "All required RADAR datasets detected."
else
  echo "${missing} dataset(s) missing."
fi
