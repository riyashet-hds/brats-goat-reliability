#!/bin/bash
# Download BraTS-GoAT from Synapse + unzip + convert to nnU-Net format, unattended.
# Runs on a normal compute node (no JupyterLab container), survives disconnects.
# Token is read from ~/.synapseConfig (chmod 600) so nothing is typed or logged.
# Submit:  cd /path/to/goat-project/code && sbatch download.slurm
#SBATCH --job-name=goat-download
#SBATCH --account=your-slurm-account
#SBATCH --qos=bbdefault
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/goat-project/logs/download-%j.out
#SBATCH --mail-type=END,FAIL

set -eo pipefail
module purge; module load bluebear    # BlueBEAR requires this before any other module load
ROOT="${GOAT_ROOT:?set GOAT_ROOT to your project root}"
source "$ROOT/code/nnunet_env.sh"     # module + venv (gives us synapseclient)

# 1) download + unzip (synapseclient reads ~/.synapseConfig automatically)
python - <<PY
import zipfile, synapseclient
root="$ROOT"
syn = synapseclient.login()
e = syn.get("syn60084146", downloadLocation=root+"/dl")
print("downloaded:", e.path, flush=True)
with zipfile.ZipFile(e.path) as z:
    z.extractall(root+"/data")
print("unzipped", flush=True)
PY

# 2) find the folder that directly holds the BraTS-GoAT-##### dirs (robust to nesting)
SRC=$(dirname "$(find "$ROOT/data" -maxdepth 3 -type d -name 'BraTS-GoAT-*' | head -1)")
echo "SRC=$SRC"

# 3) convert to nnU-Net format (plain labels, symlinked)
python "$ROOT/code/convert_goat_to_nnunet.py" --src "$SRC" --dst "$ROOT" --link

echo "download + convert done"
ls "$ROOT/nnUNet_raw/Dataset501_BraTSGoAT/imagesTr" | wc -l   # expect 5404 (1351 x 4)
