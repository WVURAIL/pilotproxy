#!/bin/bash
# Run the Kotekan pipeline of pathfinder_baseband_gpu.yaml and trigger one dump, in a fresh work directory.
#   run.sh <kotekan binary> <bundle dir> <work dir>
# Run where Kotekan runs (here the kotekan-2404:pins container, --gpus all). The dump is asked for at DM 0 from
# fpga_seq_num 30 * 8192 + 3000 for 292969 samples (1.5 s, max_dump_samples), so it starts and ends inside a
# detector block. testDataGen stops Kotekan after 140 frames.
set -euo pipefail
kotekan=$1 bundle=$2 work=$3
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$work/bundle" "$work/out/voltage" "$work/out/dtv" "$work/out/baseband_raw"
cp "$here/pathfinder_baseband_gpu.yaml" "$work/"
cp "$bundle"/{detector_contract.json,pilot_profiles.json,sha256sums.txt,weights.bin,weights.manifest.json} "$work/bundle/"
cd "$work"
"$kotekan" -c pathfinder_baseband_gpu.yaml > kotekan.log 2>&1 &
pid=$!
python3 - <<'PY'
import json, time, urllib.request
FRAME0_NS, SEQ_NS = 1767225600000000000, 5120
start = 30 * 8192 + 3000
t = FRAME0_NS + start * SEQ_NS
request = dict(event_id=1, start_unix_seconds=t // 10**9, start_unix_nano=t % 10**9,
               duration_nano=292969 * SEQ_NS, dm=0.0, dm_error=0.0, file_path="out/baseband_raw")
for _ in range(300):
    try:
        reply = urllib.request.urlopen(urllib.request.Request(
            "http://127.0.0.1:12048/baseband", json.dumps(request).encode(),
            {"Content-Type": "application/json"}), timeout=2).read()
        if json.loads(reply):                 # empty until the readout has registered its frequencies
            print("dump request reply:", reply.decode())
            break
    except OSError:
        pass
    time.sleep(0.02)
else:
    raise SystemExit("the dump request was not accepted")
PY
wait $pid || true
ls -l out/baseband_raw/* out/dtv | head -20
