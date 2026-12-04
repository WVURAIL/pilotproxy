# Running the DTV Detector

This guide is for the person who runs the digital television (DTV) detector on the CHORD Pathfinder, CHORD, or the CHIME upgrade after the author has left. It explains what the detector needs, where each number comes from, and the commands that produce them. The stage reference is `docs/sphinx/user/modules/pilotproxy.rst` in Kotekan, and masking the visibilities is covered by `docs/OPERATOR_HANDOFF.md` in PilotProxy. The fixed word is described in [FIXED_WORD.md](FIXED_WORD.md).


## What the detector needs

The detector tests for a small excess of power at a television pilot over nearby fine frequency bins. For each block of 41.9 ms, the ratio at the pilot is tested against the same ratio over a set of reference bins. The block is rejected when the excess passes a threshold. The inputs to this test are stored in a directory known as the runtime bundle.

| Bundle content | What sets it | How it is obtained |
|---|---|---|
| Weights | Receiver geometry and the pilot frequency | Computed, no data needed |
| Word of each channel | The residual power the BAO forecast tolerates on the channel, the coupling, the channelizer and the detector geometry | `pilot-proxy fixed-words`, no data needed |
| Control word | Given by the operator | `--control-word-q16` of `bind-fixed-words` |

Under fine decision v3 the bundle carries no search geometry. The detector takes the largest target over all 256 fine bins against the median reference of the 128 even bins, and publishes the pair `[n_peak, d_rho]`. Each consumer applies its own word to the pair and keeps a frame when `n_peak * 2^16 <= word * d_rho`. Each channel has its own word.

The word of each channel is fixed. It is computed from the instrument and the forecast only, never from measured frame powers or captures. It does not change when the interference level changes. Setting a word from data recorded on the telescope is future work. The word, its inputs and its derivation are in [FIXED_WORD.md](FIXED_WORD.md) and `src/pilot_proxy/fixed_word.py`.

Bundles of fine decisions v1 and v2 carry an anchor bin, a search half-width, reference bins and a rank. Kotekan still runs them, and the Pathfinder runs one. PilotProxy no longer writes their words. `bind-fixed-words` writes v3 bundles only.

In detect-only mode the detector records its decisions and the visibilities do not change.


## When the words change

The word stays fixed during a run. A threshold that followed the live data would rise with a stronger pilot and stop masking it, and the kept data would have no fixed definition.

The words are written again, and a new bundle is bound, when one of their inputs changes:

| Input | Changes when |
|---|---|
| Checked power limit and power scale (RFIsher table and limits) | The forecast changes |
| Coupling `f_c` and its 84% bound | A transmitter or the array layout changes |
| Second test inputs | The forecast, the coupling or the temporal rule changes |
| Pilot passband factor `r_c` and null level | The weights or the F-engine change |
| Shelf scale, summed inputs | The receiver or the input population changes |

A pilot that moves, or a new line in the reference bins, appears in `dtv_powers` and the fine powers. Neither changes the word. Read them against the spectrograms before a channel is kept in the mask.


## Step 1: Build the inputs

`tools/build_fixed_word_inputs.py` writes the inputs of the word table for CHIME into `projects/chime_atsc/fixed_word/`:

```bash
python tools/build_fixed_word_inputs.py --records <dissertation-proposal>/data/assembly \
  --out projects/chime_atsc/fixed_word
```

| File | Content |
|---|---|
| `coupling.json` | Coupling `f_c`, its 84% bound and the class of each channel |
| `second_test.json` | Growth per unit power `G` and the noise fractions of the second test |
| `power_limits.json` | Checked power limit of each channel |
| `pilot_passband.json` | Pilot passband factor `r_c` of the channelizer model |
| `null_level.json` | `mu0` of the deployed weights times the model ratio of the target to the reference noise gain |

Every input describes the instrument, the forecast or the coupling. None is measured from frame powers. The committed inputs are the ones of record, and the step is repeated only when an input changes.


## Step 2: Write the words

```bash
pilot-proxy fixed-words --inputs-dir projects/chime_atsc/fixed_word --summed-inputs 2048 --output words.json
```

`--summed-inputs` is the number of inputs the detector sums (2048 on CHIME). `--coupling-field coupling_upper_84` writes the words at the 84% upper bound of the coupling instead. The table gives each channel its Q16 word, its eta, the tolerated shelf and the test that set it (`binding_test`).

The table does not say whether a channel is useful at its word, that is how many frames it keeps and at what observing cost. That was read on the CHIME archive by a check that has since been removed. Its recorded result, at pilotproxy 63e2e27: 8 channels passed within a 10-year budget on the whole era, 6 (16, 19, 21, 23, 25 and 32) at the 84% coupling bound, and none on the last 12 months, because the faint DTV level rose. That drift is future work. The reviewer chooses the channels to bind from this record and the word table.


## Step 3: Export and bind

Export a bundle with only the channels to mask and the control:

```bash
pilot-proxy export-runtime-weight-bundle \
  --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
  --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
  --weight-coordinate-system post_nyquist_zone_normalization \
  --physical-channel 16 --physical-channel 19 --physical-channel 21 --physical-channel 23 \
  --physical-channel 25 --physical-channel 32 --physical-channel 37 --output-dir exported
```

Then bind the words:

```bash
pilot-proxy bind-fixed-words --bundle-dir exported --words words.json \
  --reviewer "<name>" --epoch "<label>" --control-word-q16 <u> --output-dir bound
```

Each bound channel gets its fixed word as `cfar_multiplier_q16`, the status `calibrated`, a `fixed_word` provenance record and `null_quantile: null`. It also gets the `mask_qualification` record that Kotekan's `DtvRfiMask` requires, holding the SHA-256 of the word table and the reviewer. The control gets the given word with the status `control`. It is recorded and masks only with Kotekan's `mask_control`. The command refuses a bundle that is not freshly exported, a channel with no word in the table, and an output directory that exists.

A channel that is not bound goes on Kotekan's `dtv_permanent_mask_freq_ids`. Kotekan refuses a bound channel that is still pending.

Check the bundle:

```bash
pilot-proxy validate-runtime-weight-bundle --bundle-dir bound
```

The validator also checks bundles that were qualified before calibration was removed. The Pathfinder keeps its existing qualified bundle, which can no longer be regenerated.


## Step 4: Deploy and run

Kotekan reads the bundle from a local path once, at startup, and checks every digest. There is no service to query, and none is needed. A bundle changes only at a restart, and a failed lookup at startup would stop the correlator along with the detector.

A bundle is added through a Kotekan pull request to the bundle directory of the telescope, `config/chime/dtv_bundles/` or `config/chord/dtv_bundles/`. Each bundle is an immutable directory named `<purpose>-<first 8 digits of the sha256 of sha256sums.txt>`. A new word table gets a new directory. `sha256sum bound/sha256sums.txt | cut -c1-8` gives the digits. `make install` copies the whole config tree, bundles included, to `<prefix>/etc/kotekan/`. With the default prefix a bundle is on the node at:

```bash
/usr/local/etc/kotekan/chord/dtv_bundles/<purpose>-<digest>/
```

The digests can be checked there before a restart:

```bash
sha256sum -c sha256sums.txt
```

With `CMAKE_INSTALL_PREFIX=/usr`, the configs go to `/etc/kotekan/` instead, and the bundle path must be changed to match: `dtv_runtime_bundle_dir` on CHIME, and on the Pathfinder the `set` line in `config/chord/dtv.j2` (with kotekan#1924, `dtv_runtime_bundle_dir`).

A new bundle runs detect-only first. The run checks the detector live: the binding, the time per block, and the masked fraction and spectrogram of each channel at its fixed word (see Checking a run). The mask is switched on in a later run, after the checks in `docs/OPERATOR_HANDOFF.md`.

### CHORD Pathfinder

No forecast applies to the Pathfinder. Its channels have no fixed word, and it keeps its existing qualified bundle.

`config/chord/pathfinder.j2` runs the detector unless it is rendered with `dtv_enabled: false`. That leaves the detector, the DTV mask and the recording out, and n2k then reads the SK mask. On `develop` (kotekan#1919) the bundle path is fixed by the `set` line in `config/chord/dtv.j2`, the installed `pathfinder-commissioning-e2e90219`. A new bundle is named in that line by a Kotekan pull request. With kotekan#1924, `dtv_runtime_bundle_dir` is a render variable of `pathfinder.j2` with that path as its default. `config/chord/telescope.j2` reads two variables for both `pathfinder.j2` and `config/chord/recv.j2`. Render both with the same values:

```yaml
dtv_enabled: true
dtv_calibration_mode: true
```

Without `dtv_calibration_mode` only the mask is sent, and with kotekan#1924 `dtv_stat` as well (port 11041), in every mode. With it, the powers, fine support and fine powers are sent too. On `develop` the control is decided and recorded like a pilot, and never masked. With kotekan#1924, rendering `pathfinder.j2` with `dtv_mask_control: true` masks it like a pilot, in the detector and in `DtvRfiMask`, for any bundle version.

There is no `dtv_apply_mask` or `dtv_write_enabled` variable on the Pathfinder. The mask and recording switches start off at every start, and either is changed over REST until the next restart:

```bash
at=$(( ($(date +%s) + 20) * 1000000000 ))
curl -X POST -H 'Content-Type: application/json' -d "{\"enabled\": true, \"valid_at_time_ns\": $at}" <node>:12048/dtv_mask_enabled
```

```bash
curl -X POST -H 'Content-Type: application/json' -d '{"enabled": true}' <node>:12048/dtv_write_enabled
```

A POST sent before the stages start has no effect. Post a `valid_at_time_ns` a few seconds ahead, as above, and every node switches at the same frame. `tools/pathfinder_dtv_switch.py` does this for a list of nodes (`--lead`, 20 s by default). A mask change applies from the first frame starting at or after that time, in `DtvRfiMask` and in the `frac_dtv_mask_enabled` that `N2Accumulate` records. With kotekan#1927 both round a posted 0, or a time already passed, up to the next whole 5 s. An earlier build applies it at each stage's next frame. `N2Accumulate`, downstream, then records the switch up to about a second before the data change.

On the live Pathfinder, the site control system choco stores both switches and pushes its values back to the nodes. A POST sent straight to a node can be undone. There, switch them from the choco host, for every X-engine (`cx`) or one node (`cx/cx47`):

```bash
at=$(( ($(date +%s) + 20) * 1000000000 ))
choco set cx dtv_mask_enabled "{\"enabled\": true, \"valid_at_time_ns\": $at}"
choco set cx dtv_write_enabled '{"enabled": true}'
```

`tools/pathfinder_mask_schedule.sh` switches the mask through choco in this way, on a schedule.

The recv node writes the products under `/mnt/cs00/data/dtv/acq_<start time>/`, with a new directory for each recv start, and one file for each half and window of about 43 s. The `coarse_freq` and `fpga_seq_num` attributes identify the half and the window, and `fpga_seq_time_nsec` gives the window's time. The tools order the files by that time. A recording split by restarts, even one that resets `fpga_seq_num`, keeps its order. A block missing from a window is a row of 0xFF bytes, and the reader skips it. `tools/combine_pathfinder_dtv_run.py` stacks an acquisition's files into one per product and half, and the tools read a window of a combined file as they read a per-window file. They read a file of several frames with per-frame metadata (kotekan#1925) by its frames. Reading these files needs `h5py` and `hdf5plugin`.

After a run, `tools/check_pathfinder_dtv_run.py` checks each channel from the recv node's files: windows and gaps, missing blocks, valid tests, the masked percent and the visibilities' `frac_dtv_mask_enabled`. For a run in which the mask is switched on and off, `tools/compare_pathfinder_dtv_mask.py` compares the visibilities with the mask on and off.

A Kotekan stage that runs only v1 refuses v2 and v3 bundles. A bundle from `bind-fixed-words` is v3 and needs a build with kotekan#1924, which publishes `dtv_stat` and applies the words in `DtvRfiMask`.

### CHIME upgrade

`config/chime/chime_upgrade_2numa.j2` includes `config/chime/dtv.j2` in each NUMA domain when `dtv_enabled` is set, with one detector on each GPU (kotekan#1859). It is detect only, and no visibility or weight consumer reads its outputs. These variables are set when it is rendered:

```yaml
dtv_enabled: true
dtv_runtime_bundle_dir: /usr/local/etc/kotekan/chime/dtv_bundles/<bundle>
dtv_write_enabled: true
dtv_output_dir: /scratch/dtv
```

The bundle profiles must use `chime_freq_id`, and the voltage metadata must carry the 16 `coarse_freq` values of each domain. There is no REST switch. The detector runs and writes from startup. The detector drops the inputs flagged by `bufferBadInputs`. It writes only the mask (and with kotekan#1924 `dtv_stat` beside it) unless `dtv_calibration_mode` is set, which adds the powers, fine support and fine powers as on CHORD. The first bundle is `chime-first-56005bb7` (kotekan#1880).

On CHIME, the detector is removed by a restart without `dtv_enabled`, and the rendered config then has no detector stages. A change of bundle, word, or channel list always needs a restart.

### Checking a run

The first check is the log. Each pilot must have a `bound ATSC physical channel` line, matching the frequency map of the node. A `detector DISABLED` line means the node has no bundle pilot. Its zero masks mean the blocks were not tested.

| Quantity | Limit |
|---|---|
| Detector time per block, from `/gpu_profile` | Far below 41.9 ms |
| Voltage ring, from `/buffers` | No backlog |
| N2 products | No new frame drops |
| Disk use on CHIME | About 38 GB per hour |

`tools/analyze_dtv_run.py` reads the raw CHIME products and checks equal frame counts, gaps in `fpga_seq_num`, rank support (v1 and v2), and the masked fraction of each channel. With `--bundle-dir`, it decides the v3 channels from `dtv_stat` at each channel's word. To compare the stage with the reference bit for bit, a baseband dump taken during the run is passed through `pilot-proxy replay-fine-capture`. That command reads only CHORD `rawFileWrite` captures in the layout of Kotekan `c81def55`. It cannot yet replay a CHIME run or a run of a current build ([capture replay guide](CAPTURE_FINE_REPLAY.md#supported-capture-format)).

A run with `dtv_calibration_mode` also gives a spectrogram of each bound channel with and without the mask, in 10 s chunks:

```bash
pilot-proxy run-spectrogram --bundle-dir bundle --run "/mnt/cs00/data/dtv/acq_*/dtv_fine_powers*.h5" --channel 18 24 29 37 --output-dir spectrograms
```

The decision is recomputed from the fine powers and the word the stage applies. The control shows what its word would remove. A chunk with no kept frames is grey. The axis is recorded time, and a gap in the recording does not appear.

The same command writes `masked_summary.csv`, with the masked percent and the longest masked stretch of each channel. The percent on the control is its false-alarm rate at its word.


## Common failures

| Message or symptom | Cause | Action |
|---|---|---|
| `sha256 mismatch` | Bundle file changed or was copied badly | Copy it again from the bundle directory |
| Stops at first frame on an unbound channel | Bound profile is `pending_campaign` | Bind the channel with `bind-fixed-words`, or drop it from the export and list it in `dtv_permanent_mask_freq_ids` |
| `missing bundle receiver namespace` | Bundle was made for the other telescope | Use the matching receiver profile |
| `detector DISABLED` | No bundle pilot on this node | Check the frequency map |
| N2 falls behind | Detector holds the voltage ring | Stop the detector and report its time per block |
| High masked percent on the control | The control word is too low, or the control has a line | Check `dtv_powers` and the control's spectrogram, then bind again with a higher control word |
| A channel masks most of its frames | A strong or rising DTV level on the channel | Read its spectrogram. Leave it out of the next bundle and list it in `dtv_permanent_mask_freq_ids` |


## Bad feeds

On CHORD, the detector packs every input flagged by `bufferBadInputs` as zero, as if it carried no signal. `bufferBadInputs` also flags the RFI antennas (`bf_mask_name` in `config/chord/dtv.j2`). On CHIME it does the same, since kotekan#1880. A change in the flagged inputs changes the noise of the sum. Each bound profile records the `--summed-inputs` of the word table as `summed_inputs`. With kotekan#1906 the detector logs a warning while the count of good inputs differs from it by more than 10%. If the warning persists, write the words again with the new count and bind a new bundle.


## Applying the mask

Masking needs a bundle from `bind-fixed-words` (or an existing qualified bundle), a detect-only run with it on the telescope, then the shadow acceptance in `docs/OPERATOR_HANDOFF.md`, and only then switching the mask on. With kotekan#1906, Kotekan's `DtvRfiMask` refuses to start with the mask on unless every calibrated channel of the bundle is qualified. A POST that switches the mask on with such a bundle stops Kotekan.
