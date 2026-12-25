# Running the DTV Detector

This guide is for the person who runs the digital television (DTV) detector on the CHORD Pathfinder, CHORD, or the CHIME upgrade after the author has left. It explains what the detector needs, where each number comes from, and the commands that produce them. The stage reference is `docs/sphinx/user/modules/pilotproxy.rst` in Kotekan, and masking the visibilities is covered by `docs/OPERATOR_HANDOFF.md` in PilotProxy. The fixed word is described in [FIXED_WORD.md](FIXED_WORD.md).


## What the detector needs

The detector tests for a small excess of power at a television pilot over nearby fine frequency bins. For each block of 41.9 ms, the largest target power over the 256 fine bins is compared with the median reference power of the 128 even bins. The block is rejected when their ratio exceeds the channel's threshold, its word. The inputs to this test are stored in a directory known as the runtime bundle.

| Bundle content | What sets it | How it is obtained |
|---|---|---|
| Weights | Receiver geometry and the pilot frequency | Computed, no data needed |
| Word of each channel | On CHIME, the residual power the BAO forecast tolerates on the channel, the coupling, the channelizer and the detector geometry. On the Pathfinder, the night frames of the control | `pilotproxy fixed-words`, from the committed inputs. On the Pathfinder `pilotproxy pathfinder-words`, from a detect-only record |
| Control word | On CHIME, given by the operator. On the Pathfinder, the night frames of the control | `--control-word-q16` of `bind-fixed-words`. On the Pathfinder `pilotproxy pathfinder-words` |

The bundle carries no search geometry. The detector takes the largest target over all 256 fine bins against the median reference of the 128 even bins, and publishes the pair `[n_peak, d_rho]`. Each consumer applies its own word to the pair and keeps a frame when `n_peak * 2^16 <= word * d_rho`. Each channel has its own word.

On CHIME the word of each channel is fixed. It is computed from the instrument, the forecast and the coupling, never from detector scores. It does not change when the interference level changes. The Pathfinder has no forecast, and its words come from a detect-only record ([CHORD Pathfinder](#chord-pathfinder)). The fixed word, its inputs and its derivation are in [FIXED_WORD.md](FIXED_WORD.md) and `src/pilotproxy/fixed_word.py`.

PilotProxy writes and reads only `fine_decision_v3` bundles. `validate-runtime-weight-bundle` refuses a bundle of another decision version.

In detect-only mode the detector records its decisions and the visibilities do not change.


## When the words change

The word stays fixed during a run. A threshold that followed the live data would rise with a stronger pilot and stop masking it, and the kept data would have no fixed definition.

The words are written again, and a new bundle is bound, when one of their inputs changes:

| Input | Changes when |
|---|---|
| Checked power limit and power scale (RFIsher table and limits) | The forecast changes |
| Coupling `f_c` (the phase call) | A transmitter setup changes the call, or a policy value changes |
| Second test inputs | The forecast, the criterion or the coupling changes |
| Pilot passband factor `r_c` and null level | The weights, the F-engine or the recorded control spectrum change |
| Shelf scale, summed inputs | The receiver or the input population changes |

A pilot that moves, or a new line in the reference bins, does not change the word. It shows as a change of the channel's masked fraction. Check that fraction before a channel is kept in the mask.


## Step 1: Build the inputs

`tools/build_fixed_word_inputs.py` writes the inputs of the word table for CHIME into `projects/chime_atsc/fixed_word/`:

```bash
python tools/build_fixed_word_inputs.py --records <dissertation-proposal>/data/assembly \
  --out projects/chime_atsc/fixed_word
```

| File | Content |
|---|---|
| `coupling.json` | The phase call of each channel and the coupling `f_c` that follows from it |
| `second_test.json` | Growth per unit power `G` and the noise fractions of the second test |
| `power_limits.json` | Checked power limit of each channel |
| `pilot_passband.json` | Pilot passband factor `r_c` as the detector reads the pilot |
| `null_level.json` | `mu0` of the deployed weights times the ratio in `noise_gain_ratio.json` |
| `noise_gain_ratio.json` | Model ratio of the target to the reference noise gain, at the fine bin with the lowest null |
| `receiver.json` | Receiver profile, its SHA-256 and input count, and `mu0` of each channel |
| `budget.json` | Archive result of each word. It sets no word |

Every input describes the instrument, the forecast or the coupling. Four are read from recordings (the phase call, the frequency of each pilot line, the noise spectrum of the control channel and the width of the fine ratio), and none is a detector score at a word. The committed inputs are the ones of record, and the step is repeated only when an input changes. It then needs the records of the dissertation, whose repository is private.


## Step 2: Write the words

```bash
pilotproxy fixed-words --inputs-dir projects/chime_atsc/fixed_word --summed-inputs 2048 --output words.json
```

`--summed-inputs` is the number of inputs the detector sums (2048 on CHIME); the command refuses more than the receiver profile has. `--worst-case` writes the words of every channel as if it failed the phase call (`f_c = 1`, second test kept), a reference never looser than the table of record. The table gives each channel its Q16 word, its eta, both tolerated shelves, the test with the smaller shelf (`binding_test`), the bound that set the word (`set_by`) and the archive result of the word (`within_budget`, `cost_years`).

Whether a channel is useful at its word, how many frames it keeps and at what observing cost, is read on the CHIME archive by the dissertation proposal (see the archive section of [FIXED_WORD.md](FIXED_WORD.md)); the table carries that result for each word. The reviewer chooses the channels to bind from it.


## Step 3: Export and bind

Export a bundle with only the channels to mask and the control. Six channels are within the 5-year budget on CHIME: 14, 16, 21, 23, 25 and 29 ([FIXED_WORD.md](FIXED_WORD.md)). This example exports the six and the control 37, the channels of the bundle `chime-fixed-word-03c20ced` in kotekan#1995 (open):

```bash
pilotproxy export-runtime-weight-bundle \
  --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
  --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
  --weight-coordinate-system post_nyquist_zone_normalization \
  --physical-channel 14 --physical-channel 16 --physical-channel 21 --physical-channel 23 \
  --physical-channel 25 --physical-channel 29 --physical-channel 37 --output-dir exported
```

Then bind the words:

```bash
pilotproxy bind-fixed-words --bundle-dir exported --words words.json \
  --reviewer "<name>" --epoch "<label>" --control-word-q16 76862 --output-dir bound
```

Each bound channel gets its fixed word as `cfar_multiplier_q16`, the status `calibrated`, a `fixed_word` provenance record and `null_quantile: null`. The bundle is detect-only: Kotekan's `DtvRfiMask` refuses to mask with it. After the detect-only run, bind again with `--qualify <report of that run>`, the `report.json` of `tools/report_chime_fixed_words.py` written with the same `--epoch`. That writes the `mask_qualification` record, with the SHA-256 of the report and the reviewer, that `DtvRfiMask` requires. The control gets the given word with the status `control`. It is recorded and masks only with Kotekan's `mask_control`.

The command checks the table before it binds: its schema and digest, the full record of each row, each word recomputed from its shelves, the receiver profile, `mu_0` and the summed-input count against the bundle. It refuses a bundle that is not freshly exported or has no control, a channel with no word, an output directory that exists, a worst-case table unless `--allow-worst-case`, and a channel over budget or whose word keeps under 1/B of noise-only frames unless `--allow-over-budget`. [FIXED_WORD.md](FIXED_WORD.md) lists every check.

A channel that is not bound is not masked. The Pathfinder and CHIME templates do not take Kotekan's `dtv_permanent_mask_freq_ids`. Kotekan refuses a bound channel that is still pending.

Check the bundle:

```bash
pilotproxy validate-runtime-weight-bundle --bundle-dir bound
```

The validator also checks the Pathfinder's bundles, whose words come from a detect-only record (see CHORD Pathfinder below).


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

With `CMAKE_INSTALL_PREFIX=/usr` and `CMAKE_INSTALL_SYSCONFDIR=/etc`, as in a package, the configs go to `/etc/kotekan/` instead, and the bundle path must be changed to match with `dtv_runtime_bundle_dir`, on CHIME and on the Pathfinder.

A new bundle runs detect-only first. The run checks the detector live: the binding, the time per block, and the masked fraction of each channel at its word (see Checking a run). The mask is switched on in a later run, after the checks in `docs/OPERATOR_HANDOFF.md`.

### CHORD Pathfinder

No forecast applies to the Pathfinder, so its channels have no fixed word. Their words come from a detect-only record instead, with the rule of `pathfinder-run1-day1-ef14658c` and `pathfinder-p1-sweep-75ba842d`. The rule takes the 0.99 quantile (numpy, linear) of the channel-37 control's keep words `ceil(2^16 n_peak / d_rho)` over its tested night frames, pooled over the runs. Night means the Sun's geometric elevation is below 0 at DRAO, 49.3208 N, -119.6236 E. Each channel's word is that quantile times `mu0_c / mu0_37`, rounded up, with `mu0` the `null_power_ratio` of the export. The control's word is the quantile rounded up.

```bash
pilotproxy export-runtime-weight-bundle \
  --receiver-profile configs/receiver_profiles/chord_pathfinder_dtv_fengine.json \
  --weight-coordinate-system post_nyquist_zone_normalization \
  --physical-channel 18 --physical-channel 24 --physical-channel 29 --physical-channel 37 --output-dir exported
pilotproxy pathfinder-words --run run1=<dtv dir> --run run2=<dtv dir> --exported exported --output words.json
python tools/check_pathfinder_dtv_run.py --dtv-dir <dtv dir of the record> --words words.json --output-dir check
pilotproxy bind-pathfinder-words --exported exported --words words.json --report check/check.json \
  --epoch "<label of the record>" --input-counts run1_inputs.npz run2_inputs.npz \
  --purpose pathfinder-sweep --out-parent bundles [--reviewer "<name>"]
```

Each `--run` directory is one acquisition, or a folder of acquisitions (`acq_*`), each read on its own. `words.json` gives the words, the quantile of each run alone, and each channel's kept fraction at its word. With `--words`, `tools/check_pathfinder_dtv_run.py` decides each channel at its word of `words.json` and writes the SHA-256 of `words.json` in the channel's row of `check.json`. `bind-pathfinder-words` refuses a `--report` that does not carry that SHA-256, or that has no blocks for one of the four channels. For a record of several runs, check a directory that holds them all, or give a JSON object with `words_sha256` and one `check.json` list per acquisition under `runs.<label>.acquisitions.<acquisition>.check`. `bind-pathfinder-words` writes `bundles/<purpose>-<first 8 hex of sha256(sha256sums.txt)>` with a `README.md`. Channels 18, 24 and 29 are `calibrated` and channel 37 is `control`. Every channel records the SHA-256 of the words, the report and the count files. `summed_inputs` is the median good-input count per frame of the `.npz` files of `tools/pathfinder_input_counts.py`, or a given `--summed-inputs N`. With `--reviewer`, channels 18, 24 and 29 carry `mask_qualification`, so `/dtv_mask_enabled` can switch on. Without it the bundle is detect-only. The bundle is then added to `config/chord/dtv_bundles/` by a Kotekan pull request.

`config/chord/pathfinder.j2` runs the detector unless it is rendered with `dtv_enabled: false`. That leaves the detector, the DTV mask and the recording out, and n2k then reads the SK mask. The bundle is named by `dtv_runtime_bundle_dir`, a render variable of `pathfinder.j2`. On `develop` its default is the installed `pathfinder-commissioning-e2e90219`, a detect-only `fine_decision_v1` bundle, so name a v3 bundle such as `pathfinder-run1-day1-ef14658c` when you render. `config/chord/telescope.j2` reads `dtv_enabled` for both `pathfinder.j2` and `config/chord/recv.j2`. Render both with the same value.

The node sends the mask (port 11031) and `dtv_stat` (port 11041). It sends nothing else unless `develop`'s `dtv_calibration_mode` is set. The control is decided and recorded like a pilot, and not masked. Rendering `pathfinder.j2` with `dtv_mask_control: true` masks it like a pilot, in the detector and in `DtvRfiMask`, for any bundle version.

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

`tools/pathfinder_mask_schedule.sh` switches the mask through choco in this way, on a schedule. `TARGET` names the choco groups or nodes it switches (`"cx/cx51 cx/cx27 cx/cx52"`; the default, `cx`, is every X-engine). With `NODES` (`"cx51 cx27 cx52"`) it reads every switch back from each node's `/config` and posts it again when a node does not hold it: choco can answer "queued" for a switch that never arrives. The repost keeps the switch's `valid_at_time_ns` while it is at least 1 s ahead, so every node switches at the same frame; once it is not, the script posts the same state with a new time. It never posts the opposite state. It exits 1 when a switch did not arrive. It appends to `mask_schedule.csv` (`valid_at_time_ns,enabled,posted_time_ns,status`) a row for every valid time it posted that could have reached a node: `confirmed` when every node of `NODES` read it back (without `NODES`, when choco took it for every target), `unconfirmed` when choco took it for at least one target but the read-back did not succeed before the time came within 1 s or the retries ran out. `pilotproxy.analysis.mask_onoff` and `gate_check` read it with `--schedule` where the N2 files lack `frac_dtv_mask_enabled`, as CHIME's archived N2 does; they label the samples from an unconfirmed row's time to the next confirmed row's time unresolved, since a node may have switched at either time.

The recv node writes the products under `/mnt/cs00/data/dtv/acq_<start time>/`, with a new directory for each recv start. Since kotekan#1925 a file holds 448 frames, about 20 minutes of all 16 halves, and a frame is one half's window of about 43 s. In the group `frame_metadata`, `COARSE_FREQ` and `FPGA_SEQ_NUM` identify the half and the window of each frame. Earlier builds wrote one file for each half and window, with `coarse_freq`, `fpga_seq_num` and the window's time `fpga_seq_time_nsec` as attributes. `tools/combine_pathfinder_dtv_run.py` orders the per-window files by their time. The other tools order the windows by `fpga_seq_num`, and stop when two different windows have the same number. After a restart that resets `fpga_seq_num`, give them one acquisition at a time (`pathfinder-words` reads each `acq_*` directory on its own). A block missing from a window is a row of 0xFF bytes, and the reader skips it. `tools/combine_pathfinder_dtv_run.py` stacks an acquisition's per-window files into one per product and half. The tools read all three kinds of file. Reading these files needs `h5py` and `hdf5plugin`.

After a run, `tools/check_pathfinder_dtv_run.py` checks each channel from the recv node's files: windows and gaps, missing blocks, valid tests, the masked percent and the visibilities' `frac_dtv_mask_enabled`. For a run in which the mask is switched on and off, `tools/compare_pathfinder_dtv_mask.py` compares the visibilities with the mask on and off.

A bundle from `bind-fixed-words` needs a Kotekan build with kotekan#1924, which publishes `dtv_stat` and applies the words in `DtvRfiMask`.

### CHIME upgrade

`config/chime/chime_upgrade_2numa.j2` includes `config/chime/dtv.j2` in each NUMA domain when `dtv_enabled` is set, with one detector on each GPU (kotekan#1859). It is detect only, and no visibility or weight consumer reads its outputs. These variables are set when it is rendered:

```yaml
dtv_enabled: true
dtv_runtime_bundle_dir: /usr/local/etc/kotekan/chime/dtv_bundles/<bundle>
dtv_write_enabled: true
dtv_output_dir: /scratch/dtv
```

The bundle profiles must use `chime_freq_id`, and the voltage metadata must carry the 16 `coarse_freq` values of each domain. There is no REST switch. The detector runs and writes from startup. The detector drops the inputs flagged by `bufferBadInputs`. It writes the mask and `dtv_stat` beside it. The bundle with the fixed words is `chime-fixed-word-03c20ced` (kotekan#1995, open). The two CHIME bundles on `develop`, `chime-hello-world-d1ed7815` and `chime-first-56005bb7`, are `fine_decision_v1` bundles.

On CHIME, the detector is removed by a restart without `dtv_enabled`, and the rendered config then has no detector stages. A change of bundle, word, or channel list always needs a restart.

### Checking a run

The first check is the log. Each pilot must have a `bound ATSC physical channel` line, matching the frequency map of the node. A `detector DISABLED` line means the node has no bundle pilot. Its zero masks mean the blocks were not tested.

| Quantity | Limit |
|---|---|
| Detector time per block, from `/gpu_profile/<stage>` (`/gpu_profile/run_dtv_detector/gpu_0` and `gpu_1` on the Pathfinder) | Far below 41.9 ms |
| Voltage ring, from `/buffers` | No backlog |
| N2 products | No new frame drops |

On the Pathfinder, `tools/check_pathfinder_dtv_run.py` reads the recv node's files:

```bash
python tools/check_pathfinder_dtv_run.py --dtv-dir /mnt/cs00/data/dtv --bundle-dir bundle \
  --vis-dir <visibility acq dir> --output-dir check
```

For each channel it reports windows and gaps, missing blocks, valid tests, the masked percent and the visibilities' `frac_dtv_mask_enabled`. It writes the masked percent of each channel by UTC hour to `masked_by_hour.csv` and a figure, from the window times in the `dtv_mask` and `dtv_stat` files. A window without a recorded time is left out of the table, and the report counts such windows (`windows_without_time`). A check that compared nothing fails: with no window of any channel it prints `FAIL: nothing was compared` and exits with status 2. A channel with no window or no present block, a v3 channel without `dtv_stat` rows, and a `--vis-dir` without `vis_*.h5` files each give a `FAIL:` line and exit status 1. The channel's row of `check.json` carries the `error`, and `bind-pathfinder-words` refuses a report in which a pilot has an error or no blocks. With `--bundle-dir`, a v3 channel is decided from its `dtv_stat` rows at the word the stage applies. The control is decided at its own word. Its masked percent is its false-alarm rate. `tools/combine_pathfinder_dtv_run.py` first stacks the per-window files of each acquisition into one file per half and product (`mask` and `stat` by default). `tools/compare_pathfinder_dtv_mask.py` compares the visibilities with the mask on against off, in a run that switches it. A check with no bins to test is not run (`NOT RUN`), and a frequency passes only when all its checks ran and passed: a failed or unrun check, or a frequency it could not compare, gives a `FAIL:` line and exit status 1, and when no check ran it prints `FAIL: nothing was compared` and exits with status 2.

`tools/sweep_dtv_words.py` sweeps the word over a detect-only run. It computes each frame's keep word `ceil(2^16 n_peak / d_rho)`, the smallest word that keeps it, and writes the kept fraction at every word of a grid, per channel and per UTC hour, with a figure. It reads a Pathfinder run (`--dtv-dir`) or CHIME raw files (`--chime-dir`):

```bash
python tools/sweep_dtv_words.py --dtv-dir /mnt/cs00/data/dtv --bundle-dir bundle --output-dir sweep
```

On CHIME, kotekan#1995 (open) writes each product with `hdf5FileWrite` and `record_per_frame_metadata` (kotekan#1925): one row per frame of `dtv_mask` [16] int8 or `dtv_stat` [16, 2] uint64, and per-frame `FPGA_SEQ_NUM`, `COARSE_FREQ` and `FIRST_PACKET_RECV_TIME` in the group `frame_metadata`, 16384 frames per file. That is about 1.6 kB per frame for the two products, or about 3.2 GB per GPU per day. `develop` still writes `rawFileWrite` files, with the full `chordMetadata` (148,888 bytes) before every frame: about 298 kB per frame, or 614 GB per GPU per day. `pilotproxy.chime.raw_files` reads both formats. `tools/report_chime_fixed_words.py` reports each bound channel and the control per night: the kept fraction `kappa` of the tested frames at the channel's word and the cost `(1 + g)^2 / kappa`, with `(1 + g)^2` the archive cost times the archive `kappa` from the dissertation's `analytic/archive.json`. Rows the detector did not test and frames with `d_rho = 0` are counted apart (`not_tested`, `no_decision`), and the tool exits 1 when a channel has no tested frame. It also gives the control's flagged fraction at each bound word, beside that word's `noise_flag_rate`:

```bash
python tools/report_chime_fixed_words.py --chime-dir <copy of dtv_output_dir> \
  --archive <dissertation>/data/assembly/analytic/archive.json \
  --epoch "<label of the bind>" --output-dir c2
```

`--archive` takes the archive result of each word, a record of the dissertation that is not in this repository. The report also gives the even-odd pairs of each channel (`pairs.csv`): N2Accumulate pairs a frame whose `fpga_seq_num` is a multiple of 32768 with the next one, and a pair is kept when both frames are. `kappa_pair` is the kept share of the tested pairs and the pair cost `(1 + g)^2 / kappa_pair`; `unpaired_frames` counts the tested frames without a tested partner, such as the edges of a capture.

`pilotproxy.chime.baseband` reads CHIME baseband captures and cuts them into detector frames of 16384 samples. It reads the raw files of Kotekan's `BasebandWriter` and the HDF5 archives of `baseband_archiver.py`, and reads an archive's zero-filled samples as missing. A bit-exact replay of these frames against a recorded `dtv_stat` also needs facts that no source in this repository or Kotekan pins:

- whether the raw files are kept (`convert_baseband.py` deletes each raw file once archived);
- the map from the F-engine input order of a capture to the detector's stream order after the transpose, and the inputs that `bufferBadInputs` flagged in each frame, which the detector zeroes;
- whether CHIME baseband works after the upgrade.

To compare the stage with the reference bit for bit, a baseband dump taken during the run is passed through `pilotproxy replay-fine-capture`. That command reads only CHORD `rawFileWrite` captures in the layout of Kotekan `c81def55`. It cannot yet replay a CHIME run or a run of a current build ([capture replay guide](CAPTURE_FINE_REPLAY.md#supported-capture-format)). On the Pathfinder, use the baseband check below.

### Baseband check on the Pathfinder

A triggered baseband dump (kotekan#1954) holds the voltages the detector read. `tools/pathfinder_baseband_replay.py` runs each detector block of a dump through the stage's packing and the CPU reference, and compares the pair `[n_peak, d_rho]` with the `dtv_stat` row Kotekan recorded for that block. The two must be equal bit for bit. The detector, and recording with `/dtv_write_enabled`, must be on while the dumped data arrives.

**Trigger a dump at DM 0.** Post to `/baseband` on the Kotekan REST server (port 12048) of each X-engine node that binds a pilot. The node logs `bound ATSC physical channel` at startup.

```bash
curl -X POST http://<node>:12048/baseband -H 'Content-Type: application/json' -d '{"event_id": <new id>,
  "start_unix_seconds": <s>, "start_unix_nano": <ns>, "duration_nano": 1500000000,
  "dm": 0, "dm_error": 0, "file_path": "/mnt/cs00/data/baseband_raw"}'
```

- At DM 0 every frequency gets the same window, `[start, start + duration)`.
- The node keeps 1650 frames (69.2 s) of voltages. The window must start within the last 1634 frames (68.5 s) and end no more than 68.5 s ahead.
- A dump keeps at most 292969 samples (1.5 s) per frequency, the middle of a longer request. A 1.5 s window holds 34 or 35 whole detector blocks of 8192 samples (41.9 ms). The blocks it cuts at either end are dropped.
- Use a new `event_id` for each dump. The writer appends to a file that already exists.
- A node dumps all of its 928 frequencies, or none. `GET /baseband` shows the progress. The writer ignores `file_path`.

**Where the files land.** `BasebandWriter` on the baseband VM (`recv_baseband.j2`) writes `/mnt/cs00/data/baseband_raw/baseband_raw_<event_id>/baseband_<event_id>_<freq_id>.data`. The pilots are freq_ids 2531, 2715, 2869 and 3115 (channels 18, 24, 29, and 37, the control). A file is a run of slots. Each slot is the 96-byte `BasebandMetadata` and 4096 samples of 128 bytes. The bytes are `int4x2_swapped_withoffset` in `[P, D]` order, as in the detector's voltage ring. A 1.5 s file is 72 slots, or 37,755,648 bytes. A node's 928 frequencies make 35.0 GB per event, and all eight nodes (7424 frequencies) make 280 GB. The check needs only the four pilot files.

**Run the check.**

```bash
python tools/pathfinder_baseband_replay.py --dumps <copy of baseband_raw_<event_id>> \
  --dtv /mnt/cs00/data/dtv/acq_<...> --bundle-dir <bundle of the run> \
  --vis '/mnt/cs00/data/kotekan_vis_files/subset/acq_<...>/*.h5' --output report.json
```

- The detector packs the inputs that `bufferBadInputs` marks bad as zero. `--vis` reads each block's mask from the `bad_feed_mask` group of the visibility files. `--bad-inputs` takes a constant list of inputs `p * 64 + d`, and `--all-inputs` sums every input.
- Detector blocks start where the recorded `dtv_stat` blocks start, which is not always on a multiple of 8192.
- The report lists the blocks compared, matched and mismatched, with both pairs, and the partial blocks dropped, with how many of their samples the dump holds. A block is listed but not compared if it has no recorded row, a missing row (0xFF), a row the detector did not evaluate (`[0, 2^64 - 1]`), or no mask row.
- The exit status is 0 when every compared block matches, 1 on any mismatch, and 2 when no block could be compared.

`docs/evidence/pathfinder_baseband_gpu_2026-12-09` runs the check on dumps and GPU `dtv_stat` from a Kotekan build.

### Baseband detection on CHIME

Nothing runs live on CHIME, so a CHIME baseband capture is checked offline only. `tools/chime_baseband_detect.py` runs each whole detector block of a capture through the stage's packing and the CPU reference, and decides its `[n_peak, d_rho]` at the channel's word in the bundle with `DtvRfiMask`'s comparison (1 keeps). A block with `d_rho = 0` is listed as no decision and not counted as flagged; `DtvRfiMask` rejects it.

```bash
python tools/chime_baseband_detect.py --captures <baseband_raw_<event_id> or astro_<event_id>> \
  --bundle-dir <kotekan>/config/chime/dtv_bundles/chime-fixed-word-03c20ced --output report.json
```

- The CHIME upgrade sends baseband to the receiver on outrigger-buffer (`baseband_send`, port 11027, in `config/chime/chime_upgrade_2numa.j2`). The CHIME baseband receiver config (`config/chime_science_run_recv_baseband.yaml` of Kotekan master) writes `/data/baseband_raw/baseband_raw_<event_id>/baseband_<event_id>_<freq_id>.data`: slots of the 96-byte `BasebandMetadata` and 512 samples of 2048 inputs. `baseband_archiver.py` turns each into `<root>/<yyyy>/<mm>/<dd>/astro_<event_id>/baseband_<event_id>_<freq_id>.h5`. The tool reads either; `--slot-samples` changes the slot size of a raw file, and a file whose slots do not fit it is refused.
- Prefer the raw files. The archiver fills a lost slot with 0 (read here as missing) and also cuts as many samples from the end of the archive. A capture that is there as a raw file and as an archive is read once, from the raw file, and its problems name the archive; the archive is read when the raw file cannot be.
- A file named on its own must be `baseband_<event_id>_<freq_id>.data` or `.h5`; other files of a directory or a glob are passed over. A file that cannot be read is listed with the error in its problems, and the others are run.
- The bound freq_ids are 844, 813, 736, 706, 675, 614 and 491 (channels 14, 16, 21, 23, 25, 29, and 37, the control). Ten frames are 163,840 samples (0.42 s), 335 MB per frequency. A window that does not start on a block holds nine whole blocks.
- Blocks start on multiples of 16384, where the DPDK alignment (3 x 16384) puts the frames the detector reads. `--grid-phase` moves them.
- Without `--bad-inputs` every input is summed, and each capture's problems say so: the live detector zeroes the inputs `bufferBadInputs` flags, so its decisions can differ. `--bad-inputs` lists the inputs to zero in the capture's input order, the order of the F-engine stream. Kotekan's `bad_inputs` config list is in cylinder order and cannot be pasted here; the mapping between the two orders is not pinned and waits for the first real capture. The words assume 2048 summed inputs.
- The kept fraction, cost and pairs of each channel per night, with the control at every bound word, come from `tools/report_chime_fixed_words.py --baseband-report <report.json ...>` (one report per capture, or one for many), which reads the whole blocks of these reports in place of `dtv_stat`.
- The report lists each capture (frequency, first sample, problems) and each block: `n_peak`, `d_rho`, `ratio_q16 = 2^16 n_peak / d_rho`, the smallest word that keeps it, the channel's word and the decision, with the block's UTC time from `time0_ctime`. Blocks the capture cuts are listed as partial. The exit status is 0 when a block was evaluated and 2 when none was.

## Common failures

| Message or symptom | Cause | Action |
|---|---|---|
| `sha256 mismatch` | Bundle file changed or was copied badly | Copy it again from the bundle directory |
| Stops at first frame on an unbound channel | Bound profile is `pending_campaign` | Bind the channel (`bind-fixed-words`, or `bind-pathfinder-words` on the Pathfinder), or drop it from the export |
| `receiver channel namespace mismatch` | Bundle was made for the other telescope | Use the matching receiver profile |
| `detector DISABLED` | No bundle pilot on this node | Check the frequency map |
| N2 falls behind | Detector holds the voltage ring | Stop the detector and report its time per block |
| High masked percent on the control | The control word is too low, or the control has a line | Check its masked percent by hour. On CHIME, bind again with a higher `--control-word-q16`. On the Pathfinder, set the words again from a new detect-only record |
| A channel masks most of its frames | A strong or rising DTV level on the channel | Check its masked percent by hour. Leave it out of the next bundle. It is then not masked |


## Bad feeds

On CHORD, the detector packs every input flagged by `bufferBadInputs` as zero, as if it carried no signal. `bufferBadInputs` also flags any element outside the main array, such as an RFI antenna. The Pathfinder's RFI antennas are now disconnected. On CHIME the detector does the same, since kotekan#1880. A change in the flagged inputs changes the noise of the sum. Each bound profile records the `--summed-inputs` of the word table as `summed_inputs`. The detector logs a warning while the count of good inputs differs from it by more than 10%. A bundle without `summed_inputs`, such as `pathfinder-run1-day1-ef14658c`, is not checked. If the warning persists on the Pathfinder, take a new detect-only record with the present inputs, set the words from it with `pathfinder-words`, and bind them with its input count (`bind-pathfinder-words --input-counts` or `--summed-inputs`). Binding the old words with a new count only silences the warning. On CHIME `bind-fixed-words` takes only the 2048 inputs of the receiver profile, so restore the inputs. [FIXED_WORD.md](FIXED_WORD.md#live-input-count) gives the effect of missing ones.


## Applying the mask

Masking needs a detect-only run with the words on the telescope, then the shadow acceptance in `docs/OPERATOR_HANDOFF.md`, then a qualified bundle (`bind-fixed-words --qualify`, or `bind-pathfinder-words --reviewer` on the Pathfinder), and only then switching the mask on. Kotekan's `DtvRfiMask` refuses to start with the mask on unless every calibrated channel of the bundle is qualified. A POST that switches the mask on with an unqualified bundle stops Kotekan.
