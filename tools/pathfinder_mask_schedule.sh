#!/bin/bash
# Switch the Pathfinder DTV mask on and off in blocks through choco, with recording on, for a run that
# compares the data with and without the mask. Run it on the choco host, inside tmux:
#
#     tmux new -s dtvmask 'bash pathfinder_mask_schedule.sh 2>&1 | tee -a mask_schedule.log'
#
# Recording goes on and the mask off at the start. At the end of each block the mask switches (off, on,
# off, ...), and after the last block the mask and recording go off. Each mask switch carries
# valid_at_time_ns LEAD seconds ahead, so every X-engine switches at the same frame. The Pathfinder
# visibilities record frac_dtv_mask_enabled; CHIME's archived N2 does not, so every mask post that could
# have reached a node is also appended to SCHEDULE, a CSV of valid_at_time_ns,enabled,posted_time_ns,status
# that the pilot_proxy.analysis tools (--schedule) read to label each N2 sample. A SCHEDULE that cannot be
# written, or one with another header, stops the script before any switch (exit 2); one that fails later
# stops the blocks, switches the mask and recording off and exits 1. Piped through tee, the script's status
# is ${PIPESTATUS[0]}, not $?.
#
# Every switch is read back: after SETTLE seconds each host of NODES must hold it in its active config
# (GET /config), or the switch is posted again, up to RETRIES more times. choco can answer "queued" for a
# switch that never reaches a node, so a run without NODES is not checked. A switch is posted again with the
# same valid_at_time_ns while that time is at least 1 s ahead, so every node that got either post switches at
# the same frame. Once it is not, the same state is posted with a new time; no opposite state is ever posted.
# Each valid time gets one row: status confirmed when every host of NODES read it back (without NODES, when
# choco took it for every target), or unconfirmed when choco took it for at least one target but the read-back
# did not succeed before the time came within 1 s or the retries ran out. The unconfirmed row is written when
# the script gives up on that time, before the next post. The tools label the samples from an unconfirmed
# row's time to the next confirmed row's time unresolved: a node may have switched at either time.
#
# Settings, from the environment:
#   BLOCK   seconds per block (600)          BLOCKS  number of blocks (6; even gives as many on as off)
#   LEAD    seconds of lead per switch (20)   TARGET  choco groups or nodes, space-separated, e.g.
#   CHOCO   the choco command (choco)                 "cx/cx51 cx/cx27 cx/cx52" (cx: every X-engine)
#   SCHEDULE  the schedule CSV, appended (mask_schedule.csv)
#   NODES   hosts to read each switch back from, e.g. "cx51 cx27 cx52" (none: no read-back)
#   PORT    their REST port (12048)           SETTLE  seconds from a post to its read-back (5)
#   RETRIES extra posts of a switch that did not arrive (2)
set -u
CHOCO=${CHOCO:-choco}
TARGET=${TARGET:-cx}
BLOCK=${BLOCK:-600}
BLOCKS=${BLOCKS:-6}
LEAD=${LEAD:-20}
SCHEDULE=${SCHEDULE:-mask_schedule.csv}
NODES=${NODES:-}
PORT=${PORT:-12048}
SETTLE=${SETTLE:-5}
RETRIES=${RETRIES:-2}
stamp() { date -u +%FT%TZ; }
HEADER="valid_at_time_ns,enabled,posted_time_ns,status"
# the schedule labels the N2 samples, so a run that cannot write it switches nothing
if [ -s "$SCHEDULE" ] && [ "$(head -n 1 "$SCHEDULE" 2>/dev/null)" != "$HEADER" ]; then
    echo "$(stamp) the schedule $SCHEDULE does not start with $HEADER: name a new file; nothing was switched"
    exit 2
fi
if ! { [ -s "$SCHEDULE" ] || echo "$HEADER" > "$SCHEDULE"; } 2>/dev/null \
        || ! { : >> "$SCHEDULE"; } 2>/dev/null; then
    echo "$(stamp) cannot write the schedule $SCHEDULE: nothing was switched"
    exit 2
fi
[ -n "$NODES" ] || echo "NODES is not set: the switches are not read back"

holds() {  # endpoint, wanted: every host of NODES holds "wanted" in its active config
    local node got
    [ -n "$NODES" ] || return 0
    sleep "$SETTLE"
    for node in $NODES; do
        got=$(curl -s -m 5 "http://$node:$PORT/config" | python3 -c '
import json, sys
block = json.load(sys.stdin).get(sys.argv[1], {})
show = lambda v: str(int(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v).lower()
print(" ".join(show(block.get(key)) for key in sys.argv[2:]))' "$1" $3 2>/dev/null)
        if [ "$got" != "$2" ]; then
            echo "$(stamp) $node holds $1 '$got', wanted '$2'"
            return 1
        fi
    done
}

record() {  # valid_at_time_ns, enabled, posted_time_ns, status: one schedule row
    if ! { echo "$1,$2,$3,$4" >> "$SCHEDULE"; } 2>/dev/null; then
        # an unlabelled post: stop the blocks, and the end switches the mask and recording off
        echo "$(stamp) cannot append $1,$2,$3,$4 to $SCHEDULE: stopping the schedule"
        failed=1
        stop=1
    fi
}

mask() {
    local posted last at="" target sent reached=0 try
    for ((try = 0; try <= RETRIES; try++)); do
        posted=$(date +%s%N)
        if [ -n "$at" ] && ((at - posted < 1000000000)); then
            echo "$(stamp) mask $1 from valid_at_time_ns $at is not confirmed and less than 1 s ahead: new time"
            ((reached)) && record "$at" "$1" "$last" unconfirmed
            at=""
        fi
        if [ -z "$at" ]; then
            at=$(( (posted / 1000000000 + LEAD) * 1000000000 ))
            reached=0
        fi
        echo "$(stamp) mask $1 from valid_at_time_ns $at"
        sent=1
        for target in $TARGET; do
            if "$CHOCO" set "$target" dtv_mask_enabled "{\"enabled\": $1, \"valid_at_time_ns\": $at}"; then
                reached=1
            else
                echo "$(stamp) choco set $target dtv_mask_enabled $1 FAILED"
                sent=0
            fi
        done
        last=$posted
        if ((sent)) && holds dtv_mask_enabled "$1 $at" "enabled valid_at_time_ns"; then
            record "$at" "$1" "$posted" confirmed
            return 0
        fi
    done
    echo "$(stamp) mask $1 DID NOT ARRIVE in $((RETRIES + 1)) posts"
    ((reached)) && record "$at" "$1" "$last" unconfirmed
    failed=1
}

write() {
    local target sent try
    for ((try = 0; try <= RETRIES; try++)); do
        echo "$(stamp) recording $1"
        sent=1
        for target in $TARGET; do
            "$CHOCO" set "$target" dtv_write_enabled "{\"enabled\": $1}" \
                || { echo "$(stamp) choco set $target dtv_write_enabled $1 FAILED"; sent=0; }
        done
        if ((sent)) && holds dtv_write_enabled "$1" "enabled"; then return 0; fi
    done
    echo "$(stamp) recording $1 DID NOT ARRIVE in $((RETRIES + 1)) posts"
    failed=1
}

wait_until() {
    local now
    now=$(date +%s)
    [ "$1" -gt "$now" ] && sleep $(($1 - now))
}

failed=0
stop=0
mask false
((stop)) || write true
start=$(date +%s)
for ((k = 1; k < BLOCKS && !stop; k++)); do
    wait_until $((start + k * BLOCK - LEAD))
    if ((k % 2)); then mask true; else mask false; fi
done
((stop)) || wait_until $((start + BLOCKS * BLOCK - LEAD))
mask false
sleep "$LEAD"
write false
if ((stop)); then echo "$(stamp) stopped: the schedule could not be written; mask and recording switched off"; exit 1; fi
if ((failed)); then echo "$(stamp) done, with switches that did not arrive"; exit 1; fi
echo "$(stamp) done"
