#!/bin/bash
# Two Macs that have nothing in common but a sharing folder build one mosaic.
#
#   app/two_macs.sh
#
# The installer is built from HEAD and installed on two clones of the tart VM
# astroflow-clean (app/release.sh), each wiped of AstroFlow's stores first, so
# each is a new install with a cluster id of its own. Ana's Mac gets six
# lights of one panel of the suite's Orion mosaic with darks, bias and flats;
# Ben's gets the other panel. Neither Mac has PixInsight, Siril or RC Astro:
# the pipeline is app/two_macs_pipeline.py, put on both Macs as a user's own
# pipeline would be, with ASTROFLOW_MOCK_TOOLS passing the star tools through;
# stacking, solving, flux calibration, placing and merging are real.
#
# Each Mac has its own copy of the sharing folder on its own disk, as a sync
# client keeps one, and app/two_macs_sync.py keeps the two alike every few
# seconds by way of two copies on this machine: a file-syncing service that
# knows nothing of AstroFlow. app/two_macs_check.py drives both
# installs over their APIs and says what it found.
#
# Needs the app on this machine stopped (two VMs take 64 GB), the fixtures in
# core/testdata, and what app/release.sh needs. About an hour.
#
# With frames of your own, for a recording:
#
#   TWO_MACS_PANELS="<Ana's light frames>:<Ben's>" [TWO_MACS_HANDS=1] app/two_macs.sh
#
# Each Mac gets one of the two folders in place of the suite's panel, this
# machine's Siril, and no stand-in for any tool: the recipe is one both
# installs carry, "Quick Look" unless TWO_MACS_RECIPE names
# another. TWO_MACS_MEMORY_MB sizes each VM (two of them must leave the host room).
# TWO_MACS_LEND_ANYWAY=1 has each Mac lend what the share check holds back,
# which it does every master stacked without a flat. TWO_MACS_HANDS=1 drives nothing past the point where each Mac has
# read its frames: it says where the two Macs and the two copies of the
# folder are, and takes everything down when Return is pressed.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd -P)
sha=$(git -C "$repo" rev-parse HEAD)
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo/pyproject.toml")
tart=~/Applications/tart.app/Contents/MacOS/tart
index_src=${ASTROMETRY_INDEX:-/Volumes/AstroProcessed/astrometry-net}
gaia_src=${GAIA_CATALOG:-/Volumes/AstroProcessed/Catalogs/GaiaXP/gaia_xp}
key=(-i "$HOME/.ssh/astroflow_vm" -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30
     -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)
panels=${TWO_MACS_PANELS:-}
export TWO_MACS_RECIPE=${TWO_MACS_RECIPE:-$([ -n "$panels" ] && echo "Quick Look" || echo "Two Macs (test)")}
home=$([ -n "$panels" ] && echo /Volumes/Work/two-macs || echo /Users/admin/two-macs)   # each Mac's own folders
export TWO_MACS_HOME=$home
tmp=$(cd "$(mktemp -d "${TWO_MACS_TMP:-${TMPDIR:-/tmp}}/two-macs.XXXXXX")" && pwd -P)
wt=$tmp/tree
syncpids=()
cleanup() {
    [ ${#syncpids[@]} = 0 ] || kill "${syncpids[@]}" 2>/dev/null || true
    for vm in astroflow-ana astroflow-ben; do
        "$tart" stop $vm >/dev/null 2>&1 || true
        "$tart" delete $vm >/dev/null 2>&1 || true
    done
    git -C "$repo" worktree remove --force "$wt" 2>/dev/null || true
    [ -n "${TWO_MACS_KEEP:-}" ] && echo "kept: $tmp" || rm -rf "$tmp"
}
trap cleanup EXIT

if [ -n "${TWO_MACS_DMG:-}" ]; then   # an installer of HEAD built earlier
    dmg=$TWO_MACS_DMG
    GIT_LFS_SKIP_SMUDGE=1 git -C "$repo" worktree add --detach -q "$wt" HEAD
else
    echo "==> build"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$repo" worktree add --detach -q "$wt" HEAD
    (cd "$wt" && NO_SOURCES=1 nice -n 15 bash app/build_app.sh)
    dmg=$wt/app/dist/AstroFlow-$version.dmg
fi

echo "==> frames"
for who in ana:1 ben:2; do
    mkdir -p "$tmp/${who%:*}/raw" "$tmp/${who%:*}-sharing"
    if [ -n "$panels" ]; then
        from=$([ "${who#*:}" = 1 ] && echo "${panels%%:*}" || echo "${panels#*:}")
        cp -cR "$from/" "$tmp/${who%:*}/raw/"
        # As an archive: the bundle's symlinks do not survive a copy out of the VM's shared folder.
        tar -cf "$tmp/${who%:*}/Siril.tar" -C /Applications Siril.app
    else
        (cd "$repo/core" && ASTROFLOW_MOCK_CACHE=$tmp/stores PYTHONPATH=. uv run python -c "
from mosaics.orion_mosaic import add_lendable_pane
add_lendable_pane(${who#*:}, '$tmp/${who%:*}/raw')" >/dev/null)
        cp "$repo/app/two_macs_pipeline.py" "$tmp/${who%:*}/"
        # Frames as a camera leaves them: nothing beside them that the
        # suite's helpers know in advance (a banked plate solution,
        # metadata), so each Mac reads and solves its own. Frames of your
        # own come as they are in their folder: with the sidecars a library
        # has written beside them, a Mac has them read in minutes; without,
        # a VM measures and solves about one full-size frame a minute.
        find "$tmp/${who%:*}/raw" -name '*.json' -delete
    fi
    cp -c "$dmg" "$tmp/${who%:*}/AstroFlow.dmg"
done
while IFS=$'\t' read -r hash size path url; do   # the reference data, as release.sh stages it
    case $hash in \#*|'') continue;; esac
    case $path in
        astrometry-index/*) src=$index_src/${path#astrometry-index/};;
        gaia_xp/*) src=$gaia_src/${path#gaia_xp/};;
    esac
    mkdir -p "$tmp/ana/refdata/${path%/*}" && cp -c "$src" "$tmp/ana/refdata/$path"
done < "$wt/core/refdata/manifest.txt"
cp -cR "$tmp/ana/refdata" "$tmp/ben/refdata"

echo "==> two Macs"
urls=()
hosts=()
for who in ana ben; do
    "$tart" delete astroflow-$who >/dev/null 2>&1 || true
    "$tart" clone astroflow-clean astroflow-$who
    # Two VMs at the clean VM's 32 GB are all of a 64 GB host's memory.
    [ -z "${TWO_MACS_MEMORY_MB:-}" ] || "$tart" set astroflow-$who --memory "$TWO_MACS_MEMORY_MB"
    "$tart" run --no-graphics --dir="share:$tmp/$who" astroflow-$who >/dev/null 2>&1 &
    ip=$("$tart" ip astroflow-$who --wait 300)
    h=admin@$ip
    until ssh "${key[@]}" -o ConnectTimeout=5 "$h" true 2>/dev/null; do sleep 5; done
    # A new install: no stores, no library, no cart, and so a cluster id of its own.
    ssh "${key[@]}" "$h" "set -e; quit() { pkill -f '[A]stroFlow.app' || true; sleep 3; }
until pgrep -xq Dock; do sleep 2; done
quit; rm -rf /Applications/AstroFlow.app \"\$HOME/Pictures/AstroFlow\" \"\$HOME/Library/Application Support/AstroFlow\" \"\$HOME/two-macs\"
hdiutil attach -nobrowse -quiet '/Volumes/My Shared Files/share/AstroFlow.dmg'
ditto /Volumes/AstroFlow/AstroFlow.app /Applications/AstroFlow.app; hdiutil detach -quiet /Volumes/AstroFlow
# The Mac's own folders. The VM's system volume has 8 GB free, which the
# suite's panel fits in; frames of your own go on a volume made of the
# 100 GB the VM's disk has unused, after its last partition.
w=$home
case \$w in /Volumes/Work/*)
    if [ ! -d /Volumes/Work ]; then
        last=\$(diskutil list physical | awk '/Apple_APFS_Recovery/ {print \$NF}')
        yes | sudo diskutil repairDisk \${last%s*} >/dev/null 2>&1 || true   # the map does not know the disk grew
        sudo diskutil addPartition \$last APFS Work 0 >/dev/null 2>&1 || true
        for i in \$(seq 1 30); do [ -d /Volumes/Work ] && break; diskutil mount Work >/dev/null 2>&1 || true; sleep 2; done
    fi;;
esac
d=\"\$HOME/Library/Application Support/AstroFlow\"; rm -rf \"\$w\"; mkdir -p \"\$d\" \"\$w\"/{output,private,sharing}
cp -R '/Volumes/My Shared Files/share/refdata' \"\$d/refdata\"
cp -R '/Volumes/My Shared Files/share/raw' \"\$w/raw\"
rm -rf \"\$HOME/AstroFlow/pipelines\" /Applications/Siril.app; mkdir -p \"\$HOME/AstroFlow/pipelines\"
quit; printf head > \"\$d/role\"
if [ -f '/Volumes/My Shared Files/share/Siril.tar' ]; then
    tar -xf '/Volumes/My Shared Files/share/Siril.tar' -C /Applications
    open -a /Applications/AstroFlow.app
else
    cp '/Volumes/My Shared Files/share/two_macs_pipeline.py' \"\$HOME/AstroFlow/pipelines/\"
    open --env ASTROFLOW_MOCK_TOOLS=1 -a /Applications/AstroFlow.app
fi"
    urls+=("http://$ip:8000")
    hosts+=("$h")
done

# The file-syncing service: each Mac's folder with its copy here, and the
# two copies here with each other. The folder is on each Mac's own disk
# because a folder of this machine mounted into a VM is no sync client's
# folder: a file replaced here stays, in the VM, the file it was.
export TWO_MACS_SSH="${key[*]}"
kept_alike() {
    /usr/bin/python3 "$repo/app/two_macs_sync.py" "$1" "$2" &
    syncpids+=($!)
}
kept_alike "$tmp/ana-sharing" "$tmp/ben-sharing"
kept_alike "$tmp/ana-sharing" "${hosts[0]}:$home/sharing"
kept_alike "$tmp/ben-sharing" "${hosts[1]}:$home/sharing"

echo "==> one mosaic"
rc=0
/usr/bin/python3 -u "$repo/app/two_macs_check.py" "$sha" "${urls[@]}" "$tmp/ana-sharing" "$tmp/ben-sharing" | tee "$tmp/check.out" || rc=1
logs=${TWO_MACS_LOGS:-$repo/app/dist/two-macs-logs}
mkdir -p "$logs"
for i in 0 1; do
    who=$([ $i = 0 ] && echo ana || echo ben)
    scp -q "${key[@]}" "admin@$(echo "${urls[$i]}" | sed "s,http://,,; s,:8000,,"):Library/Logs/AstroFlow/AstroFlow.log" "$logs/$who.log" 2>/dev/null || true
done
[ $rc = 0 ] || { echo "FAIL: see $logs"; exit 1; }
[ -z "${TWO_MACS_HANDS:-}" ] || exit 0
# From the two Macs' own logs: who made each image of the mosaic. Taking
# turns, Ben made them all and Ana took every one from the folder. Carting
# together (TWO_MACS_TOGETHER), each was made by one of the two, never both.
/usr/bin/python3 - "$tmp/check.out" "$logs/ana.log" "$logs/ben.log" <<'PY'
import json, sys
found = json.loads(open(sys.argv[1]).read().splitlines()[-1])
made = found["of_the_mosaic"]
logs = {who: open(path, errors="replace").read().splitlines() for who, path in zip(("Ana", "Ben"), sys.argv[2:])}
took = {who: {line.split("### shared: took ")[1].split()[0] for line in log if "### shared: took " in line}
        for who, log in logs.items()}
# An image lies at <step>/<call hash>.<ext>: the step that makes it, run here, is a miss under that name.
# (A step that only writes a plate solution beside an image it was given is not.)
miss = {m: "op={} call_hash={} outcome=miss".format(*m.rsplit(".", 1)[0].split("/")) for m in made}
by = {who: {m for m in made if any(miss[m] in line for line in log)} for who, log in logs.items()}
if found.get("together"):
    twice, nobody = by["Ana"] & by["Ben"], set(made) - by["Ana"] - by["Ben"]
    print(f"Of the mosaic's {len(made)} images Ana made {len(by['Ana'] - twice)} and Ben {len(by['Ben'] - twice)}; "
          f"{len(twice)} were made by both; Ana took {len(took['Ana'] & set(made))} from the folder and Ben {len(took['Ben'] & set(made))}")
    for m in sorted(twice):
        print(f"  made twice: {m}")
    sys.exit(1 if twice or nobody else 0)
print(f"Ana took {len(took['Ana'] & set(made))} of the mosaic's {len(made)} images from the folder and made {len(by['Ana'])} herself")
sys.exit(1 if by["Ana"] or set(made) - took["Ana"] else 0)
PY
echo "Two Macs, one sharing folder, one mosaic ($sha)."
