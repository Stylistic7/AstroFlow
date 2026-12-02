#!/bin/bash
# An AstroFlow release: both installers built from HEAD, each smoke-tested in a
# clean VM, then published into installers/ (its README.md is written by hand).
# Builds in throwaway worktrees, one per build, never the live checkout (each
# build rebuilds the frontend in place). The Windows build takes hours in its
# VM and the macOS build minutes on the host, so they run side by side, and a
# host-side failure shows within the first half hour; the tests then run one
# VM at a time (the two test VMs together would take 48 of the Studio's 64 GB
# from the app).
#
#   app/release.sh
#
# Needs: the UTM VMs "Windows Build" (builds, see app/windows/build_in_vm.sh)
# and "Windows" (tests; its desktop signs in by itself at boot, which the tray
# app needs); each is shut down the moment its phase ends, never suspended,
# since a VM, even paused, keeps its memory from the app; the tart VM
# astroflow-clean; ~/.ssh/astroflow_vm in all three. Both test VMs keep
# a small library and a cart, so each smoke check runs a real pass: six RC71
# e308 Pane 17 H frames in ~/Pictures/AstroFlow/Raw, and target 4c593d16 on
# "OSS Stack + OSS Mosaic" in the cart. Neither VM has Siril or RC Astro, which
# users install, so the pass stops at the RC Astro ops and the check expects
# that (app/smoke_check.py TOOL_OPS). Also the Windows
# inputs in ~/Projects/AstroFlow-build-inputs; Homebrew's astrometry-net and vips at
# app/homebrew.lock's versions. About 4.5 h (the Windows build is most of it:
# Inno Setup compiles under emulation), 40 GB of disk and much of the RAM:
# run it while the graph is quiet.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
[ -z "$(git status --porcelain)" ] || { echo "commit first: a release is HEAD"; exit 1; }
sha=$(git rev-parse HEAD)
version=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
free=$(df -k "$HOME" | tail -1 | awk '{print int($4 / 1048576)}')
[ "$free" -ge 40 ] || { echo "only $free GB free; a release needs about 40"; exit 1; }
utm=/Applications/UTM.app/Contents/MacOS/utmctl
tart=~/Applications/tart.app/Contents/MacOS/tart
# The reference data a first start fetches (core/refdata), staged into each test VM
# from this machine's copies so the smoke tests measure the app, not the network.
index_src=${ASTROMETRY_INDEX:-/Volumes/AstroProcessed/astrometry-net}
gaia_src=${GAIA_CATALOG:-/Volumes/AstroProcessed/Catalogs/GaiaXP/gaia_xp}
stage_refdata() {   # $1: the folder to fill, laid out as the app's data folder
    local sha size path url src   # the manifest's columns, never the script's own sha
    while IFS=$'\t' read -r sha size path url; do
        case $sha in \#*|'') continue;; esac
        case $path in
            astrometry-index/*) src=$index_src/${path#astrometry-index/};;
            gaia_xp/*) src=$gaia_src/${path#gaia_xp/};;
        esac
        mkdir -p "$1/${path%/*}" && cp -c "$src" "$1/$path"
    done < "$wt/core/refdata/manifest.txt"
}
key=(-i "$HOME/.ssh/astroflow_vm" -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30
     -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)
tmp=$(cd "$(mktemp -d)" && pwd -P)   # resolved: build_app.sh compares real paths
wt=$tmp/tree        # the macOS build's tree
wtw=$tmp/windows    # the Windows build's
winpid=             # the Windows build, once it runs in the background
kill_tree() { local p; for p in $(pgrep -P "$1"); do kill_tree "$p"; done; kill "$1" 2>/dev/null || true; }
cleanup() {
    [ -z "$winpid" ] || kill_tree "$winpid"
    "$tart" stop astroflow-clean >/dev/null 2>&1 || true
    "$utm" stop Windows >/dev/null 2>&1 || true
    "$utm" stop "Windows Build" >/dev/null 2>&1 || true
    git -C "$repo" worktree remove --force "$wt" 2>/dev/null || true
    git -C "$repo" worktree remove --force "$wtw" 2>/dev/null || true
    rm -rf "$tmp"
}
trap cleanup EXIT
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach -q "$wt" HEAD
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach -q "$wtw" HEAD
frame=$wt/app/windows/test/frame_bin4.fit
check=$wt/app/smoke_check.py

vm_up() {   # a UTM VM's address, once it answers ssh
    "$utm" start "$1" >/dev/null 2>&1 || true
    for _ in $(seq 1 90); do
        ip=$("$utm" ip-address "$1" 2>/dev/null | grep -E '^192\.168\.64\.' | head -1 || true)
        if [ -n "$ip" ] && ssh "${key[@]}" -o ConnectTimeout=5 "$ip" hostname >/dev/null 2>&1; then
            echo "$ip"; return
        fi
        sleep 5
    done
    echo "$1 never answered ssh" >&2; return 1
}

vm_down() {   # a UTM VM shut down, and not before: the app gets the Mac's memory back
    ssh "${key[@]}" "$2" 'shutdown /s /t 0' >/dev/null 2>&1 || true
    for _ in $(seq 1 24); do
        "$utm" list | grep -qE "stopped +$1\$" && return
        sleep 5
    done
    "$utm" stop "$1" >/dev/null 2>&1 || true
}

desktop() { ssh "${key[@]}" "$1" '(Get-Process explorer -ErrorAction SilentlyContinue | Select-Object -First 1).SessionId' | grep -q .; }
# The "Windows" VM's address with its desktop signed in (the tray app needs
# one). Signed out, as after a host reboot, it reboots into its automatic sign-in.
desktop_up() {
    local ip
    ip=$(vm_up Windows)
    if ! desktop "$ip"; then
        echo "    the \"Windows\" VM is signed out: rebooting it" >&2
        ssh "${key[@]}" "$ip" 'shutdown /r /t 0' || true
        for _ in $(seq 1 24); do
            ssh "${key[@]}" -o ConnectTimeout=5 "$ip" hostname >/dev/null 2>&1 || break
            sleep 5
        done
        ip=$(vm_up Windows)
        for _ in $(seq 1 24); do
            desktop "$ip" && break
            sleep 5
        done
        desktop "$ip" || { echo "FAIL: the \"Windows\" VM did not sign in by itself after a reboot" >&2; return 1; }
    fi
    echo "$ip"
}
echo "==> AstroFlow $version (${sha:0:8}): preflight"
tip=$(desktop_up)
vm_down Windows "$tip"

echo "==> Windows build, in the background (its lines are marked [windows])"
(
    bip=$(vm_up "Windows Build")
    (cd "$wtw" && app/windows/build_in_vm.sh "$bip")
    vm_down "Windows Build" "$bip"
) > >(while IFS= read -r line; do echo "    [windows] $line"; done) 2>&1 &
winpid=$!
win=$wtw/installers/AstroFlow-Setup-$version-windows

echo "==> macOS build"
(cd "$wt" && nice -n 15 bash app/build_app.sh)
dmg=$wt/app/dist/AstroFlow-$version.dmg
if ! cmp -s "$wt/app/homebrew.lock" "$repo/app/homebrew.lock"; then
    cp "$wt/app/homebrew.lock" "$repo/app/homebrew.lock"
    echo "app/homebrew.lock changed (HOMEBREW_LOCK_UPDATE=1): commit it"
fi

echo "==> waiting for the Windows build"
wait "$winpid" || { echo "FAIL: the Windows build failed; see its [windows] lines"; exit 1; }
winpid=

echo "==> macOS test (tart astroflow-clean)"
share=$tmp/share
mkdir "$share"
cp -c "$dmg" "$frame" "$share/"
stage_refdata "$share/refdata"
"$tart" run --no-graphics --dir="share:$share" astroflow-clean >/dev/null 2>&1 &
mip=$("$tart" ip astroflow-clean --wait 300)
mh=admin@$mip
until ssh "${key[@]}" -o ConnectTimeout=5 "$mh" true 2>/dev/null; do sleep 5; done
# An upgrade in place, as a user's would be. The old app is quit twice: at
# login macOS reopens an app that was running when the VM stopped, and one
# reopened after the only quit left `open` raising that stale launcher, with
# no server behind it (2026-11-08).
# A first start with no role file asks the user head-or-worker (app/AstroFlow.py);
# the smoke test answers in advance: this install is the head.
ssh "${key[@]}" "$mh" "set -e; quit() { pkill -f '[A]stroFlow.app' || true; sleep 3; }
until pgrep -xq Dock; do sleep 2; done
quit; rm -rf /Applications/AstroFlow.app
hdiutil attach -nobrowse -quiet '/Volumes/My Shared Files/share/AstroFlow-$version.dmg'
ditto /Volumes/AstroFlow/AstroFlow.app /Applications/AstroFlow.app; hdiutil detach -quiet /Volumes/AstroFlow
d=\"\$HOME/Library/Application Support/AstroFlow\"; rm -rf \"\$d/refdata\"; mkdir -p \"\$d\"
cp -R '/Volumes/My Shared Files/share/refdata' \"\$d/refdata\"
quit; printf head > \"\$d/role\"; open -a /Applications/AstroFlow.app"
/usr/bin/python3 "$check" "http://$mip:8000" "$sha"
ssh "${key[@]}" "$mh" "set -e; R=/Applications/AstroFlow.app/Contents/Resources; t=\$(mktemp -d); mkdir \$t/tmp
cp '/Volumes/My Shared Files/share/${frame##*/}' \$t/frame.fits
printf 'inparallel\ncpulimit 300\nadd_path %s\nautoindex\n' \"\$HOME/Library/Application Support/AstroFlow/refdata/astrometry-index\" > \$t/an.cfg
PATH=\$R/tools/bin:\$R/python/bin:/usr/bin:/bin solve-field --config \$t/an.cfg --fits-image --overwrite --no-plots --new-fits none --tweak-order 2 --crpix-center --cpulimit 300 --objs 1000 --scale-units degwidth --scale-low 4 --scale-high 8 --temp-dir \$t/tmp \$t/frame.fits | grep 'solved with'
test -f \$t/frame.solved"
echo "ok  the bundled solver solves the test frame"
# Down before the Windows VM starts: beside a running tart VM a UTM VM comes
# up on a second shared subnet (192.168.65), which Windows takes for a new,
# Public network, where its sshd rule (Private) does not apply (2026-11-18).
"$tart" stop astroflow-clean >/dev/null 2>&1 || true
for _ in $(seq 1 12); do "$tart" list 2>/dev/null | grep -qE 'astroflow-clean .*stopped$' && break; sleep 5; done

echo "==> Windows test (the \"Windows\" VM)"
tip=$(desktop_up)
th=$tip
cat > "$tmp/install.ps1" <<'EOF'
Get-Process pythonw, python, raylet, gcs_server -ErrorAction SilentlyContinue | Stop-Process -Force
$exe = Get-ChildItem C:\AstroFlow-release\AstroFlow-Setup-*.exe | Select-Object -First 1
$p = Start-Process -Wait -PassThru $exe.FullName -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/LOG=C:\AstroFlow-release\install.log"
Set-Content C:\AstroFlow-release\install.exit $p.ExitCode
EOF
cat > "$tmp/launch.ps1" <<'EOF'
# The reference data in place, as a first start would have fetched it; then, as
# the Start menu shortcut does, the tray launcher on the bundled Python.
$rd = "$env:LOCALAPPDATA\AstroFlow\refdata"
if (Test-Path $rd) { Remove-Item -Recurse -Force $rd }
New-Item -ItemType Directory -Force (Split-Path $rd) | Out-Null
Copy-Item -Recurse C:\AstroFlow-release\refdata $rd
# A first start with no role file asks head-or-worker (app/windows/AstroFlow.pyw);
# the smoke test answers in advance: this install is the head.
Set-Content "$env:LOCALAPPDATA\AstroFlow\role" head -NoNewline
Start-Process -FilePath "C:\Program Files\AstroFlow\python\pythonw.exe" `
    -ArgumentList "`"C:\Program Files\AstroFlow\AstroFlow\app\windows\AstroFlow.pyw`"" `
    -WorkingDirectory "C:\Program Files\AstroFlow\AstroFlow\core"
EOF
ssh "${key[@]}" "$th" 'if (Test-Path C:\AstroFlow-release) { Remove-Item -Recurse -Force C:\AstroFlow-release }; New-Item -ItemType Directory C:\AstroFlow-release | Out-Null'
scp -q "${key[@]}" "$win"/AstroFlow-Setup-* "$tmp/install.ps1" "$tmp/launch.ps1" "$th:C:/AstroFlow-release/"
scp -q "${key[@]}" "$frame" "$th:C:/AstroFlow-release/frame.fits"
scp -q -r "${key[@]}" "$share/refdata" "$th:C:/AstroFlow-release/refdata"
# Detached and elevated (an ssh session's children die with it); the launch in
# the logged-in desktop session (/it), where the tray icon lives.
ssh "${key[@]}" "$th" 'schtasks /create /tn AstroFlowInstall /tr "powershell -NoProfile -ExecutionPolicy Bypass -File C:\AstroFlow-release\install.ps1" /sc once /st 00:00 /rl highest /ru SYSTEM /f | Out-Null; schtasks /run /tn AstroFlowInstall | Out-Null'
until ssh "${key[@]}" "$th" 'Test-Path C:\AstroFlow-release\install.exit' | grep -q True; do sleep 20; done
got=$(ssh "${key[@]}" "$th" '(Get-Content C:\AstroFlow-release\install.exit) + " " + (Get-Content "C:\Program Files\AstroFlow\AstroFlow\RELEASE")' | tr -d '\r')
[ "$got" = "0 $sha" ] || { echo "FAIL: Windows install: exit and RELEASE are '$got'"; exit 1; }
echo "ok  installed $sha"
ssh "${key[@]}" "$th" 'schtasks /create /tn AstroFlowLaunch /tr "powershell -WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -File C:\AstroFlow-release\launch.ps1" /sc once /st 00:00 /it /f | Out-Null; schtasks /run /tn AstroFlowLaunch | Out-Null'
/usr/bin/python3 "$check" "http://$tip:8000" "$sha"
ssh "${key[@]}" "$th" '$app = "C:\Program Files\AstroFlow"; $t = "C:\AstroFlow-release"
New-Item -ItemType Directory -Force "$t\tmp" | Out-Null
("inparallel", "cpulimit 300", ("add_path " + $env:LOCALAPPDATA.Replace([char]92, [char]47) + "/AstroFlow/refdata/astrometry-index"), "autoindex", "") -join "`n" | Set-Content "$t\an.cfg" -NoNewline
$env:Path = "$app\tools\solve-field\bin;$app\python;C:\Windows\System32;C:\Windows"
$env:ASTROFLOW_PYTHON = "$app\python\python.exe"; $env:CYGWIN = "nodosfilewarning"
solve-field.exe --config C:/AstroFlow-release/an.cfg --fits-image --overwrite --no-plots --new-fits none --tweak-order 2 --crpix-center --cpulimit 300 --objs 1000 --scale-units degwidth --scale-low 4 --scale-high 8 --temp-dir C:/AstroFlow-release/tmp C:/AstroFlow-release/frame.fits | Select-String "solved with"
if (-not (Test-Path "$t\frame.solved")) { throw "the installed solver did not solve the test frame" }'
echo "ok  the installed solver solves the test frame"
vm_down Windows "$tip"

echo "==> publish"
out=$repo/installers
mkdir -p "$out"
(cd "$win" && zip -q -0 "$out/.windows.zip.part" AstroFlow-Setup-*)
mv -f "$out/.windows.zip.part" "$out/AstroFlow-Setup-$version-windows.zip"
mv -f "$dmg" "$out/AstroFlow-$version.dmg"
rsync -a --delete "$wt/app/dist/sources/" "$out/AstroFlow-$version-sources/"
# tar records owner names; the public archive carries none of this account's.
tar --uid 0 --gid 0 --uname root --gname wheel -cf "$out/AstroFlow-$version-sources.tar" -C "$out" "AstroFlow-$version-sources"
(cd "$out" && shasum -a 256 "AstroFlow-$version.dmg" "AstroFlow-Setup-$version-windows.zip" "AstroFlow-$version-sources.tar" > SHA256SUMS)
ls -la "$out"
echo "Released $sha: both installers built and smoke-tested. Update installers/README.md."
