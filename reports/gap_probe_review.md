# Gap-Execution Fixed Official MapProbe — Review Package for Approval

- **Prepared:** `2026-12-28 04:47:27 IST` (`2026-12-27T23:17:27Z`)
- **Branch / Worktree:** `next-steps` (`/home/aarnav/attjep-next`) — main repo `/home/aarnav/attjep` (`main` at `e8fd2b0`) and running jobs are **100% untouched**.
- **Nothing is armed.** `logs/OVERNIGHT_HALT` does NOT exist. The queue will only be touched if `approvals/gap_probe.approved` is pushed to `origin/next-steps` before `2026-12-28 07:30:00 IST` (`02:00:00 UTC`) with **both** exact SHA-256 hashes below.

## Approval / Rejection Instructions (for Claude via GitHub)

### Exact Script SHA-256 Hashes
```text
4c31a6f920b0d94651a44c770635dd31f7c1a4d4ca0167f6ab93b0cb6832a926  scripts/mm_gap_probe.sh
42d408e49de6df381600cb86204cf52ac82bbe789d2234633dfe084eb94af1bc  scripts/mm_gap_arm_watcher.sh
```

- **To APPROVE:** push `approvals/gap_probe.approved` to `origin/next-steps` containing both exact lines above (either `sha256sum` format, `key: value`, or JSON mapping both filenames to their 64-hex SHA-256).
- **To REJECT:** push `approvals/gap_probe.rejected` to `origin/next-steps` (any content/reason). The watcher will log it, push status to `reports/gap_probe_status.md`, and exit cleanly without touching anything.
- **No action by `07:30 IST` (`02:00 UTC`):** the watcher times out and exits without touching anything; the PC queue continues uninterrupted into `Bh:1, E:2, Bh:2`.

---

## Step 1 — Live Process Tree, Environment, and `logs/` Marker Snapshot

Full raw JSON (including complete redacted `/proc/<pid>/environ` and all 75 entries in `/home/aarnav/attjep/logs/`): [`reports/live_queue_snapshot.json`](live_queue_snapshot.json) (captured `2026-12-28 04:42:08 IST` / `2026-12-27T23:12:08.095162+00:00`).

### Running Processes (`/proc`)
- **PID `167404`** (PPID `1215`, State `S (sleeping)`)
  - `cwd`: `/home/aarnav/attjep`
  - `cmdline`: `['bash', 'scripts/mm_stop_after_seed0.sh', '--run-seed0-post']`
  - key `environ`: `{"HOME": "/home/aarnav", "PATH": "/home/aarnav/.gemini/antigravity-cli/bin:/home/aarnav/.local/bin:/home/aarnav/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/usr/lib/wsl/lib:/mnt/c/Python314/Scripts/:/mnt/c/Python314/:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/bin:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/libnvvp:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/libnvvp:/mnt/c/Python310/Scripts/:/mnt/c/Python310/:/mnt/c/Program Files (x86)/Common Files/Intel/Shared Libraries/redist/intel64/compiler:/mnt/c/Program Files/Common Files/Oracle/Java/javapath:/mnt/c/Program Files/Eclipse Adoptium/jre-17.0.11.9-hotspot/bin:/mnt/e/vmware/bin/:/mnt/c/ProgramData/Oracle/Java/javapath:/mnt/c/Program Files (x86)/Razer Chroma SDK/bin:/mnt/c/Program Files/Razer Chroma SDK/bin:/mnt/c/Program Files (x86)/Razer/ChromaBroadcast/bin:/mnt/c/Program Files/Razer/ChromaBroadcast/bin:/mnt/c/Windows/system32:/mnt/c/Windows:/mnt/c/Windows/System32/Wbem:/mnt/c/Windows/System32/WindowsPowerShell/v1.0/:/mnt/c/Windows/System32/OpenSSH/:/mnt/c/Program Files (x86)/NVIDIA Corporation/PhysX/Common:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/mnt/c/Windows/system32/config/systemprofile/AppData/Local/Microsoft/WindowsApps:/mnt/c/Program Files/dotnet/:/mnt/c/WINDOWS/system32:/mnt/c/WINDOWS:/mnt/c/WINDOWS/System32/Wbem:/mnt/c/WINDOWS/System32/WindowsPowerShell/v1.0/:/mnt/c/WINDOWS/System32/OpenSSH/:/mnt/c/ProgramData/chocolatey/bin:/mnt/c/Program Files/Git/cmd:/mnt/c/Program Files/NVIDIA Corporation/Nsight Compute 2022.3.0/:/mnt/c/Program Files/NVIDIA Corporation/NVIDIA App/NvDLISR:/mnt/c/Program Files/Calibre2/:/mnt/c/Program Files/CMake/bin:/mnt/c/Program Files/nodejs/:/mnt/c/Program Files/WSL/:/mnt/c/Users/AORUS/.cargo/bin:/mnt/c/Users/AORUS/AppData/Local/Programs/Python/Python311/Scripts/:/mnt/c/Users/AORUS/AppData/Local/Programs/Python/Python311/:/mnt/c/Ruby33-x64/bin:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/mnt/c/Users/AORUS/AppData/Local/Programs/Microsoft VS Code/bin:/mnt/c/Users/AORUS/.dotnet/tools:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WinGet/Packages/yt-dlp.yt-dlp_Microsoft.Winget.Source_8wekyb3d8bbwe:/mnt/c/Users/AORUS/AppData/Local/spicetify:/mnt/c/Users/AORUS/AppData/Roaming/Python/Python310/Scripts:/mnt/c/Users/AORUS/AppData/Roaming/npm:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WinGet/Packages/Fastfetch-cli.Fastfetch_Microsoft.Winget.Source_8wekyb3d8bbwe:/mnt/c/Users/AORUS/AppData/Local/Programs/Ollama:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/snap/bin", "PWD": "/home/aarnav/attjep", "USER": "aarnav"}`
- **PID `207497`** (PPID `167404`, State `S (sleeping)`)
  - `cwd`: `/home/aarnav/attjep`
  - `cmdline`: `['bash', 'scripts/mm_seed0_post.sh']`
  - key `environ`: `{"HOME": "/home/aarnav", "PATH": "/home/aarnav/.gemini/antigravity-cli/bin:/home/aarnav/.local/bin:/home/aarnav/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/usr/lib/wsl/lib:/mnt/c/Python314/Scripts/:/mnt/c/Python314/:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/bin:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/libnvvp:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/libnvvp:/mnt/c/Python310/Scripts/:/mnt/c/Python310/:/mnt/c/Program Files (x86)/Common Files/Intel/Shared Libraries/redist/intel64/compiler:/mnt/c/Program Files/Common Files/Oracle/Java/javapath:/mnt/c/Program Files/Eclipse Adoptium/jre-17.0.11.9-hotspot/bin:/mnt/e/vmware/bin/:/mnt/c/ProgramData/Oracle/Java/javapath:/mnt/c/Program Files (x86)/Razer Chroma SDK/bin:/mnt/c/Program Files/Razer Chroma SDK/bin:/mnt/c/Program Files (x86)/Razer/ChromaBroadcast/bin:/mnt/c/Program Files/Razer/ChromaBroadcast/bin:/mnt/c/Windows/system32:/mnt/c/Windows:/mnt/c/Windows/System32/Wbem:/mnt/c/Windows/System32/WindowsPowerShell/v1.0/:/mnt/c/Windows/System32/OpenSSH/:/mnt/c/Program Files (x86)/NVIDIA Corporation/PhysX/Common:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/mnt/c/Windows/system32/config/systemprofile/AppData/Local/Microsoft/WindowsApps:/mnt/c/Program Files/dotnet/:/mnt/c/WINDOWS/system32:/mnt/c/WINDOWS:/mnt/c/WINDOWS/System32/Wbem:/mnt/c/WINDOWS/System32/WindowsPowerShell/v1.0/:/mnt/c/WINDOWS/System32/OpenSSH/:/mnt/c/ProgramData/chocolatey/bin:/mnt/c/Program Files/Git/cmd:/mnt/c/Program Files/NVIDIA Corporation/Nsight Compute 2022.3.0/:/mnt/c/Program Files/NVIDIA Corporation/NVIDIA App/NvDLISR:/mnt/c/Program Files/Calibre2/:/mnt/c/Program Files/CMake/bin:/mnt/c/Program Files/nodejs/:/mnt/c/Program Files/WSL/:/mnt/c/Users/AORUS/.cargo/bin:/mnt/c/Users/AORUS/AppData/Local/Programs/Python/Python311/Scripts/:/mnt/c/Users/AORUS/AppData/Local/Programs/Python/Python311/:/mnt/c/Ruby33-x64/bin:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/mnt/c/Users/AORUS/AppData/Local/Programs/Microsoft VS Code/bin:/mnt/c/Users/AORUS/.dotnet/tools:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WinGet/Packages/yt-dlp.yt-dlp_Microsoft.Winget.Source_8wekyb3d8bbwe:/mnt/c/Users/AORUS/AppData/Local/spicetify:/mnt/c/Users/AORUS/AppData/Roaming/Python/Python310/Scripts:/mnt/c/Users/AORUS/AppData/Roaming/npm:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WinGet/Packages/Fastfetch-cli.Fastfetch_Microsoft.Winget.Source_8wekyb3d8bbwe:/mnt/c/Users/AORUS/AppData/Local/Programs/Ollama:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/snap/bin", "PWD": "/home/aarnav/attjep", "USER": "aarnav"}`
- **PID `214868`** (PPID `207497`, State `S (sleeping)`)
  - `cwd`: `/home/aarnav/attjep`
  - `cmdline`: `['.venv/bin/python', '-m', 'pilot_mm.queue', '--jobs', 'E:1,Bh:1,E:2,Bh:2', '--max_seed', '0', '--allow_e_bh_seeds_1_2', '--lm', '0', '--steps', '50000', '--parallel', '1', '--out', 'runs_mm', '--logs', 'logs/runs_mm', '--post', '.venv/bin/python -m pilot_mm.test_eval {run} --judge runs_mm/judge_plateau/judge.pt --out results/mm_test']`
  - key `environ`: `{"HOME": "/home/aarnav", "PATH": "/home/aarnav/.gemini/antigravity-cli/bin:/home/aarnav/.local/bin:/home/aarnav/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/usr/lib/wsl/lib:/mnt/c/Python314/Scripts/:/mnt/c/Python314/:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/bin:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/libnvvp:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/libnvvp:/mnt/c/Python310/Scripts/:/mnt/c/Python310/:/mnt/c/Program Files (x86)/Common Files/Intel/Shared Libraries/redist/intel64/compiler:/mnt/c/Program Files/Common Files/Oracle/Java/javapath:/mnt/c/Program Files/Eclipse Adoptium/jre-17.0.11.9-hotspot/bin:/mnt/e/vmware/bin/:/mnt/c/ProgramData/Oracle/Java/javapath:/mnt/c/Program Files (x86)/Razer Chroma SDK/bin:/mnt/c/Program Files/Razer Chroma SDK/bin:/mnt/c/Program Files (x86)/Razer/ChromaBroadcast/bin:/mnt/c/Program Files/Razer/ChromaBroadcast/bin:/mnt/c/Windows/system32:/mnt/c/Windows:/mnt/c/Windows/System32/Wbem:/mnt/c/Windows/System32/WindowsPowerShell/v1.0/:/mnt/c/Windows/System32/OpenSSH/:/mnt/c/Program Files (x86)/NVIDIA Corporation/PhysX/Common:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/mnt/c/Windows/system32/config/systemprofile/AppData/Local/Microsoft/WindowsApps:/mnt/c/Program Files/dotnet/:/mnt/c/WINDOWS/system32:/mnt/c/WINDOWS:/mnt/c/WINDOWS/System32/Wbem:/mnt/c/WINDOWS/System32/WindowsPowerShell/v1.0/:/mnt/c/WINDOWS/System32/OpenSSH/:/mnt/c/ProgramData/chocolatey/bin:/mnt/c/Program Files/Git/cmd:/mnt/c/Program Files/NVIDIA Corporation/Nsight Compute 2022.3.0/:/mnt/c/Program Files/NVIDIA Corporation/NVIDIA App/NvDLISR:/mnt/c/Program Files/Calibre2/:/mnt/c/Program Files/CMake/bin:/mnt/c/Program Files/nodejs/:/mnt/c/Program Files/WSL/:/mnt/c/Users/AORUS/.cargo/bin:/mnt/c/Users/AORUS/AppData/Local/Programs/Python/Python311/Scripts/:/mnt/c/Users/AORUS/AppData/Local/Programs/Python/Python311/:/mnt/c/Ruby33-x64/bin:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/mnt/c/Users/AORUS/AppData/Local/Programs/Microsoft VS Code/bin:/mnt/c/Users/AORUS/.dotnet/tools:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WinGet/Packages/yt-dlp.yt-dlp_Microsoft.Winget.Source_8wekyb3d8bbwe:/mnt/c/Users/AORUS/AppData/Local/spicetify:/mnt/c/Users/AORUS/AppData/Roaming/Python/Python310/Scripts:/mnt/c/Users/AORUS/AppData/Roaming/npm:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WinGet/Packages/Fastfetch-cli.Fastfetch_Microsoft.Winget.Source_8wekyb3d8bbwe:/mnt/c/Users/AORUS/AppData/Local/Programs/Ollama:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/snap/bin", "PWD": "/home/aarnav/attjep", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "USER": "aarnav"}`
- **PID `214869`** (PPID `214868`, State `S (sleeping)`)
  - `cwd`: `/home/aarnav/attjep`
  - `cmdline`: `['/home/aarnav/attjep/.venv/bin/python', '-m', 'pilot_mm.train', '--variant', 'E', '--seed', '1', '--steps', '50000', '--lm', '0', '--out', 'runs_mm']`
  - key `environ`: `{"HOME": "/home/aarnav", "PATH": "/home/aarnav/.gemini/antigravity-cli/bin:/home/aarnav/.local/bin:/home/aarnav/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/usr/lib/wsl/lib:/mnt/c/Python314/Scripts/:/mnt/c/Python314/:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/bin:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8/libnvvp:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin:/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/libnvvp:/mnt/c/Python310/Scripts/:/mnt/c/Python310/:/mnt/c/Program Files (x86)/Common Files/Intel/Shared Libraries/redist/intel64/compiler:/mnt/c/Program Files/Common Files/Oracle/Java/javapath:/mnt/c/Program Files/Eclipse Adoptium/jre-17.0.11.9-hotspot/bin:/mnt/e/vmware/bin/:/mnt/c/ProgramData/Oracle/Java/javapath:/mnt/c/Program Files (x86)/Razer Chroma SDK/bin:/mnt/c/Program Files/Razer Chroma SDK/bin:/mnt/c/Program Files (x86)/Razer/ChromaBroadcast/bin:/mnt/c/Program Files/Razer/ChromaBroadcast/bin:/mnt/c/Windows/system32:/mnt/c/Windows:/mnt/c/Windows/System32/Wbem:/mnt/c/Windows/System32/WindowsPowerShell/v1.0/:/mnt/c/Windows/System32/OpenSSH/:/mnt/c/Program Files (x86)/NVIDIA Corporation/PhysX/Common:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/mnt/c/Windows/system32/config/systemprofile/AppData/Local/Microsoft/WindowsApps:/mnt/c/Program Files/dotnet/:/mnt/c/WINDOWS/system32:/mnt/c/WINDOWS:/mnt/c/WINDOWS/System32/Wbem:/mnt/c/WINDOWS/System32/WindowsPowerShell/v1.0/:/mnt/c/WINDOWS/System32/OpenSSH/:/mnt/c/ProgramData/chocolatey/bin:/mnt/c/Program Files/Git/cmd:/mnt/c/Program Files/NVIDIA Corporation/Nsight Compute 2022.3.0/:/mnt/c/Program Files/NVIDIA Corporation/NVIDIA App/NvDLISR:/mnt/c/Program Files/Calibre2/:/mnt/c/Program Files/CMake/bin:/mnt/c/Program Files/nodejs/:/mnt/c/Program Files/WSL/:/mnt/c/Users/AORUS/.cargo/bin:/mnt/c/Users/AORUS/AppData/Local/Programs/Python/Python311/Scripts/:/mnt/c/Users/AORUS/AppData/Local/Programs/Python/Python311/:/mnt/c/Ruby33-x64/bin:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/mnt/c/Users/AORUS/AppData/Local/Programs/Microsoft VS Code/bin:/mnt/c/Users/AORUS/.dotnet/tools:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WinGet/Packages/yt-dlp.yt-dlp_Microsoft.Winget.Source_8wekyb3d8bbwe:/mnt/c/Users/AORUS/AppData/Local/spicetify:/mnt/c/Users/AORUS/AppData/Roaming/Python/Python310/Scripts:/mnt/c/Users/AORUS/AppData/Roaming/npm:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WinGet/Packages/Fastfetch-cli.Fastfetch_Microsoft.Winget.Source_8wekyb3d8bbwe:/mnt/c/Users/AORUS/AppData/Local/Programs/Ollama:/mnt/c/Users/AORUS/AppData/Local/Microsoft/WindowsApps:/snap/bin", "PWD": "/home/aarnav/attjep", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "USER": "aarnav"}`

### Current `E s1` Progress & Disk
- `mm_E_s1`: step `17,100 / 50,000` at `04:42 IST` (`0.349 sec/step`, started `03:03 IST`), VRAM `4,327 MiB`.
- Free disk: `C:` = **`30.86 GiB`** (threshold `25.0 GiB`), Linux repo fs = `820.51 GiB`. Fixed MapProbe writes only 9 JSON files + 1 markdown table (`< 0.1 MiB` total; state pools stay in CPU RAM).

### Current Marker State (`/home/aarnav/attjep/logs/`)
| Marker | Current State |
|---|---|
| `logs/PAUSE_GRID` | PRESENT |
| `logs/ALLOW_MM_E_BH_SEEDS_1_2` | PRESENT |
| `logs/ALLOW_MM_SEEDS_1_2` | absent |
| `logs/OVERNIGHT_HALT` | absent |
| `logs/mm_seed0_post.done` | PRESENT |
| `logs/mm_e_bh_seeds12.done` | absent |
| `logs/mm_overnight.done` | absent |

---

## Step 2 — Exact Behavior When `logs/OVERNIGHT_HALT` Exists After `E s1`

### 2.1 `pilot_mm/queue.py` (PID `214868`)
- `E s1` (PID `214869`) is **not** interrupted: it finishes step 50,000, saves `ckpt_final.pt` + `train_done.json`, deletes `ckpt_latest.pt`, and exits `0`.
- `queue.py:124` runs `post("mm_E_s1")` (`test_eval`), writing `results/mm_test/mm_E_s1.json` and `runs_mm/mm_E_s1/post_done`.
- On the next iteration of the dispatch loop (`pilot_mm/queue.py:72-75`):
```python
    while pending or running:
        while pending and len(running) < a.parallel:
            if os.path.exists("logs/OVERNIGHT_HALT"):
                print(f"[{time.strftime('%H:%M:%S')}] HALTED: logs/OVERNIGHT_HALT present (no new jobs started)", flush=True)
                pending.clear()
                break
```
- `pending` (`[("Bh", 1), ("E", 2), ("Bh", 2)]`) is cleared, `running` is empty, `failed` is empty, so `queue.py:127` exits **`0`** without starting `Bh:1`. It creates/deletes **no** files in `logs/`.

### 2.2 `scripts/mm_seed0_post.sh` (PID `207497`)
- Because `pilot_mm.queue` exited `0`, `mm_seed0_post.sh` continues immediately into lines `90–103`:
```bash
  rm -f logs/ALLOW_MM_E_BH_SEEDS_1_2
  touch logs/mm_e_bh_seeds12.done
  echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] E_BH_SEEDS_1_2_DONE" | tee -a logs/mm_seed0_post.log
fi

# 5. Final tables (with 3-seed paired E-real vs Bh mean ± std & >1 pp verdict), STATUS_MORNING.md, then STOP
$PY scripts/mm_test_table.py > /dev/null
$PY scripts/mm_probe_table.py > /dev/null
bash scripts/refresh_reports.sh
touch logs/mm_overnight.done
$PY scripts/mm_overnight_status.py --state "COMPLETED_STOPPED" --step "all_approved_runs_complete_stopped" --failure "" || true
echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] ALL_APPROVED_RUNS_COMPLETE_STOPPED (nothing else queued; PAUSE_GRID intact)" | tee -a logs/mm_seed0_post.log
```
- And line `14` EXIT trap fires on exit:
```bash
trap 'rm -f /home/aarnav/attjep/logs/ALLOW_MM_E_BH_SEEDS_1_2; touch /home/aarnav/attjep/logs/PAUSE_GRID' EXIT
```
- **Files deleted by `mm_seed0_post.sh` on this halt:**
  - `logs/ALLOW_MM_E_BH_SEEDS_1_2` (line 90 & line 14 trap)
- **Files FALSELY created by `mm_seed0_post.sh` on this halt (must be removed during restore):**
  - `logs/mm_e_bh_seeds12.done` (line 91)
  - `logs/mm_overnight.done` (line 99)
- **Harmless regenerated reports (overwritten cleanly after `Bh s2` completes):**
  - `results/mm_test_table.md`, `results/mm_probe_table.md`, `REPORT.md`, `STATUS_MORNING.md`
- **Files kept intact:**
  - `logs/PAUSE_GRID` (re-touched by trap)
  - `logs/mm_seed0_post.done` (untouched)
  - `logs/OVERNIGHT_HALT` (untouched — neither `queue.py` nor `mm_seed0_post.sh` deletes it)

### 2.3 `scripts/mm_stop_after_seed0.sh` (PID `167404`)
- Waiting at line `78` (`bash scripts/mm_seed0_post.sh`). Once `mm_seed0_post.sh` exits `0`, PID `167404` reaches EOF, runs its EXIT trap (`line 16: trap 'touch /home/aarnav/attjep/logs/PAUSE_GRID' EXIT`), and exits `0`. Creates/deletes no other files.

### 2.4 Normal End-of-Run Behavior After the LAST Seed Job (`Bh s2`)
From `scripts/mm_seed0_post.sh:90-103` + line 14 trap:
1. `rm -f logs/ALLOW_MM_E_BH_SEEDS_1_2`
2. `touch logs/mm_e_bh_seeds12.done`
3. Log `E_BH_SEEDS_1_2_DONE` to `logs/mm_seed0_post.log`
4. Run `.venv/bin/python scripts/mm_test_table.py`, `.venv/bin/python scripts/mm_probe_table.py`, `bash scripts/refresh_reports.sh`
5. `touch logs/mm_overnight.done`
6. Update `STATUS_MORNING.md` via `.venv/bin/python scripts/mm_overnight_status.py --state "COMPLETED_STOPPED" --step "all_approved_runs_complete_stopped" --failure ""`
7. Log `ALL_APPROVED_RUNS_COMPLETE_STOPPED (nothing else queued; PAUSE_GRID intact)`
8. EXIT trap ensures `ALLOW_MM_E_BH_SEEDS_1_2` is absent and `PAUSE_GRID` is present.

**Our relaunch wrapper in `scripts/mm_gap_probe.sh` reproduces steps 1–8 verbatim** after `Bh:1,E:2,Bh:2` finishes.

---

## Step 3 — Skip vs. Retrain Check on Relaunch

From `pilot_mm/queue.py:44-45` and `67-69`:
```python
    jobs = [(v, int(s)) for v, s in (j.split(":") for j in a.jobs.split(","))]
    pending = [j for j in jobs if not os.path.exists(os.path.join(a.out, f"mm_{j[0]}_s{j[1]}", "train_done.json"))]
...
    for v, s in jobs:
        if (v, s) not in pending:
            post(f"mm_{v}_s{s}")
```
- `pilot_mm.queue` **skips** any job whose `train_done.json` already exists, and `post()` returns immediately if `post_done` exists (`queue.py:55-56`).
- So it would NOT retrain `E s1` — **and** as belt-and-suspenders protection, our relaunch passes `--jobs "Bh:1,E:2,Bh:2"` explicitly (omitting `E:1` altogether).

---

## Step 4 — `scripts/mm_gap_probe.sh` Design & Full Source

Key safeguards verified:
- **4a (Wait + Halt-Failed Guard):** Waits until `runs_mm/mm_E_s1/{ckpt_final.pt,train_done.json,post_done}` and `results/mm_test/mm_E_s1.json` exist AND `pilot_mm.queue`, `mm_seed0_post.sh`, `mm_stop_after_seed0.sh`, `pilot_mm.train`, and `pilot_mm.test_eval` have ALL exited (preventing any race with `mm_seed0_post.sh` lines 90–103). If `mm_Bh_s1` starts anyway (halt failed), immediately removes `logs/OVERNIGHT_HALT`, pushes status, and exits without touching GPU or relaunching. If user manually removes `logs/OVERNIGHT_HALT` while waiting, exits cleanly as disarmed.
- **4b (GPU Check + Fixed Probe):** Verifies `nvidia-smi --query-compute-apps=pid --format=csv,noheader` is empty. Explicitly `cd`s into `/home/aarnav/attjep-next` and asserts `pilot_mm.probes.__file__.startswith('/home/aarnav/attjep-next/')` so main-repo `probes.py` can never be imported. Reads `/home/aarnav/attjep/runs_mm` read-only; writes ONLY to `/home/aarnav/attjep/results/mm_mapprobe_fixed/` (leaving `results/mm_mapprobe/` untouched). Runs 50k-step pilots on `A s0` and `G s0` (`--steps 50000 --eval_every 2000 --no-obj_probe_pose`), applies the locked 50k guard (`0 <= acc[50k] - acc[40k] < 0.001` AND `acc[50k] >= max(val_acc) - 0.001` on BOTH pilots). Runs the remaining 7 models (`B, D, Geom, Bc, Bh, E, C`) ONLY if both pass; otherwise skips them and pushes pilot curves.
- **4c (Guaranteed `EXIT` Trap):** Once `E s1` is confirmed complete and the queue halted, sets `RESTORE_NEEDED=1`. Even on probe crash/OOM/error, `restore_and_relaunch` runs `restore_logs_markers` (removing `OVERNIGHT_HALT`, `mm_e_bh_seeds12.done`, `mm_overnight.done`; restoring `ALLOW_MM_E_BH_SEEDS_1_2` and `PAUSE_GRID`) and relaunches `Bh:1,E:2,Bh:2` with the exact recorded command, `cwd=/home/aarnav/attjep`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--max_seed 0 --allow_e_bh_seeds_1_2`, and the exact `mm_seed0_post.sh` lines 90–103 post-completion block.
- **4d (Verification):** Polls up to 120s for `pilot_mm.train --variant Bh --seed 1` PID and `runs_mm/mm_Bh_s1/meta.json`, diffs every flattened key of `mm_Bh_s1/meta.json` vs `mm_Bh_s0/meta.json` asserting ONLY `name`, `seed`, and `args.seed` differ, and pushes the report to `reports/gap_probe_status.md`.

### Full Verbatim `scripts/mm_gap_probe.sh` (sha256: `408638198917b0bab848b463410a2f50861406299487fa0dde48377456b980e9`)
```bash
#!/usr/bin/env bash
# Gap-execution runner for the fixed official MapProbe (arXiv:2210.13383 offline protocol).
# Runs ONLY after GitHub-approved arming (via scripts/mm_gap_arm_watcher.sh) during the gap
# between E s1 completion and Bh s1 start.
#
# Strict invariants:
#   - Never modifies any git-tracked code in /home/aarnav/attjep (main repo).
#   - Always runs pilot_mm.probes from /home/aarnav/attjep-next (asserted before execution).
#   - Reads /home/aarnav/attjep/runs_mm checkpoints read-only; writes probe outputs ONLY to
#     /home/aarnav/attjep/results/mm_mapprobe_fixed/ (leaving results/mm_mapprobe/ untouched).
#   - Aborts immediately (removing OVERNIGHT_HALT) if Bh s1 starts anyway (halt failed).
#   - Confirms GPU idle via nvidia-smi before any CUDA work.
#   - ALWAYS restores markers + relaunches Bh:1,E:2,Bh:2 (with original post-Bh-s2 end-of-run
#     behavior) via EXIT trap once E s1 is confirmed done and the queue has halted, even if any
#     probe fails or errors.
#   - Supports `--dry-run-restore <TMP_LOGS_DIR>` to test the exact marker-restore logic.

set -euo pipefail

export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
export HOME="${HOME:-/home/aarnav}"

MAIN_REPO="/home/aarnav/attjep"
WORKTREE="/home/aarnav/attjep-next"
PY="${MAIN_REPO}/.venv/bin/python"
MAIN_LOGS="${MAIN_REPO}/logs"
OUT_DIR="${MAIN_REPO}/results/mm_mapprobe_fixed"
WT_LOGS="${WORKTREE}/logs"
STATUS_MD="${WORKTREE}/reports/gap_probe_status.md"
GIT_LOCK="${WT_LOGS}/git_status.lock"

mkdir -p "${WT_LOGS}" "$(dirname "${STATUS_MD}")"

ts_ist() { TZ=Asia/Kolkata date "+%Y-%m-%d %H:%M:%S IST"; }
ts_utc() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }

log() {
  printf "[%s] %s\n" "$(ts_ist)" "$*"
}

# Exact marker-restore function (shared by --dry-run-restore and the live EXIT trap).
# Removes OVERNIGHT_HALT and ONLY the two markers falsely created by mm_seed0_post.sh lines 91 & 99
# when pilot_mm.queue exits 0 early on OVERNIGHT_HALT; restores ALLOW_MM_E_BH_SEEDS_1_2 and PAUSE_GRID;
# preserves mm_seed0_post.done and every other file in logs/.
restore_logs_markers() {
  local logs_dir="$1"
  rm -f "${logs_dir}/OVERNIGHT_HALT"
  rm -f "${logs_dir}/mm_e_bh_seeds12.done"
  rm -f "${logs_dir}/mm_overnight.done"
  touch "${logs_dir}/ALLOW_MM_E_BH_SEEDS_1_2"
  touch "${logs_dir}/PAUSE_GRID"
}

if [ "${1:-}" = "--dry-run-restore" ]; then
  TMP_LOGS="${2:?Usage: $0 --dry-run-restore <TMP_LOGS_DIR>}"
  if [ "${TMP_LOGS}" = "${MAIN_LOGS}" ] || [ "${TMP_LOGS}" = "${MAIN_LOGS}/" ]; then
    echo "REFUSING to run --dry-run-restore against live ${MAIN_LOGS}" >&2
    exit 2
  fi
  echo "=== DRY-RUN RESTORE BEFORE (${TMP_LOGS}) ==="
  ls -la "${TMP_LOGS}"
  restore_logs_markers "${TMP_LOGS}"
  echo "=== DRY-RUN RESTORE AFTER (${TMP_LOGS}) ==="
  ls -la "${TMP_LOGS}"
  exit 0
fi

# Safely append a milestone section to reports/gap_probe_status.md and push to origin/next-steps.
# Serialized with flock; never fails the caller; never modifies scripts/ or pilot_mm/ on rebase.
push_status() {
  local title="$1"
  local body="$2"
  (
    set +e
    flock -w 60 9 || true
    {
      echo ""
      echo "## ${title} ($(ts_ist) / $(ts_utc))"
      echo ""
      printf "%s\n" "${body}"
    } >> "${STATUS_MD}"

    cd "${WORKTREE}" || exit 0
    git fetch origin next-steps >/dev/null 2>&1 || true
    if [ -z "$(git diff --name-only HEAD origin/next-steps -- scripts/ pilot_mm/ 2>/dev/null)" ]; then
      git add reports/gap_probe_status.md >/dev/null 2>&1 || true
      if ! git diff --cached --quiet 2>/dev/null; then
        git commit -m "gap-probe status: ${title}" >/dev/null 2>&1 || true
      fi
      if ! git rebase origin/next-steps >/dev/null 2>&1; then
        git rebase --abort >/dev/null 2>&1 || true
      fi
      git push origin next-steps >/dev/null 2>&1 || log "WARN: git push origin next-steps failed for '${title}'"
    else
      log "WARN: origin/next-steps modified scripts/ or pilot_mm/; skipping rebase/push for '${title}'"
    fi
  ) 9>"${GIT_LOCK}" || true
}

# State flags controlling the EXIT trap
RESTORE_NEEDED=0
RESTORE_DONE=0
PROBE_STATUS="NOT_STARTED"
PILOT_SUMMARY=""
FINAL_TABLE_MD=""

restore_and_relaunch() {
  local exit_rc=$?
  set +e
  if [ "${RESTORE_NEEDED}" != "1" ] || [ "${RESTORE_DONE}" = "1" ]; then
    return 0
  fi
  RESTORE_DONE=1

  log "RESTORE_BEGIN (script_exit_rc=${exit_rc}, probe_status=${PROBE_STATUS})"

  # 1. Restore markers cleanly
  restore_logs_markers "${MAIN_LOGS}"
  log "Markers restored: removed OVERNIGHT_HALT, mm_e_bh_seeds12.done, mm_overnight.done; restored ALLOW_MM_E_BH_SEEDS_1_2 and PAUSE_GRID."

  # 2. Relaunch Bh:1,E:2,Bh:2 with the exact recorded command, cwd, env, gates, and original
  #    end-of-run behavior (mm_seed0_post.sh lines 90-103) unless already running.
  local relaunch_pid=""
  if pgrep -f "pilot_mm\.queue .*--jobs Bh:1,E:2,Bh:2" >/dev/null 2>&1 || pgrep -f "pilot_mm\.train .*--variant Bh .*--seed 1" >/dev/null 2>&1; then
    log "WARN: Bh:1,E:2,Bh:2 queue or Bh s1 already appears to be running; not double-launching."
  else
    log "Relaunching Bh:1,E:2,Bh:2 queue + post-completion wrapper in ${MAIN_REPO}..."
    nohup bash -c '
      set -euo pipefail
      cd /home/aarnav/attjep
      mkdir -p logs/runs_mm results/mm_test results/mm_mapprobe results/mm_picker_diag
      touch logs/PAUSE_GRID
      trap '\''rm -f /home/aarnav/attjep/logs/ALLOW_MM_E_BH_SEEDS_1_2; touch /home/aarnav/attjep/logs/PAUSE_GRID'\'' EXIT
      PY=.venv/bin/python
      export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      JUDGE=$($PY -c "import json; print(json.load(open('\''runs_mm/judge_selected.json'\''))['\''path'\''])")
      touch logs/ALLOW_MM_E_BH_SEEDS_1_2
      echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] RESUME_E_BH_SEEDS_1_2 (Bh:1, E:2, Bh:2 at λ=0; nothing else allowed)" | tee -a logs/mm_seed0_post.log logs/mm_e_bh_seeds12_queue.log
      $PY -m pilot_mm.queue \
        --jobs "Bh:1,E:2,Bh:2" \
        --max_seed 0 \
        --allow_e_bh_seeds_1_2 \
        --lm 0 \
        --steps 50000 \
        --parallel 1 \
        --out runs_mm \
        --logs logs/runs_mm \
        --post "$PY -m pilot_mm.test_eval {run} --judge $JUDGE --out results/mm_test" >> logs/mm_e_bh_seeds12_queue.log 2>&1
      rm -f logs/ALLOW_MM_E_BH_SEEDS_1_2
      touch logs/mm_e_bh_seeds12.done
      echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] E_BH_SEEDS_1_2_DONE" | tee -a logs/mm_seed0_post.log
      $PY scripts/mm_test_table.py > /dev/null
      $PY scripts/mm_probe_table.py > /dev/null
      bash scripts/refresh_reports.sh
      touch logs/mm_overnight.done
      $PY scripts/mm_overnight_status.py --state "COMPLETED_STOPPED" --step "all_approved_runs_complete_stopped" --failure "" || true
      echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] ALL_APPROVED_RUNS_COMPLETE_STOPPED (nothing else queued; PAUSE_GRID intact)" | tee -a logs/mm_seed0_post.log
    ' >> "${MAIN_LOGS}/mm_gap_relaunch.log" 2>&1 < /dev/null &
    relaunch_pid=$!
    log "Relaunch wrapper started (PID=${relaunch_pid}, log=${MAIN_LOGS}/mm_gap_relaunch.log)"
  fi

  # 3. Step 4d: Verify Bh s1 is running and diff runs_mm/mm_Bh_s1/meta.json vs mm_Bh_s0/meta.json
  local verify_ok=0
  local bh_pid=""
  local waited=0
  while [ "${waited}" -lt 120 ]; do
    bh_pid=$(pgrep -f "pilot_mm\.train .*--variant Bh .*--seed 1" | head -n 1 || true)
    if [ -n "${bh_pid}" ] && [ -f "${MAIN_REPO}/runs_mm/mm_Bh_s1/meta.json" ]; then
      verify_ok=1
      break
    fi
    sleep 5
    waited=$((waited + 5))
  done

  local diff_report=""
  if [ "${verify_ok}" = "1" ]; then
    diff_report=$("${PY}" - << 'PYEOF'
import json
s0 = json.load(open("/home/aarnav/attjep/runs_mm/mm_Bh_s0/meta.json"))
s1 = json.load(open("/home/aarnav/attjep/runs_mm/mm_Bh_s1/meta.json"))

def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out

f0, f1 = flatten(s0), flatten(s1)
all_keys = sorted(set(f0) | set(f1))
allowed = {"name", "seed", "args.seed"}
diffs = []
unexpected = []
for k in all_keys:
    if f0.get(k) != f1.get(k):
        diffs.append(f"  - `{k}`: s0={f0.get(k)!r} vs s1={f1.get(k)!r}")
        if k not in allowed:
            unexpected.append(k)
if not unexpected and set(k for k in all_keys if f0.get(k) != f1.get(k)) == allowed:
    print("META_DIFF_EXACT_MATCH: only name, seed, and args.seed differ:")
else:
    print(f"META_DIFF_WARNING: unexpected diffs={unexpected}")
for line in diffs:
    print(line)
PYEOF
)
    local bh_cmd
    bh_cmd=$(tr '\0' ' ' < "/proc/${bh_pid}/cmdline" 2>/dev/null || echo "<unreadable>")
    log "RELAUNCH_VERIFIED: Bh s1 PID=${bh_pid} cmd=${bh_cmd}"
    log "${diff_report}"
    local body_verified
    body_verified="- Probe phase status: \`${PROBE_STATUS}\` (exit rc=${exit_rc})
- Markers restored in \`${MAIN_LOGS}\`: removed \`OVERNIGHT_HALT\`, \`mm_e_bh_seeds12.done\`, \`mm_overnight.done\`; restored \`ALLOW_MM_E_BH_SEEDS_1_2\` and \`PAUSE_GRID\`.
- Relaunch wrapper PID: \`${relaunch_pid:-existing}\`
- Verified \`mm_Bh_s1\` running: PID \`${bh_pid}\`
  - cmdline: \`${bh_cmd}\`
- \`meta.json\` diff (\`mm_Bh_s0\` vs \`mm_Bh_s1\`):
${diff_report}"
    if [ -n "${FINAL_TABLE_MD}" ]; then
      body_verified="${body_verified}

### Fixed MapProbe Results Summary
${FINAL_TABLE_MD}"
    fi
    push_status "Restore & Relaunch Verified" "${body_verified}"
  else
    log "ERROR: Relaunch verification timed out after 120s (bh_pid='${bh_pid}', meta_exists=$(test -f "${MAIN_REPO}/runs_mm/mm_Bh_s1/meta.json" && echo yes || echo no))"
    local relaunch_tail
    relaunch_tail=$(tail -n 30 "${MAIN_LOGS}/mm_gap_relaunch.log" 2>/dev/null || echo "<empty>")
    push_status "Restore Launched — Verification FAILED" "- Probe phase status: \`${PROBE_STATUS}\` (exit rc=${exit_rc})
- Markers restored; relaunch wrapper PID: \`${relaunch_pid:-existing}\`
- WARNING: \`mm_Bh_s1\` process or \`runs_mm/mm_Bh_s1/meta.json\` did not appear within 120s.
- Tail of \`logs/mm_gap_relaunch.log\`:
\`\`\`
${relaunch_tail}
\`\`\`"
  fi
}

trap restore_and_relaunch EXIT

log "mm_gap_probe.sh started (PID=$$). Waiting for E s1 to finish and queue to halt cleanly..."

# =====================================================================
# STEP 4a: Wait for E s1 completion + clean queue/wrapper exit
# =====================================================================
while true; do
  # Check if halt failed and Bh s1 already started
  if [ -d "${MAIN_REPO}/runs_mm/mm_Bh_s1" ] || pgrep -f "pilot_mm\.train .*--variant Bh .*--seed 1" >/dev/null 2>&1; then
    log "HALT_FAILED: Bh s1 already started! Removing OVERNIGHT_HALT and exiting WITHOUT touching GPU or queue."
    rm -f "${MAIN_LOGS}/OVERNIGHT_HALT"
    PROBE_STATUS="ABORTED_BH_S1_ALREADY_STARTED"
    push_status "Aborted — Bh s1 Started (Halt Failed)" "- Detected \`mm_Bh_s1\` running/created before gap could open.
- Immediately removed \`logs/OVERNIGHT_HALT\`.
- Exited cleanly without touching GPU or running jobs."
    exit 0
  fi

  # Check if user manually disarmed by removing OVERNIGHT_HALT before E s1 finished
  if [ ! -f "${MAIN_LOGS}/OVERNIGHT_HALT" ]; then
    log "DISARMED: logs/OVERNIGHT_HALT was removed while waiting for E s1. Exiting cleanly."
    PROBE_STATUS="DISARMED"
    push_status "Disarmed" "- \`logs/OVERNIGHT_HALT\` removed while waiting for E s1; exiting cleanly without touching queue or GPU."
    exit 0
  fi

  e_train_ok=0
  e_post_ok=0
  [ -f "${MAIN_REPO}/runs_mm/mm_E_s1/ckpt_final.pt" ] && [ -f "${MAIN_REPO}/runs_mm/mm_E_s1/train_done.json" ] && e_train_ok=1
  [ -f "${MAIN_REPO}/results/mm_test/mm_E_s1.json" ] && [ -f "${MAIN_REPO}/runs_mm/mm_E_s1/post_done" ] && e_post_ok=1

  q_alive=0
  post_alive=0
  stop_alive=0
  train_alive=0
  eval_alive=0
  pgrep -f "pilot_mm\.queue" >/dev/null 2>&1 && q_alive=1 || true
  pgrep -f "scripts/mm_seed0_post\.sh" >/dev/null 2>&1 && post_alive=1 || true
  pgrep -f "scripts/mm_stop_after_seed0\.sh" >/dev/null 2>&1 && stop_alive=1 || true
  pgrep -f "pilot_mm\.train" >/dev/null 2>&1 && train_alive=1 || true
  pgrep -f "pilot_mm\.test_eval" >/dev/null 2>&1 && eval_alive=1 || true

  if [ "${e_train_ok}" = "1" ] && [ "${e_post_ok}" = "1" ] \
     && [ "${q_alive}" = "0" ] && [ "${post_alive}" = "0" ] && [ "${stop_alive}" = "0" ] \
     && [ "${train_alive}" = "0" ] && [ "${eval_alive}" = "0" ]; then
    # Double-check after 5s to rule out any exit-boundary race
    sleep 5
    if [ -d "${MAIN_REPO}/runs_mm/mm_Bh_s1" ] || pgrep -f "pilot_mm\.train .*--variant Bh .*--seed 1" >/dev/null 2>&1; then
      continue
    fi
    log "E s1 verified complete (ckpt_final.pt, train_done.json, results/mm_test/mm_E_s1.json, post_done) and queue/wrapper exited cleanly."
    break
  fi

  # Detect abnormal exit: queue AND wrapper exited without E s1 completing
  if [ "${q_alive}" = "0" ] && [ "${post_alive}" = "0" ] && [ "${train_alive}" = "0" ] && [ "${eval_alive}" = "0" ] && [ "${e_post_ok}" = "0" ]; then
    sleep 10
    if ! pgrep -f "pilot_mm\.queue|scripts/mm_seed0_post\.sh|pilot_mm\.train|pilot_mm\.test_eval" >/dev/null 2>&1; then
      log "ERROR: Queue and wrapper exited without E s1 completing (e_train_ok=${e_train_ok}, e_post_ok=${e_post_ok}). Removing OVERNIGHT_HALT and exiting without running probe."
      rm -f "${MAIN_LOGS}/OVERNIGHT_HALT"
      PROBE_STATUS="ABORTED_E_S1_INCOMPLETE"
      push_status "Aborted — Queue Exited Without E s1 Complete" "- Queue & wrapper exited while \`e_train_ok=${e_train_ok}\`, \`e_post_ok=${e_post_ok}\`.
- Removed \`logs/OVERNIGHT_HALT\` and exited without touching GPU or relaunching."
      exit 1
    fi
  fi

  sleep 15
done

# From this point on, E s1 is finished and the queue has halted on OVERNIGHT_HALT.
# The EXIT trap MUST restore markers and relaunch Bh:1,E:2,Bh:2 no matter what happens next.
RESTORE_NEEDED=1

push_status "E s1 Finished & Queue Halted" "- Verified \`runs_mm/mm_E_s1/ckpt_final.pt\`, \`train_done.json\`, \`results/mm_test/mm_E_s1.json\`, and \`post_done\`.
- Confirmed \`pilot_mm.queue\`, \`mm_seed0_post.sh\`, and \`mm_stop_after_seed0.sh\` all exited cleanly with no \`Bh s1\` started.
- \`RESTORE_NEEDED=1\` armed; proceeding to GPU check and fixed MapProbe pilots."

# =====================================================================
# STEP 4b: Verify GPU idle + worktree import, then run fixed MapProbe
# =====================================================================
GPU_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \r\n' || true)
if [ -n "${GPU_PIDS}" ]; then
  log "ERROR: GPU is NOT idle (active compute PIDs: ${GPU_PIDS}). Aborting probe; EXIT trap will restore queue."
  PROBE_STATUS="ABORTED_GPU_BUSY"
  exit 1
fi
log "GPU confirmed idle via nvidia-smi."

# Guarantee Python imports pilot_mm.probes from the next-steps worktree (never main repo)
(
  cd "${WORKTREE}"
  PYTHONPATH="${WORKTREE}" "${PY}" -c "import pilot_mm.probes as p; assert p.__file__.startswith('${WORKTREE}/'), p.__file__; print('Verified probe module:', p.__file__)"
)

mkdir -p "${OUT_DIR}"
PROBE_STATUS="PILOTS_RUNNING"

run_one_probe() {
  local v="$1"
  local out_json="${OUT_DIR}/mm_${v}_s0.json"
  local plog="${WT_LOGS}/mapprobe_fixed_mm_${v}_s0.log"
  if [ -f "${out_json}" ]; then
    log "Skipping mm_${v}_s0 (already exists: ${out_json})"
    return 0
  fi
  log "Running fixed MapProbe on mm_${v}_s0 (50k steps, eval_every=2000, obj_probe_pose=False) -> ${out_json}"
  (
    cd "${WORKTREE}"
    PYTHONPATH="${WORKTREE}" \
    MM_DATA="${MAIN_REPO}/data_mm/9x9" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "${PY}" -m pilot_mm.probes mapprobe "${MAIN_REPO}/runs_mm/mm_${v}_s0" \
      --steps 50000 \
      --eval_every 2000 \
      --no-obj_probe_pose \
      --out "${out_json}" > "${plog}" 2>&1
  )
  log "Finished fixed MapProbe mm_${v}_s0: $(tail -n 1 "${plog}")"
}

# 1) Pilots on A s0 and G s0
for pv in A G; do
  run_one_probe "${pv}"
done

# 2) Evaluate the locked 50k guard on BOTH A s0 and G s0:
#    0 <= acc[50k] - acc[40k] < 0.001 (0.1 pp)  AND  acc[50k] >= max(val_acc) - 0.001 (0.1 pp)
GUARD_RC=0
PILOT_SUMMARY=$("${PY}" - << 'PYEOF'
import json, sys

out_dir = "/home/aarnav/attjep/results/mm_mapprobe_fixed"
all_pass = True
lines = []
for v in ("A", "G"):
    d = json.load(open(f"{out_dir}/mm_{v}_s0.json"))
    curve = d["training"]["curve"]
    by_step = {int(c["step"]): float(c["val_walls_acc"]) for c in curve}
    a40 = by_step[40000]
    a50 = by_step[50000]
    amax = max(by_step.values())
    delta = a50 - a40
    drop = amax - a50
    cond1 = (0.0 <= delta < 0.001)
    cond2 = (a50 >= amax - 0.001)
    ok = cond1 and cond2
    all_pass = all_pass and ok
    mp = d["mapprobe"]["all"]
    lines.append(
        f"- **mm_{v}_s0** ({d['state']}, {d['state_dim']}d, {d['minutes']:.1f} min): "
        f"val walls acc@40k={a40*100:.2f}%, acc@50k={a50*100:.2f}%, max={amax*100:.2f}%, "
        f"delta={delta*100:+.3f} pp, drop_from_max={drop*100:.3f} pp -> **{'PASS' if ok else 'FAIL'}** "
        f"(eval all: walls {mp['walls_acc']*100:.2f}%, obj MSE {mp['objects_mse']:.2f})"
    )
    curve_str = ", ".join(f"{c['step']//1000}k:{c['val_walls_acc']*100:.2f}%" for c in curve if c["step"] in (2000, 6000, 10000, 20000, 30000, 40000, 46000, 50000))
    lines.append(f"  - val curve: {curve_str}")

lines.insert(0, f"- **50k Guard Verdict:** **{'PASS (both A s0 & G s0 passed — running remaining 7 models)' if all_pass else 'FAIL (skipping remaining 7 models; saving pilot curves only)'}**")
print("\n".join(lines))
sys.exit(0 if all_pass else 10)
PYEOF
) || GUARD_RC=$?

log "Pilot guard result (rc=${GUARD_RC}):"
printf "%s\n" "${PILOT_SUMMARY}"

if [ "${GUARD_RC}" = "0" ]; then
  PROBE_STATUS="PILOT_PASSED_RUNNING_REMAINING_7"
  push_status "50k Pilot Guard PASSED" "${PILOT_SUMMARY}"

  for v in B D Geom Bc Bh E C; do
    run_one_probe "${v}"
  done

  # Render fixed probe table into results/mm_mapprobe_fixed/mm_probe_table_fixed.md
  FINAL_TABLE_MD=$("${PY}" - << 'PYEOF'
import json, os

OUT_DIR = "/home/aarnav/attjep/results/mm_mapprobe_fixed"
ORDER = ["A", "B", "D", "Geom", "Bc", "Bh", "E", "C", "G"]
NAMES = {
    "A": "A window (ours)",
    "B": "B learned pose (ours)",
    "D": "D oracle (ours)",
    "Geom": "Geom frustum pose+FOV (ours)",
    "Bc": "Bc content-only scorer (ours)",
    "Bh": "Bh content-only soft-to-hard (ours)",
    "E": "E random (ours)",
    "C": "C full history (ours)",
    "G": "G GRU (ours)",
}
rows = [
    "| Variant | State dim | Steps | Walls Acc all (%) | Seen (%) | Unseen (%) | Objects MSE all | Seen MSE | Unseen MSE | Time (m) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for v in ORDER:
    p = os.path.join(OUT_DIR, f"mm_{v}_s0.json")
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    mp = d["mapprobe"]
    st = d["training"]["steps_used"] // 1000
    rows.append(
        f"| {NAMES[v]} | {d['state_dim']} | {st}k | "
        f"{mp['all']['walls_acc']*100:.2f} | {mp['seen']['walls_acc']*100:.2f} | {mp['unseen']['walls_acc']*100:.2f} | "
        f"{mp['all']['objects_mse']:.2f} | {mp['seen']['objects_mse']:.2f} | {mp['unseen']['objects_mse']:.2f} | "
        f"{d['minutes']:.1f} |"
    )
table = "\n".join(rows)
with open(os.path.join(OUT_DIR, "mm_probe_table_fixed.md"), "w") as f:
    f.write("# Fixed Official MapProbe (50k fixed budget, separate 4x1024 LN+ELU MLPs, obj_probe_pose=False)\n\n")
    f.write(table + "\n")
print(table)
PYEOF
)
  PROBE_STATUS="ALL_9_PROBES_DONE"
  push_status "All 9 Fixed MapProbes Complete" "${PILOT_SUMMARY}

### All 9 Seed-0 Models (\`results/mm_mapprobe_fixed/mm_probe_table_fixed.md\`)

${FINAL_TABLE_MD}"
elif [ "${GUARD_RC}" = "10" ]; then
  PROBE_STATUS="PILOT_GUARD_FAILED_SKIPPED_7"
  FINAL_TABLE_MD="${PILOT_SUMMARY}"
  push_status "50k Pilot Guard FAILED — Remaining 7 Skipped" "${PILOT_SUMMARY}"
else
  PROBE_STATUS="PILOT_EVAL_ERROR"
  exit 1
fi

log "Probe phase finished cleanly (${PROBE_STATUS}). Exiting to trigger EXIT trap restore & relaunch."
exit 0
```

---

## Step 5 — Dry-Run Restore Output (`--dry-run-restore`)

Tested against a full copy of `/home/aarnav/attjep/logs/` in `/tmp/dryrun_logs_gap_probe` with simulated post-halt state (`OVERNIGHT_HALT` added, `ALLOW_MM_E_BH_SEEDS_1_2` deleted, `mm_e_bh_seeds12.done` and `mm_overnight.done` added):

- **Before count:** `77` entries
- **After count:** `75` entries
- **Removed (exact):** `['OVERNIGHT_HALT', 'mm_e_bh_seeds12.done', 'mm_overnight.done']`
- **Added (exact):** `['ALLOW_MM_E_BH_SEEDS_1_2']`
- **Preserved intact:** `PAUSE_GRID`, `mm_seed0_post.done`, and all 72 other log files/subdirectories.

<details>
<summary>Full verbatim before/after directory listings from `--dry-run-restore`</summary>

```text
=== DRY-RUN RESTORE BEFORE (/tmp/dryrun_logs_gap_probe) ===
total 388
drwxr-xr-x  7 aarnav aarnav  4096 Dec 27 23:16 .
drwxrwxrwt 29 root   root   12288 Dec 27 23:16 ..
-rw-r--r--  1 aarnav aarnav     0 Dec 27 23:16 OVERNIGHT_HALT
-rw-r--r--  1 aarnav aarnav     0 Dec 27 13:42 PAUSE_GRID
-rw-r--r--  1 aarnav aarnav  2126 Dec 24 15:25 autopilot.log
-rw-r--r--  1 aarnav aarnav     0 Dec 24 20:32 bcontent_report.err
-rw-r--r--  1 aarnav aarnav     8 Dec 24 19:11 bs_design.txt
-rw-r--r--  1 aarnav aarnav   190 Dec 24 20:47 bu_approved.txt
-rw-r--r--  1 aarnav aarnav   783 Dec 24 17:17 diag_target.log
-rw-r--r--  1 aarnav aarnav  5286 Dec 24 17:50 diag_zhat.log
-rw-r--r--  1 aarnav aarnav   252 Dec 24 18:31 ereal.log
-rw-r--r--  1 aarnav aarnav   560 Dec 24 20:31 followup_bcontent.log
-rw-r--r--  1 aarnav aarnav   323 Dec 24 22:15 followup_bsup.log
-rw-r--r--  1 aarnav aarnav   152 Dec 24 19:08 followup_chain.log
-rw-r--r--  1 aarnav aarnav   182 Dec 24 19:30 followup_chain2.log
-rw-r--r--  1 aarnav aarnav   147 Dec 24 19:42 followup_chain3.log
-rw-r--r--  1 aarnav aarnav   445 Dec 25 02:52 followup_chain4.log
-rw-r--r--  1 aarnav aarnav   320 Dec 25 02:45 followup_fixes_bh.log
-rw-r--r--  1 aarnav aarnav   320 Dec 25 02:52 followup_fixes_bu.log
-rw-r--r--  1 aarnav aarnav  2408 Dec 24 17:46 followup_long_data.log
-rw-r--r--  1 aarnav aarnav   362 Dec 25 11:47 lm_main.log
-rw-r--r--  1 aarnav aarnav   487 Dec 25 13:36 lm_main_queue.log
-rw-r--r--  1 aarnav aarnav   237 Dec 25 10:37 lm_sweep_chain.log
-rw-r--r--  1 aarnav aarnav  5216 Dec 25 10:37 lm_sweep_eval.log
-rw-r--r--  1 aarnav aarnav   782 Dec 25 17:54 mm_bh_chunks.log
-rw-r--r--  1 aarnav aarnav     0 Dec 25 17:54 mm_bh_smoke.log
-rw-r--r--  1 aarnav aarnav   760 Dec 25 17:55 mm_chain.log
-rw-r--r--  1 aarnav aarnav    59 Dec 25 17:55 mm_chain2.out
-rw-r--r--  1 aarnav aarnav   915 Dec 24 17:34 mm_download.log
-rw-r--r--  1 aarnav aarnav     0 Dec 27 23:16 mm_e_bh_seeds12.done
-rw-r--r--  1 aarnav aarnav   129 Dec 27 21:32 mm_e_bh_seeds12_queue.log
-rw-r--r--  1 aarnav aarnav 60083 Dec 25 18:31 mm_full_data.log
-rw-r--r--  1 aarnav aarnav     0 Dec 25 13:42 mm_judge.log
-rw-r--r--  1 aarnav aarnav   582 Dec 25 14:52 mm_judge_compare.log
-rw-r--r--  1 aarnav aarnav    49 Dec 25 14:14 mm_judge_plateau.log
-rw-r--r--  1 aarnav aarnav  5899 Dec 25 17:54 mm_lm_sweep_eval.log
-rw-r--r--  1 aarnav aarnav  1097 Dec 27 13:42 mm_main_queue.log
-rw-r--r--  1 aarnav aarnav     0 Dec 27 23:16 mm_overnight.done
-rw-r--r--  1 aarnav aarnav  2495 Dec 27 08:41 mm_overnight_daemon.log
-rw-r--r--  1 aarnav aarnav   526 Dec 25 12:18 mm_pools.log
-rw-r--r--  1 aarnav aarnav   397 Dec 25 10:50 mm_precompute.log
-rw-r--r--  1 aarnav aarnav   136 Dec 24 17:31 mm_prepare_eval.log
-rw-r--r--  1 aarnav aarnav   540 Dec 24 17:49 mm_prepare_train.log
-rw-r--r--  1 aarnav aarnav   693 Dec 24 17:28 mm_raycast_validation.log
-rw-r--r--  1 aarnav aarnav     0 Dec 27 21:32 mm_seed0_post.done
-rw-r--r--  1 aarnav aarnav  1545 Dec 27 21:32 mm_seed0_post.log
-rw-r--r--  1 aarnav aarnav     0 Dec 27 00:54 mm_seed0_queue_finish.log
-rw-r--r--  1 aarnav aarnav  1361 Dec 27 21:32 mm_stop_after_seed0.log
-rw-r--r--  1 aarnav aarnav    99 Dec 24 17:30 mm_tests.log
-rw-r--r--  1 aarnav aarnav  5481 Dec 25 13:42 mm_timing.log
-rw-r--r--  1 aarnav aarnav    59 Dec 25 12:15 mm_timing_chain.log
-rw-r--r--  1 aarnav aarnav   317 Dec 25 11:48 mm_timing_chain_try1.log
-rw-r--r--  1 aarnav aarnav  3280 Dec 25 11:47 mm_timing_try1.log
-rw-r--r--  1 aarnav aarnav   967 Dec 24 22:20 reeval_cov.log
-rw-r--r--  1 aarnav aarnav   878 Dec 25 08:53 reeval_real.log
drwxr-xr-x  2 aarnav aarnav  4096 Dec 27 23:16 runs
drwxr-xr-x  2 aarnav aarnav  4096 Dec 27 23:16 runs_lm
drwxr-xr-x  2 aarnav aarnav  4096 Dec 27 23:16 runs_lm_sweep
drwxr-xr-x  2 aarnav aarnav  4096 Dec 27 23:16 runs_mm
drwxr-xr-x  2 aarnav aarnav  4096 Dec 27 23:16 runs_mm_sweep
-rw-r--r--  1 aarnav aarnav  1157 Dec 24 19:08 scorer_probe_s0.log
-rw-r--r--  1 aarnav aarnav   506 Dec 24 19:33 scorer_probe_s0_ctx.log
-rw-r--r--  1 aarnav aarnav  1318 Dec 24 20:00 scorer_probe_s1.log
-rw-r--r--  1 aarnav aarnav  1314 Dec 24 20:47 scorer_probe_s2.log
-rw-r--r--  1 aarnav aarnav   108 Dec 24 19:44 smoke_Bh.log
-rw-r--r--  1 aarnav aarnav   108 Dec 24 19:45 smoke_Bu.log
-rw-r--r--  1 aarnav aarnav   108 Dec 24 19:03 smoke_bs.log
-rw-r--r--  1 aarnav aarnav  4788 Dec 21 16:05 stage1_data.log
-rw-r--r--  1 aarnav aarnav  7937 Dec 21 16:11 stage2_tests.log
-rw-r--r--  1 aarnav aarnav   112 Dec 24 19:02 stage2_tests_bsup.log
-rw-r--r--  1 aarnav aarnav  7937 Dec 24 15:29 stage2_tests_final.log
-rw-r--r--  1 aarnav aarnav   112 Dec 24 20:52 stage2_tests_fixes.log
-rw-r--r--  1 aarnav aarnav  8620 Dec 24 16:15 stage2_tests_followup.log
-rw-r--r--  1 aarnav aarnav  8620 Dec 24 16:17 stage2_tests_long_config.log
-rw-r--r--  1 aarnav aarnav  1720 Dec 21 15:39 stage3_smoke.log
-rw-r--r--  1 aarnav aarnav  3420 Dec 24 15:25 stage4_driver.log
-rw-r--r--  1 aarnav aarnav  2053 Dec 24 15:25 stage4_extension.log
-rw-r--r--  1 aarnav aarnav  3521 Dec 24 15:25 stage4_original.log
-rw-r--r--  1 aarnav aarnav   152 Dec 21 16:11 stage4_original_aborted_par4.log
=== DRY-RUN RESTORE AFTER (/tmp/dryrun_logs_gap_probe) ===
total 388
drwxr-xr-x  7 aarnav aarnav  4096 Dec 27 23:16 .
drwxrwxrwt 29 root   root   12288 Dec 27 23:16 ..
-rw-r--r--  1 aarnav aarnav     0 Dec 27 23:16 ALLOW_MM_E_BH_SEEDS_1_2
-rw-r--r--  1 aarnav aarnav     0 Dec 27 23:16 PAUSE_GRID
-rw-r--r--  1 aarnav aarnav  2126 Dec 24 15:25 autopilot.log
-rw-r--r--  1 aarnav aarnav     0 Dec 24 20:32 bcontent_report.err
-rw-r--r--  1 aarnav aarnav     8 Dec 24 19:11 bs_design.txt
-rw-r--r--  1 aarnav aarnav   190 Dec 24 20:47 bu_approved.txt
-rw-r--r--  1 aarnav aarnav   783 Dec 24 17:17 diag_target.log
-rw-r--r--  1 aarnav aarnav  5286 Dec 24 17:50 diag_zhat.log
-rw-r--r--  1 aarnav aarnav   252 Dec 24 18:31 ereal.log
-rw-r--r--  1 aarnav aarnav   560 Dec 24 20:31 followup_bcontent.log
-rw-r--r--  1 aarnav aarnav   323 Dec 24 22:15 followup_bsup.log
-rw-r--r--  1 aarnav aarnav   152 Dec 24 19:08 followup_chain.log
-rw-r--r--  1 aarnav aarnav   182 Dec 24 19:30 followup_chain2.log
-rw-r--r--  1 aarnav aarnav   147 Dec 24 19:42 followup_chain3.log
-rw-r--r--  1 aarnav aarnav   445 Dec 25 02:52 followup_chain4.log
-rw-r--r--  1 aarnav aarnav   320 Dec 25 02:45 followup_fixes_bh.log
-rw-r--r--  1 aarnav aarnav   320 Dec 25 02:52 followup_fixes_bu.log
-rw-r--r--  1 aarnav aarnav  2408 Dec 24 17:46 followup_long_data.log
-rw-r--r--  1 aarnav aarnav   362 Dec 25 11:47 lm_main.log
-rw-r--r--  1 aarnav aarnav   487 Dec 25 13:36 lm_main_queue.log
-rw-r--r--  1 aarnav aarnav   237 Dec 25 10:37 lm_sweep_chain.log
-rw-r--r--  1 aarnav aarnav  5216 Dec 25 10:37 lm_sweep_eval.log
-rw-r--r--  1 aarnav aarnav   782 Dec 25 17:54 mm_bh_chunks.log
-rw-r--r--  1 aarnav aarnav     0 Dec 25 17:54 mm_bh_smoke.log
-rw-r--r--  1 aarnav aarnav   760 Dec 25 17:55 mm_chain.log
-rw-r--r--  1 aarnav aarnav    59 Dec 25 17:55 mm_chain2.out
-rw-r--r--  1 aarnav aarnav   915 Dec 24 17:34 mm_download.log
-rw-r--r--  1 aarnav aarnav   129 Dec 27 21:32 mm_e_bh_seeds12_queue.log
-rw-r--r--  1 aarnav aarnav 60083 Dec 25 18:31 mm_full_data.log
-rw-r--r--  1 aarnav aarnav     0 Dec 25 13:42 mm_judge.log
-rw-r--r--  1 aarnav aarnav   582 Dec 25 14:52 mm_judge_compare.log
-rw-r--r--  1 aarnav aarnav    49 Dec 25 14:14 mm_judge_plateau.log
-rw-r--r--  1 aarnav aarnav  5899 Dec 25 17:54 mm_lm_sweep_eval.log
-rw-r--r--  1 aarnav aarnav  1097 Dec 27 13:42 mm_main_queue.log
-rw-r--r--  1 aarnav aarnav  2495 Dec 27 08:41 mm_overnight_daemon.log
-rw-r--r--  1 aarnav aarnav   526 Dec 25 12:18 mm_pools.log
-rw-r--r--  1 aarnav aarnav   397 Dec 25 10:50 mm_precompute.log
-rw-r--r--  1 aarnav aarnav   136 Dec 24 17:31 mm_prepare_eval.log
-rw-r--r--  1 aarnav aarnav   540 Dec 24 17:49 mm_prepare_train.log
-rw-r--r--  1 aarnav aarnav   693 Dec 24 17:28 mm_raycast_validation.log
-rw-r--r--  1 aarnav aarnav     0 Dec 27 21:32 mm_seed0_post.done
-rw-r--r--  1 aarnav aarnav  1545 Dec 27 21:32 mm_seed0_post.log
-rw-r--r--  1 aarnav aarnav     0 Dec 27 00:54 mm_seed0_queue_finish.log
-rw-r--r--  1 aarnav aarnav  1361 Dec 27 21:32 mm_stop_after_seed0.log
-rw-r--r--  1 aarnav aarnav    99 Dec 24 17:30 mm_tests.log
-rw-r--r--  1 aarnav aarnav  5481 Dec 25 13:42 mm_timing.log
-rw-r--r--  1 aarnav aarnav    59 Dec 25 12:15 mm_timing_chain.log
-rw-r--r--  1 aarnav aarnav   317 Dec 25 11:48 mm_timing_chain_try1.log
-rw-r--r--  1 aarnav aarnav  3280 Dec 25 11:47 mm_timing_try1.log
-rw-r--r--  1 aarnav aarnav   967 Dec 24 22:20 reeval_cov.log
-rw-r--r--  1 aarnav aarnav   878 Dec 25 08:53 reeval_real.log
drwxr-xr-x  2 aarnav aarnav  4096 Dec 27 23:16 runs
drwxr-xr-x  2 aarnav aarnav  4096 Dec 27 23:16 runs_lm
drwxr-xr-x  2 aarnav aarnav  4096 Dec 27 23:16 runs_lm_sweep
drwxr-xr-x  2 aarnav aarnav  4096 Dec 27 23:16 runs_mm
drwxr-xr-x  2 aarnav aarnav  4096 Dec 27 23:16 runs_mm_sweep
-rw-r--r--  1 aarnav aarnav  1157 Dec 24 19:08 scorer_probe_s0.log
-rw-r--r--  1 aarnav aarnav   506 Dec 24 19:33 scorer_probe_s0_ctx.log
-rw-r--r--  1 aarnav aarnav  1318 Dec 24 20:00 scorer_probe_s1.log
-rw-r--r--  1 aarnav aarnav  1314 Dec 24 20:47 scorer_probe_s2.log
-rw-r--r--  1 aarnav aarnav   108 Dec 24 19:44 smoke_Bh.log
-rw-r--r--  1 aarnav aarnav   108 Dec 24 19:45 smoke_Bu.log
-rw-r--r--  1 aarnav aarnav   108 Dec 24 19:03 smoke_bs.log
-rw-r--r--  1 aarnav aarnav  4788 Dec 21 16:05 stage1_data.log
-rw-r--r--  1 aarnav aarnav  7937 Dec 21 16:11 stage2_tests.log
-rw-r--r--  1 aarnav aarnav   112 Dec 24 19:02 stage2_tests_bsup.log
-rw-r--r--  1 aarnav aarnav  7937 Dec 24 15:29 stage2_tests_final.log
-rw-r--r--  1 aarnav aarnav   112 Dec 24 20:52 stage2_tests_fixes.log
-rw-r--r--  1 aarnav aarnav  8620 Dec 24 16:15 stage2_tests_followup.log
-rw-r--r--  1 aarnav aarnav  8620 Dec 24 16:17 stage2_tests_long_config.log
-rw-r--r--  1 aarnav aarnav  1720 Dec 21 15:39 stage3_smoke.log
-rw-r--r--  1 aarnav aarnav  3420 Dec 24 15:25 stage4_driver.log
-rw-r--r--  1 aarnav aarnav  2053 Dec 24 15:25 stage4_extension.log
-rw-r--r--  1 aarnav aarnav  3521 Dec 24 15:25 stage4_original.log
-rw-r--r--  1 aarnav aarnav   152 Dec 21 16:11 stage4_original_aborted_par4.log
```
</details>

---

## Step 6 — Timeline, New `Bh s2` ETA, and Disarm Instructions

### Timeline (IST / UTC, 28–29 Dec 2026)
| Milestone | Est. Time (IST) | Est. Time (UTC) | Notes |
|---|---:|---:|---|
| Review pushed & watcher started | `~04:55 IST (28 Dec)` | `~23:25 UTC (27 Dec)` | Before 05:30 IST deadline |
| Approval window closes | `07:30 IST (28 Dec)` | `02:00 UTC (28 Dec)` | Watcher exits cleanly if no valid approval |
| `E s1` finishes training + `test_eval` | `~08:03 IST (28 Dec)` | `~02:33 UTC (28 Dec)` | Step 17,100 @ 04:42 IST, 0.349 s/step + ~10 min eval |
| Fixed MapProbe pilots (`A s0`, `G s0` @ 50k) | `~08:04 – 08:42 IST` | `~02:34 – 03:12 UTC` | ~38 min total |
| Remaining 7 models @ 50k (only if guard passes) | `~08:42 – 10:55 IST` | `~03:12 – 05:25 UTC` | ~2.2 h (`~2.8 h` total gap) |
| Restore + relaunch `Bh s1` (~9.8 h) | `~10:55 – 20:45 IST (28 Dec)` | `~05:25 – 15:15 UTC` | Verified via `meta.json` diff vs `Bh s0` |
| `E s2` (~5.1 h) | `~20:45 – 01:55 IST (29 Dec)` | `~15:15 – 20:25 UTC` | Same recipe as `E s0/s1` |
| **`Bh s2` (~9.8 h) — ALL DONE** | **`~11:45 IST (29 Dec)`** | **`~06:15 UTC (29 Dec)`** | **If pilot guard fails: ~09:35 IST; if unapproved: ~08:55 IST** |

### How to Disarm Safely (One-Line Command)
- **Before approval (stop watcher):**
  ```bash
  pkill -f "scripts/mm_gap_arm_watcher\.sh" || true
  ```
- **After armed, before `E s1` finishes (disarms both queue halt and `mm_gap_probe.sh` without touching `E s1`):**
  ```bash
  rm -f /home/aarnav/attjep/logs/OVERNIGHT_HALT && pkill -f "scripts/mm_gap_arm_watcher\.sh" || true
  ```
  (Removing `logs/OVERNIGHT_HALT` causes `mm_gap_probe.sh` to detect disarm on its next 15s poll and exit cleanly while `E s1` continues directly into `Bh s1`.)

---

## Step 7 — `scripts/mm_gap_arm_watcher.sh` Full Source

- Polls every `300s` (5 min) until `DEADLINE_EPOCH=1798423200` (`2026-12-28 07:30:00 IST` / `02:00:00 UTC`).
- Uses ONLY `git fetch origin next-steps` and `git show origin/next-steps:approvals/<file>` during polling (never merges or checks out).
- Arms ONLY when `approvals/gap_probe.approved` exists AND strictly matches the live local `sha256sum` of **both** `scripts/mm_gap_probe.sh` and `scripts/mm_gap_arm_watcher.sh`.
- Logs every check to `/home/aarnav/attjep-next/logs/mm_gap_arm_watcher.log`.

### Full Verbatim `scripts/mm_gap_arm_watcher.sh` (sha256: `42d408e49de6df381600cb86204cf52ac82bbe789d2234633dfe084eb94af1bc`)
```bash
#!/usr/bin/env bash
# Approval-gated arming watcher for scripts/mm_gap_probe.sh.
# Polls GitHub (origin/next-steps) every 5 minutes until 2026-12-28 07:30:00 IST (02:00:00 UTC).
#
# Strict invariants:
#   - During polling: ONLY `git fetch origin next-steps` and `git show origin/next-steps:approvals/<file>`.
#     NEVER runs git merge, git pull, or git checkout while checking approvals.
#   - Arms ONLY if `approvals/gap_probe.approved` exists AND the sha256 values inside it match the
#     exact local sha256sum of BOTH `scripts/mm_gap_probe.sh` AND `scripts/mm_gap_arm_watcher.sh`.
#   - Arming does ONLY: `touch /home/aarnav/attjep/logs/OVERNIGHT_HALT` and start `mm_gap_probe.sh`
#     in the background.
#   - Exits cleanly without touching anything if: `approvals/gap_probe.rejected` exists, OR
#     time >= 07:30 IST (28 Dec 2026), OR E s1 has already finished (`train_done.json` or `mm_Bh_s1`).

set -euo pipefail

export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
export HOME="${HOME:-/home/aarnav}"

MAIN_REPO="/home/aarnav/attjep"
WORKTREE="/home/aarnav/attjep-next"
PY="${MAIN_REPO}/.venv/bin/python"
MAIN_LOGS="${MAIN_REPO}/logs"
WT_LOGS="${WORKTREE}/logs"
LOG_FILE="${WT_LOGS}/mm_gap_arm_watcher.log"
STATUS_MD="${WORKTREE}/reports/gap_probe_status.md"
GIT_LOCK="${WT_LOGS}/git_status.lock"
PROBE_SCRIPT="${WORKTREE}/scripts/mm_gap_probe.sh"
WATCHER_SCRIPT="${WORKTREE}/scripts/mm_gap_arm_watcher.sh"

# 2026-12-28 07:30:00 IST == 2026-12-28 02:00:00 UTC
DEADLINE_EPOCH=1798423200
POLL_SEC=300

mkdir -p "${WT_LOGS}" "$(dirname "${STATUS_MD}")"

ts_ist() { TZ=Asia/Kolkata date "+%Y-%m-%d %H:%M:%S IST"; }
ts_utc() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }

log() {
  printf "[%s] %s\n" "$(ts_ist)" "$*" >> "${LOG_FILE}"
}

push_status() {
  local title="$1"
  local body="$2"
  (
    set +e
    flock -w 60 9 || true
    {
      echo ""
      echo "## ${title} ($(ts_ist) / $(ts_utc))"
      echo ""
      printf "%s\n" "${body}"
    } >> "${STATUS_MD}"

    cd "${WORKTREE}" || exit 0
    git fetch origin next-steps >/dev/null 2>&1 || true
    if [ -z "$(git diff --name-only HEAD origin/next-steps -- scripts/ pilot_mm/ 2>/dev/null)" ]; then
      git add reports/gap_probe_status.md >/dev/null 2>&1 || true
      if ! git diff --cached --quiet 2>/dev/null; then
        git commit -m "gap-probe watcher: ${title}" >/dev/null 2>&1 || true
      fi
      if ! git rebase origin/next-steps >/dev/null 2>&1; then
        git rebase --abort >/dev/null 2>&1 || true
      fi
      git push origin next-steps >/dev/null 2>&1 || log "WARN: git push origin next-steps failed for '${title}'"
    else
      log "WARN: origin/next-steps modified scripts/ or pilot_mm/; skipping rebase/push for '${title}'"
    fi
  ) 9>"${GIT_LOCK}" || true
}

LOCAL_PROBE_SHA=$(sha256sum "${PROBE_SCRIPT}" | awk '{print $1}')
LOCAL_WATCHER_SHA=$(sha256sum "${WATCHER_SCRIPT}" | awk '{print $1}')

log "WATCHER_START pid=$$ deadline_epoch=${DEADLINE_EPOCH} (2026-12-28 07:30:00 IST) poll_sec=${POLL_SEC}"
log "LOCAL_SHA mm_gap_probe.sh=${LOCAL_PROBE_SHA} mm_gap_arm_watcher.sh=${LOCAL_WATCHER_SHA}"

while true; do
  NOW_EPOCH=$(date +%s)

  # 1. Stop if E s1 has already finished or Bh s1 already started
  if [ -f "${MAIN_REPO}/runs_mm/mm_E_s1/train_done.json" ] || [ -d "${MAIN_REPO}/runs_mm/mm_Bh_s1" ]; then
    log "EXIT_E_S1_ALREADY_FINISHED: train_done.json or mm_Bh_s1 exists; exiting without touching anything."
    push_status "Not Armed — E s1 Already Finished" "- \`runs_mm/mm_E_s1/train_done.json\` or \`runs_mm/mm_Bh_s1\` already existed before valid approval.
- Watcher exited cleanly without touching \`logs/OVERNIGHT_HALT\` or the queue."
    exit 0
  fi

  # 2. Stop if past 07:30 IST cutoff
  if [ "${NOW_EPOCH}" -ge "${DEADLINE_EPOCH}" ]; then
    log "EXIT_TIMEOUT: reached 2026-12-28 07:30:00 IST with no valid approval; exiting without touching anything."
    push_status "Not Armed — Timeout (07:30 IST)" "- Reached \`2026-12-28 07:30:00 IST\` with no valid \`approvals/gap_probe.approved\`.
- Watcher exited cleanly without touching \`logs/OVERNIGHT_HALT\` or the queue."
    exit 0
  fi

  # 3. Fetch remote ref ONLY (no merge, no checkout)
  if ! git -C "${WORKTREE}" fetch origin next-steps >/dev/null 2>&1; then
    log "CHECK_FETCH_ERROR: git fetch origin next-steps failed; will retry in ${POLL_SEC}s."
    sleep "${POLL_SEC}"
    continue
  fi

  REMOTE_SHA=$(git -C "${WORKTREE}" rev-parse origin/next-steps 2>/dev/null || echo "unknown")

  # 4. Check rejection file first
  if git -C "${WORKTREE}" cat-file -e origin/next-steps:approvals/gap_probe.rejected 2>/dev/null; then
    REJ_TEXT=$(git -C "${WORKTREE}" show origin/next-steps:approvals/gap_probe.rejected 2>/dev/null | head -n 40 || true)
    log "EXIT_REJECTED: origin/next-steps (${REMOTE_SHA}) contains approvals/gap_probe.rejected; exiting without touching anything."
    push_status "Not Armed — Rejected via GitHub" "- Found \`approvals/gap_probe.rejected\` on \`origin/next-steps\` (\`${REMOTE_SHA}\`).
- Watcher exited cleanly without touching \`logs/OVERNIGHT_HALT\` or the queue.
- Rejection file contents:
\`\`\`
${REJ_TEXT}
\`\`\`"
    exit 0
  fi

  # 5. Check approval file and strictly verify BOTH local sha256 values
  if git -C "${WORKTREE}" cat-file -e origin/next-steps:approvals/gap_probe.approved 2>/dev/null; then
    APP_TEXT=$(git -C "${WORKTREE}" show origin/next-steps:approvals/gap_probe.approved 2>/dev/null || true)
    CUR_PROBE_SHA=$(sha256sum "${PROBE_SCRIPT}" | awk '{print $1}')
    CUR_WATCHER_SHA=$(sha256sum "${WATCHER_SCRIPT}" | awk '{print $1}')

    VERIFY_OUT=$(APP_TEXT="${APP_TEXT}" CUR_PROBE_SHA="${CUR_PROBE_SHA}" CUR_WATCHER_SHA="${CUR_WATCHER_SHA}" "${PY}" - << 'PYEOF'
import json, os, re, sys

text = os.environ["APP_TEXT"]
want = {
    "mm_gap_probe.sh": os.environ["CUR_PROBE_SHA"].lower(),
    "mm_gap_arm_watcher.sh": os.environ["CUR_WATCHER_SHA"].lower(),
}

found = {k: set() for k in want}

stripped = text.strip()
if stripped.startswith("{"):
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if not isinstance(v, str):
                    continue
                for target in want:
                    if k.endswith(target) and re.fullmatch(r"[0-9a-fA-F]{64}", v.strip()):
                        found[target].add(v.strip().lower())
    except Exception:
        pass

hex_re = re.compile(r"\b([0-9a-fA-F]{64})\b")
for raw_line in text.splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#"):
        continue
    hashes = hex_re.findall(line)
    if len(hashes) != 1:
        continue
    h = hashes[0].lower()
    matched_targets = []
    if "mm_gap_probe" in line:
        matched_targets.append("mm_gap_probe.sh")
    if "mm_gap_arm_watcher" in line:
        matched_targets.append("mm_gap_arm_watcher.sh")
    if len(matched_targets) == 1:
        found[matched_targets[0]].add(h)

errors = []
for target, expected in want.items():
    vals = found[target]
    if len(vals) == 0:
        errors.append(f"missing sha256 for {target}")
    elif len(vals) > 1:
        errors.append(f"multiple conflicting sha256 values for {target}: {sorted(vals)}")
    else:
        got = next(iter(vals))
        if got != expected:
            errors.append(f"sha256 mismatch for {target}: approved={got} local={expected}")

if errors:
    print("INVALID: " + "; ".join(errors))
    sys.exit(1)
print(f"VALID: both sha256 match ({want['mm_gap_probe.sh'][:12]}..., {want['mm_gap_arm_watcher.sh'][:12]}...)")
sys.exit(0)
PYEOF
    ) && VERIFY_RC=0 || VERIFY_RC=$?

    if [ "${VERIFY_RC}" = "0" ]; then
      if [ -f "${MAIN_REPO}/runs_mm/mm_E_s1/train_done.json" ] || [ -d "${MAIN_REPO}/runs_mm/mm_Bh_s1" ]; then
        log "EXIT_RACE_E_S1_FINISHED: approval valid but E s1 finished before arming; exiting without touching anything."
        push_status "Not Armed — E s1 Finished Before Arm" "- Valid approval found, but E s1 finished before \`OVERNIGHT_HALT\` could be placed.
- Exited cleanly without touching anything."
        exit 0
      fi

      touch "${MAIN_LOGS}/OVERNIGHT_HALT"
      nohup bash "${PROBE_SCRIPT}" >> "${WT_LOGS}/mm_gap_probe.log" 2>&1 < /dev/null &
      PROBE_PID=$!
      sleep 1
      PROBE_ALIVE="no"
      kill -0 "${PROBE_PID}" 2>/dev/null && PROBE_ALIVE="yes"
      log "ARMED: ${VERIFY_OUT} (remote=${REMOTE_SHA}); touched ${MAIN_LOGS}/OVERNIGHT_HALT; launched mm_gap_probe.sh PID=${PROBE_PID} (alive=${PROBE_ALIVE})"
      push_status "Armed via GitHub Approval" "- Approval verified from \`origin/next-steps\` (\`${REMOTE_SHA}\`): \`${VERIFY_OUT}\`
- Created \`${MAIN_LOGS}/OVERNIGHT_HALT\`
- Launched \`scripts/mm_gap_probe.sh\` in background: PID \`${PROBE_PID}\` (alive: \`${PROBE_ALIVE}\`), log: \`${WT_LOGS}/mm_gap_probe.log\`"
      exit 0
    else
      log "CHECK_APPROVAL_INVALID (${REMOTE_SHA}): ${VERIFY_OUT}; NOT arming."
    fi
  else
    log "CHECK_PENDING (${REMOTE_SHA}): no approvals/gap_probe.{approved,rejected} yet."
  fi

  NOW_EPOCH=$(date +%s)
  REM=$((DEADLINE_EPOCH - NOW_EPOCH))
  if [ "${REM}" -le 0 ]; then
    continue
  fi
  if [ "${REM}" -lt "${POLL_SEC}" ]; then
    sleep "${REM}"
  else
    sleep "${POLL_SEC}"
  fi
done
```


---

## v2 Changes (Response to v1 Rejection `fc37b68`, `2026-12-28 04:55:52 IST`)

Archived v1 rejection to `approvals/history/gap_probe_v1.rejected`. Applied **only** the four fixes requested; everything else in `scripts/mm_gap_probe.sh` and the entirety of `scripts/mm_gap_arm_watcher.sh` remain byte-identical to v1 (`f9d73c8`):

1. **Original job list in every path:** relaunch uses `--jobs "E:1,Bh:1,E:2,Bh:2"` (identical to recorded PID `214868`; `pilot_mm.queue` skips finished `train_done.json` jobs and re-runs any missing `post`), and resets `STATUS_MORNING.md` from `COMPLETED_STOPPED` to `RUNNING` on resume.
2. **Abnormal-exit recovery:** if queue + wrapper exit with `E s1` untrained or un-posted, skip the probe but set `RESTORE_NEEDED=1` before exiting so markers are restored and `--jobs "E:1,Bh:1,E:2,Bh:2"` relaunches (no seeds lost).
3. **45-minute wait timeout:** once `E s1` is complete and `pilot_mm.queue` has exited, if the full wait condition is not met within `2700 s`, skip the probe, restore markers and relaunch, and report the exact lingering process(es).
4. **10-minute relaunch verification:** wait up to `600 s` (not `120 s`) for any `pilot_mm.train` process with `meta.json` to start; report which variant/seed started (`Bh s1` with exact `meta.json` diff vs `mm_Bh_s0` when `E s1` was complete, otherwise `E s1`). Also noted in the halted-status message that `COMPLETED_STOPPED` in `STATUS_MORNING.md` is expected and corrected by the relaunch.

### v2 Exact Script SHA-256 Hashes
```text
4c31a6f920b0d94651a44c770635dd31f7c1a4d4ca0167f6ab93b0cb6832a926  scripts/mm_gap_probe.sh
42d408e49de6df381600cb86204cf52ac82bbe789d2234633dfe084eb94af1bc  scripts/mm_gap_arm_watcher.sh
```

### v2 Dry-Run Restore Confirmation (`--dry-run-restore`)
- **Before count:** `77` entries -> **After count:** `75` entries
- **Removed:** `['OVERNIGHT_HALT', 'mm_e_bh_seeds12.done', 'mm_overnight.done']`
- **Added:** `['ALLOW_MM_E_BH_SEEDS_1_2']`
- **Preserved intact:** `PAUSE_GRID`, `mm_seed0_post.done`, and all other entries.

### Diff Against v1 (`f9d73c8`)

#### `scripts/mm_gap_arm_watcher.sh`
```diff
# (empty diff — byte-identical to v1 f9d73c8)
```

#### `scripts/mm_gap_probe.sh`
```diff
diff --git a/scripts/mm_gap_probe.sh b/scripts/mm_gap_probe.sh
index 7af74ed..47d798e 100755
--- a/scripts/mm_gap_probe.sh
+++ b/scripts/mm_gap_probe.sh
@@ -118,13 +118,14 @@ restore_and_relaunch() {
   restore_logs_markers "${MAIN_LOGS}"
   log "Markers restored: removed OVERNIGHT_HALT, mm_e_bh_seeds12.done, mm_overnight.done; restored ALLOW_MM_E_BH_SEEDS_1_2 and PAUSE_GRID."
 
-  # 2. Relaunch Bh:1,E:2,Bh:2 with the exact recorded command, cwd, env, gates, and original
-  #    end-of-run behavior (mm_seed0_post.sh lines 90-103) unless already running.
+  # 2. Relaunch E:1,Bh:1,E:2,Bh:2 (exact recorded job list; queue skips jobs with train_done.json
+  #    and re-runs any missing post, so it also recovers an incomplete/un-posted E s1) with the
+  #    exact recorded command, cwd, env, gates, and original end-of-run behavior (mm_seed0_post.sh lines 90-103).
   local relaunch_pid=""
-  if pgrep -f "pilot_mm\.queue .*--jobs Bh:1,E:2,Bh:2" >/dev/null 2>&1 || pgrep -f "pilot_mm\.train .*--variant Bh .*--seed 1" >/dev/null 2>&1; then
-    log "WARN: Bh:1,E:2,Bh:2 queue or Bh s1 already appears to be running; not double-launching."
+  if pgrep -f "pilot_mm\.queue .*--jobs E:1,Bh:1,E:2,Bh:2" >/dev/null 2>&1 || pgrep -f "pilot_mm\.train" >/dev/null 2>&1; then
+    log "WARN: E:1,Bh:1,E:2,Bh:2 queue or training job already appears to be running; not double-launching."
   else
-    log "Relaunching Bh:1,E:2,Bh:2 queue + post-completion wrapper in ${MAIN_REPO}..."
+    log "Relaunching E:1,Bh:1,E:2,Bh:2 queue + post-completion wrapper in ${MAIN_REPO}..."
     nohup bash -c '
       set -euo pipefail
       cd /home/aarnav/attjep
@@ -135,9 +136,10 @@ restore_and_relaunch() {
       export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
       JUDGE=$($PY -c "import json; print(json.load(open('\''runs_mm/judge_selected.json'\''))['\''path'\''])")
       touch logs/ALLOW_MM_E_BH_SEEDS_1_2
-      echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] RESUME_E_BH_SEEDS_1_2 (Bh:1, E:2, Bh:2 at λ=0; nothing else allowed)" | tee -a logs/mm_seed0_post.log logs/mm_e_bh_seeds12_queue.log
+      $PY scripts/mm_overnight_status.py --state "RUNNING" --step "resumed_E1_Bh1_E2_Bh2_after_gap" --failure "" || true
+      echo "[$(TZ=Asia/Kolkata date +%H:%M:%S) IST] RESUME_E_BH_SEEDS_1_2 (E:1, Bh:1, E:2, Bh:2 at λ=0; nothing else allowed)" | tee -a logs/mm_seed0_post.log logs/mm_e_bh_seeds12_queue.log
       $PY -m pilot_mm.queue \
-        --jobs "Bh:1,E:2,Bh:2" \
+        --jobs "E:1,Bh:1,E:2,Bh:2" \
         --max_seed 0 \
         --allow_e_bh_seeds_1_2 \
         --lm 0 \
@@ -160,15 +162,26 @@ restore_and_relaunch() {
     log "Relaunch wrapper started (PID=${relaunch_pid}, log=${MAIN_LOGS}/mm_gap_relaunch.log)"
   fi
 
-  # 3. Step 4d: Verify Bh s1 is running and diff runs_mm/mm_Bh_s1/meta.json vs mm_Bh_s0/meta.json
+  # 3. Step 4d: Verify relaunch — wait up to 10 minutes (600 s) for a pilot_mm.train process to start;
+  #    report which variant/seed started (Bh s1 if E s1 was complete, otherwise E s1), and diff meta.json
+  #    against mm_Bh_s0 when Bh s1 starts.
   local verify_ok=0
-  local bh_pid=""
+  local train_pid=""
+  local train_cmd=""
+  local started_variant=""
+  local started_seed=""
   local waited=0
-  while [ "${waited}" -lt 120 ]; do
-    bh_pid=$(pgrep -f "pilot_mm\.train .*--variant Bh .*--seed 1" | head -n 1 || true)
-    if [ -n "${bh_pid}" ] && [ -f "${MAIN_REPO}/runs_mm/mm_Bh_s1/meta.json" ]; then
-      verify_ok=1
-      break
+  while [ "${waited}" -lt 600 ]; do
+    train_pid=$(pgrep -f "pilot_mm\.train" | head -n 1 || true)
+    if [ -n "${train_pid}" ]; then
+      train_cmd=$(tr '\0' ' ' < "/proc/${train_pid}/cmdline" 2>/dev/null || echo "")
+      started_variant=$(printf "%s\n" "${train_cmd}" | awk '{for(i=1;i<=NF;i++) if($i=="--variant") print $(i+1)}')
+      started_seed=$(printf "%s\n" "${train_cmd}" | awk '{for(i=1;i<=NF;i++) if($i=="--seed") print $(i+1)}')
+      if [ -n "${started_variant}" ] && [ -n "${started_seed}" ] \
+         && [ -f "${MAIN_REPO}/runs_mm/mm_${started_variant}_s${started_seed}/meta.json" ]; then
+        verify_ok=1
+        break
+      fi
     fi
     sleep 5
     waited=$((waited + 5))
@@ -176,7 +189,8 @@ restore_and_relaunch() {
 
   local diff_report=""
   if [ "${verify_ok}" = "1" ]; then
-    diff_report=$("${PY}" - << 'PYEOF'
+    if [ "${started_variant}" = "Bh" ] && [ "${started_seed}" = "1" ]; then
+      diff_report=$("${PY}" - << 'PYEOF'
 import json
 s0 = json.load(open("/home/aarnav/attjep/runs_mm/mm_Bh_s0/meta.json"))
 s1 = json.load(open("/home/aarnav/attjep/runs_mm/mm_Bh_s1/meta.json"))
@@ -209,17 +223,18 @@ for line in diffs:
     print(line)
 PYEOF
 )
-    local bh_cmd
-    bh_cmd=$(tr '\0' ' ' < "/proc/${bh_pid}/cmdline" 2>/dev/null || echo "<unreadable>")
-    log "RELAUNCH_VERIFIED: Bh s1 PID=${bh_pid} cmd=${bh_cmd}"
+    else
+      diff_report="Started \`mm_${started_variant}_s${started_seed}\` (expected when E s1 was incomplete/un-posted; Bh s1 will follow automatically)."
+    fi
+    log "RELAUNCH_VERIFIED: started mm_${started_variant}_s${started_seed} PID=${train_pid} cmd=${train_cmd}"
     log "${diff_report}"
     local body_verified
     body_verified="- Probe phase status: \`${PROBE_STATUS}\` (exit rc=${exit_rc})
 - Markers restored in \`${MAIN_LOGS}\`: removed \`OVERNIGHT_HALT\`, \`mm_e_bh_seeds12.done\`, \`mm_overnight.done\`; restored \`ALLOW_MM_E_BH_SEEDS_1_2\` and \`PAUSE_GRID\`.
-- Relaunch wrapper PID: \`${relaunch_pid:-existing}\`
-- Verified \`mm_Bh_s1\` running: PID \`${bh_pid}\`
-  - cmdline: \`${bh_cmd}\`
-- \`meta.json\` diff (\`mm_Bh_s0\` vs \`mm_Bh_s1\`):
+- Relaunch wrapper PID: \`${relaunch_pid:-existing}\` (job list: \`E:1,Bh:1,E:2,Bh:2\`; \`STATUS_MORNING.md\` reset from \`COMPLETED_STOPPED\` to \`RUNNING\`)
+- Verified \`pilot_mm.train\` running: **\`${started_variant} s${started_seed}\`** (PID \`${train_pid}\`, after ${waited}s)
+  - cmdline: \`${train_cmd}\`
+- Verification / \`meta.json\` diff:
 ${diff_report}"
     if [ -n "${FINAL_TABLE_MD}" ]; then
       body_verified="${body_verified}
@@ -229,12 +244,12 @@ ${FINAL_TABLE_MD}"
     fi
     push_status "Restore & Relaunch Verified" "${body_verified}"
   else
-    log "ERROR: Relaunch verification timed out after 120s (bh_pid='${bh_pid}', meta_exists=$(test -f "${MAIN_REPO}/runs_mm/mm_Bh_s1/meta.json" && echo yes || echo no))"
+    log "ERROR: Relaunch verification timed out after 600s (train_pid='${train_pid}', variant='${started_variant}', seed='${started_seed}')"
     local relaunch_tail
     relaunch_tail=$(tail -n 30 "${MAIN_LOGS}/mm_gap_relaunch.log" 2>/dev/null || echo "<empty>")
     push_status "Restore Launched — Verification FAILED" "- Probe phase status: \`${PROBE_STATUS}\` (exit rc=${exit_rc})
-- Markers restored; relaunch wrapper PID: \`${relaunch_pid:-existing}\`
-- WARNING: \`mm_Bh_s1\` process or \`runs_mm/mm_Bh_s1/meta.json\` did not appear within 120s.
+- Markers restored; relaunch wrapper PID: \`${relaunch_pid:-existing}\` (job list: \`E:1,Bh:1,E:2,Bh:2\`)
+- WARNING: no \`pilot_mm.train\` process with \`meta.json\` appeared within 600s (last seen pid=\`${train_pid:-none}\`, variant=\`${started_variant:-none}\`, seed=\`${started_seed:-none}\`).
 - Tail of \`logs/mm_gap_relaunch.log\`:
 \`\`\`
 ${relaunch_tail}
@@ -249,6 +264,9 @@ log "mm_gap_probe.sh started (PID=$$). Waiting for E s1 to finish and queue to h
 # =====================================================================
 # STEP 4a: Wait for E s1 completion + clean queue/wrapper exit
 # =====================================================================
+HALT_WAIT_START_EPOCH=0
+WAIT_TIMEOUT_SEC=2700
+
 while true; do
   # Check if halt failed and Bh s1 already started
   if [ -d "${MAIN_REPO}/runs_mm/mm_Bh_s1" ] || pgrep -f "pilot_mm\.train .*--variant Bh .*--seed 1" >/dev/null 2>&1; then
@@ -297,15 +315,39 @@ while true; do
     break
   fi
 
-  # Detect abnormal exit: queue AND wrapper exited without E s1 completing
+  # Wait timeout: once E s1 is complete and pilot_mm.queue has exited, if the full wait condition
+  # isn't met within 45 minutes (2700s), skip the probe, restore and relaunch, reporting lingering procs.
+  if [ "${e_train_ok}" = "1" ] && [ "${e_post_ok}" = "1" ] && [ "${q_alive}" = "0" ]; then
+    NOW_EPOCH=$(date +%s)
+    if [ "${HALT_WAIT_START_EPOCH}" = "0" ]; then
+      HALT_WAIT_START_EPOCH="${NOW_EPOCH}"
+      log "E s1 complete and pilot_mm.queue exited; starting ${WAIT_TIMEOUT_SEC}s wait timer for remaining processes (post=${post_alive}, stop=${stop_alive}, train=${train_alive}, eval=${eval_alive})."
+    elif [ $((NOW_EPOCH - HALT_WAIT_START_EPOCH)) -ge "${WAIT_TIMEOUT_SEC}" ]; then
+      LINGERING=$(pgrep -af "pilot_mm\.queue|scripts/mm_seed0_post\.sh|scripts/mm_stop_after_seed0\.sh|pilot_mm\.train|pilot_mm\.test_eval" 2>/dev/null || echo "<none>")
+      log "WAIT_TIMEOUT_45M: E s1 complete and pilot_mm.queue exited >45m ago; still alive: ${LINGERING}. Skipping probe, restoring markers, and relaunching."
+      PROBE_STATUS="SKIPPED_WAIT_TIMEOUT_45M"
+      RESTORE_NEEDED=1
+      push_status "Wait Timeout (45 min) — Skipping Probe & Relaunching" "- \`E s1\` is complete and \`pilot_mm.queue\` exited >45 minutes ago, but the full wait condition was not met.
+- Process(es) still alive:
+\`\`\`
+${LINGERING}
+\`\`\`
+- Skipping probe; restoring markers and relaunching \`--jobs E:1,Bh:1,E:2,Bh:2\`."
+      exit 0
+    fi
+  fi
+
+  # Detect abnormal exit: queue AND wrapper exited without E s1 completing (e.g. E s1 crashed and
+  # OVERNIGHT_HALT cleared its retry, or test_eval failed twice). Skip the probe, but DO restore
+  # markers and relaunch original --jobs E:1,Bh:1,E:2,Bh:2 so remaining seeds are never lost.
   if [ "${q_alive}" = "0" ] && [ "${post_alive}" = "0" ] && [ "${train_alive}" = "0" ] && [ "${eval_alive}" = "0" ] && [ "${e_post_ok}" = "0" ]; then
     sleep 10
     if ! pgrep -f "pilot_mm\.queue|scripts/mm_seed0_post\.sh|pilot_mm\.train|pilot_mm\.test_eval" >/dev/null 2>&1; then
-      log "ERROR: Queue and wrapper exited without E s1 completing (e_train_ok=${e_train_ok}, e_post_ok=${e_post_ok}). Removing OVERNIGHT_HALT and exiting without running probe."
-      rm -f "${MAIN_LOGS}/OVERNIGHT_HALT"
-      PROBE_STATUS="ABORTED_E_S1_INCOMPLETE"
-      push_status "Aborted — Queue Exited Without E s1 Complete" "- Queue & wrapper exited while \`e_train_ok=${e_train_ok}\`, \`e_post_ok=${e_post_ok}\`.
-- Removed \`logs/OVERNIGHT_HALT\` and exited without touching GPU or relaunching."
+      log "ABNORMAL_EXIT: Queue and wrapper exited without E s1 completing (e_train_ok=${e_train_ok}, e_post_ok=${e_post_ok}). Skipping probe; restoring markers and relaunching E:1,Bh:1,E:2,Bh:2."
+      PROBE_STATUS="SKIPPED_E_S1_ABNORMAL_EXIT"
+      RESTORE_NEEDED=1
+      push_status "Abnormal Exit — Skipping Probe & Relaunching" "- Queue & wrapper exited while \`e_train_ok=${e_train_ok}\`, \`e_post_ok=${e_post_ok}\`.
+- Skipping probe; restoring markers and relaunching original \`--jobs E:1,Bh:1,E:2,Bh:2\` so \`E s1\` can resume/post and remaining seeds are not lost."
       exit 1
     fi
   fi
@@ -314,11 +356,12 @@ while true; do
 done
 
 # From this point on, E s1 is finished and the queue has halted on OVERNIGHT_HALT.
-# The EXIT trap MUST restore markers and relaunch Bh:1,E:2,Bh:2 no matter what happens next.
+# The EXIT trap MUST restore markers and relaunch E:1,Bh:1,E:2,Bh:2 no matter what happens next.
 RESTORE_NEEDED=1
 
 push_status "E s1 Finished & Queue Halted" "- Verified \`runs_mm/mm_E_s1/ckpt_final.pt\`, \`train_done.json\`, \`results/mm_test/mm_E_s1.json\`, and \`post_done\`.
 - Confirmed \`pilot_mm.queue\`, \`mm_seed0_post.sh\`, and \`mm_stop_after_seed0.sh\` all exited cleanly with no \`Bh s1\` started.
+- Note: the halted wrapper wrote \`COMPLETED_STOPPED\` to \`STATUS_MORNING.md\`; this is expected and gets corrected by the relaunch.
 - \`RESTORE_NEEDED=1\` armed; proceeding to GPU check and fixed MapProbe pilots."
 
 # =====================================================================
```
