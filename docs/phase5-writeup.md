# Phase 5: benchmark and write-up

PLAN.md Phase 5: a final benchmark table across policies × difficulty levels × seeds (mean ± 95% CI), write-up
videos (chase cam + depth view picture-in-picture), and the README, a W&B report and a model card.

Status:

- [x] Benchmark: 4 policies × 3 seeds × 6 conditions, 72 evaluations (§1, [benchmark.md](benchmark.md))
- [x] Video tooling: a chase camera that follows the heading, and the depth view as a picture-in-picture (§2)
- [x] Write-up videos of the final policy (§2)
- [x] README ([../README.md](../README.md))
- [x] Model card on Hugging Face and a W&B report (§3)
- [x] The Phase 2 ablations, deferred to here: no proximity shaping, no curriculum, ring resolution; 3 seeds each (§4,
  [ablations.md](ablations.md))

## 1. The benchmark

**Policies**, three seeds each (the W&B runs are listed in [benchmark.md](benchmark.md)):

| Policy | What it is | From |
|---|---|---|
| Teacher (privileged) | lidar ring + 4 nearest obstacles; heading and soft-ceiling terms | Phase 3 §9 |
| Depth student, feed-forward | CNN + MLP, distilled from the heading-only teacher | Phase 3 §6.1 |
| Depth student, GRU | CNN + GRU, distilled from the teacher above | Phase 3 §10.1 (the Phase 3 result) |
| Depth student, GRU, randomized | the same, teacher and student trained under domain randomization | Phase 4 §5.1 (the Phase 4 result) |

**Conditions:**
- held-out levels 1, 3, 5, 7 and 9: test seed 1001, 60 layouts per level that training never saw;
- level 5 under full randomization (Phase 4 §2's levels; the depth policies also get depth noise × 2).

1000 episodes per cell and seed, which is PLAN.md §7's protocol. One box per checkpoint ran its six conditions
(`p5-bench-*`, at most four at a time); `scripts/benchmark_table.py` collects the results from Hugging Face and
computes the mean over seeds ± a 95% CI from Student's t (t = 4.30 for 3 seeds).

**Success (%)**:

| Policy | L1 | L3 | L5 | L7 | L9 | L5 randomized |
|---|---:|---:|---:|---:|---:|---:|
| Teacher (privileged) | 98.6 ± 2.1 | 97.1 ± 1.0 | 93.4 ± 2.5 | 81.4 ± 5.0 | 58.1 ± 15.5 | 50.8 ± 8.6 |
| Depth student, feed-forward | 95.5 ± 15.0 | 97.6 ± 1.2 | 92.9 ± 6.3 | 88.2 ± 8.1 | 69.5 ± 31.1 | 41.7 ± 28.9 |
| Depth student, GRU | 99.7 ± 0.5 | 98.4 ± 0.7 | 94.5 ± 0.7 | 87.8 ± 4.4 | 70.4 ± 9.7 | 54.2 ± 18.9 |
| Depth student, GRU, randomized | 99.0 ± 2.5 | 97.8 ± 2.4 | 92.9 ± 3.5 | 84.5 ± 4.7 | 61.2 ± 25.5 | 81.9 ± 16.9 |

Collision rates are in [benchmark.md](benchmark.md).

1. **The depth students match the teacher at levels 1–5 and beat it at 7–9.** At level 7 the teacher manages 81.4%
   and the students 84.5–88.2%; at level 9, 58.1% against 61.2–70.4%. This is despite the students seeing 90° ahead
   where the teacher sees 360° around.
2. **The GRU student is the most consistent:** ± 0.7 at level 5 against ± 6.3 for the feed-forward student.
3. **Randomization training is what makes a policy robust:** 81.9% at level 5 fully randomized, against 41.7–54.2% for
   every policy trained without it (the teacher included). It costs 1.6 points at nominal level 5 (92.9% against
   94.5%).
4. **Wide intervals are seed-to-seed differences, and they're real.** The feed-forward student's L1 interval comes from
   one seed (s42) climbing out of the arena in 11.2% of level-1 episodes, a habit copied from its teacher (Phase 3 §8).
   Level 9 varies a lot by seed for every policy.
5. **The level-5 numbers agree with the phase notes** within their noise. These use 1000 episodes; the phase notes
   used 2000. For example, the randomized GRU students get 81.9% fully randomized here against 83.6% in Phase 4 §5.1.
6. **Not solved:** level 9 (0.6 m gaps, 12 obstacles per 100 m²) for any policy, and thin poles, which are the main
   cause of collisions throughout.

Cost: about $6 for the 12 benchmark boxes.

## 2. Write-up videos

Phase 3 §7's first video showed two problems. The chase camera sat at a fixed world offset and ended up inside
obstacles, and it showed nothing of what the policy sees. Both are fixed (commit `46af0fb`):

- **`play.py --chase_heading`** keeps Isaac Lab's viewport camera behind and above env 0's drone along its smoothed
  heading. It updates the camera controller's eye and look-at offsets every step. The space just behind the drone is
  space it has just flown through, so it's free.
- **Depth frames:** with `--video` on the depth task, `play.py` saves env 0's depth observation after every recorded
  step (`videos/<name>/depth_env0.npz`, uploaded with the video).
- **`scripts/compose_video.py`** (local, ffmpeg) overlays the depth image, near = bright, as a framed
  picture-in-picture in the top-right corner, aligned frame by frame. A CPU test composes a synthetic clip and checks
  the inset.

Getting the recording made took four attempts:
1. A box that Brev listed RUNNING never accepted ssh. I deleted it.
2. Brev had no capacity for either rendering-capable instance type.
3. `git fetch` hung while the laptop slept.
4. The launch whose network calls came back to life created a box just as I stopped it, so that box was orphaned and
   I deleted it.

The fifth launch worked (Nebius timed out in DEPLOYING and the launcher fell back to Crusoe). It recorded the Phase 4
policy, the seed-42 randomized GRU student (`0g9bvtcl`), with `--chase_heading`, 1500 frames at 50 fps (30 s) per clip:

| Clip | Condition | Contact sheet |
|---|---|---|
| `p5-final-l5-depth-pip.mp4` | held-out level 5, nominal | [p5-final-l5.png](images/p5-final-l5.png) |
| `p5-final-l5-randomized-depth-pip.mp4` | held-out level 5, full randomization, depth noise × 2 | [p5-final-l5-randomized.png](images/p5-final-l5-randomized.png) |

The randomized recording run's evaluation scored 88.0% over its 100 episodes (95% CI 80.2–93.0), in line with the
benchmark's 81.9 ± 16.9. In both clips the camera stays behind the drone and never ends up inside an obstacle, and the
inset shows what the policy reacts to: near obstacles bright, the far field dark, and the dropout specks of the noise
model (denser in the randomized clip). The contact sheets in `docs/images/` show one frame every 2 s.

The composed MP4s (6–7 MB each) are not in git (`*.mp4` is ignored). The raw videos and depth frames are on Hugging
Face next to the student's checkpoint (`runs/drone_nav_depth_distill/2026-11-23_20-42-56_p4-distill-gru-dr-s42/play/`,
W&B run `86lv5vaj`); `scripts/compose_video.py` rebuilds the composed ones from them.

Cost: about $1.02 for the recording box.

## 3. Model card and W&B report

- **Model card:** [https://huggingface.co/vedssharma/isaac-rl-drone-nav](https://huggingface.co/vedssharma/isaac-rl-drone-nav), from [model-card.md](model-card.md) (uploaded as the repo's `README.md`). It says
  which checkpoint to use (the randomized GRU student), the input and output layout, a loading snippet (checked on
  CPU: `drone_nav` installs without Isaac Sim), the benchmark, the limitations and every benchmark checkpoint. The
  contact sheets and the two composed videos are in the repo's `media/`. The repo has no license yet, and the card
  says so.
- **W&B report:** [the report](https://forge.coreweave.com/vedssharma1/isaac-rl/reports/isaac-rl:-a-quadrotor-that-flies-through-clutter-from-depth-alone--VmlldzoxODM2NDEwMQ==), built by `scripts/wandb_report.py` from the same run list as
  `benchmark_table.py`. It has the summary, the contact sheet, the benchmark table with per-run bar charts for each
  condition, the teacher's and the students' training curves, and the lessons. Each run set is filtered by run ID,
  checked to select exactly its policy's three seeds (one earlier failed `p4-distill-gru-dr-s42` run shares a name).
  The report is visible to whoever can see the W&B project; it is not public.

## 4. Ablations

PLAN.md's Phase 2 ablations, which Phase 2 left partly done and moved here: (a) no proximity shaping, (b) no
curriculum, (c) the number of lidar rays, and (d) 3 seeds of each. Each is the final teacher
(`p3-teacher-heading-alt`: 4 nearest obstacles, heading and soft-ceiling terms) with one setting changed, trained
1500 iterations, and evaluated on held-out levels 5, 7 and 9 exactly like the benchmark (test seed 1001, 60 layouts,
1000 episodes, collision radius 0.1 m). The baseline is the benchmark's teacher (§1), so it needed no new runs.
`scripts/ablation_table.py` writes [ablations.md](ablations.md), which lists the W&B runs.

| Variant | L5 success | L7 success | L9 success | L5 collisions | L9 collisions | Time-outs, L7 · L9 | Δ L5 success |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: the benchmark teacher | 93.4 ± 2.5 | 81.4 ± 5.0 | 58.1 ± 15.5 | 6.4 ± 2.4 | 41.6 ± 15.7 | 0/0/0 · 0/0/0 |  |
| (a) No proximity shaping | 91.0 ± 8.4 | 71.2 ± 57.9 | 46.7 ± 68.6 | 8.2 ± 9.1 | 35.9 ± 13.0 | 0/36/0 · 0/49/0 | -2.4 |
| (b) No curriculum | 95.5 ± 2.1 | 86.3 ± 9.4 | 64.6 ± 17.5 | 3.8 ± 1.7 | 34.0 ± 14.1 | 0/0/0 · 0/0/0 | +2.0 |
| (c) Coarser ring, 20° | 89.3 ± 15.0 | 66.3 ± 67.7 | 39.0 ± 69.4 | 10.7 ± 15.0 | 34.4 ± 17.2 | 46/0/0 · 41/0/37 | -4.1 |
| (c) Finer ring, 5° | 89.9 ± 5.4 | 80.0 ± 5.4 | 56.3 ± 3.4 | 9.4 ± 3.8 | 42.2 ± 5.5 | 0/0/0 · 0/0/0 | -3.5 |

Time-outs are per seed (s42/s1/s2, % of episodes): the episode ran out of time without hitting anything, so the drone
stalled. Mean speed in those runs is 1.5–1.8 m/s against 2.6–2.8 m/s for the rest.

1. **No single change beats the baseline, except dropping the curriculum.** Random fixed levels score at least as
   well as the curriculum on every seed and level: 95.5% against 93.4% at level 5, 64.6% against 58.1% at level 9,
   with fewer collisions. The level-5 intervals overlap, so "the curriculum isn't needed for this teacher" is the
   safe reading, not "it hurts". A possible reason, not tested: the curriculum ends with most envs on level 9
   (57–87% across the baseline's three seeds), so it trains little on the middle levels, where random levels keep a
   uniform mix.
2. **The proximity term isn't what keeps collisions down.** Without it, level-5 collisions are 8.2% against 6.4%,
   within noise, which agrees with Phase 2 §6's sweep. But one seed of three (s1) stalls on 36% of level-7 and 49%
   of level-9 episodes. That is weak evidence, one seed, that the term helps a policy learn to keep moving in dense
   clutter.
3. **A coarser ring (20°) is the worst variant.** Two seeds of three stall at level 9 (41% and 37% of episodes), one
   of them at level 7 too, and level-5 collisions rise to 10.7%.
4. **A finer ring (5°) doesn't help.** It is consistent across seeds but 3.5 points lower at level 5 (89.9% ± 5.4)
   with more collisions (9.4%). That agrees with Phase 2 §9, where the 5° ring hit poles exactly as often as the 10°
   one. A plausible reason, not tested: the exact positions of the 4 nearest obstacles are already an input, so finer
   ray spacing adds little.
5. **Means hide stalling.** The wide intervals for (a) and (c, 20°) come from a seed that stalls, not from more
   crashes, which is why the table shows time-outs per seed. The baseline, (b) and (c, 5°) never stall.

So the baseline's 10° ring and proximity term hold up, and the curriculum can go. The students weren't retrained:
the benchmark teacher stays the teacher.

**Launcher problems found on the way**, all fixed on this branch:
- **Installs failing on an unrelated apt source.** Two boxes, then a third, failed the Isaac Sim install because
  `apt-get update` failed on InfluxData's repository (a mirror mid-sync) that the box image includes. Nothing we
  install comes from it; `install_isaac.sh` now carries on when `apt-get update` fails, and the install step that
  follows still fails loudly if the Ubuntu indexes are missing.
- **Verification racing W&B.** The no-curriculum s42 run trained fine, but W&B still said `running` a second after
  it exited, so verification failed and its evaluations were skipped. `launch.py` now waits up to 2 minutes for the
  run to finish on W&B. Its evaluations were run afterwards with `--script play`.
- **`brev delete` failing intermittently** (API errors) left four finished boxes up for about 20 minutes. I deleted
  them by hand; the launcher retries every ~11 minutes on its own.
- **An AWS box that never answered ssh** (no-proximity s2): the launcher gave up after 40 minutes, as designed.
- **An orphaned box.** The rerun of that seed was creating its box when the Claude Code session ended. The launcher
  died with the session and the box sat idle for 17.5 hours until `reap.py` found it. The next rerun ran under
  `nohup`, so it would have survived the session.

Cost: about $59. The 12 ablations and their evaluations took about $19 ($16.38 recorded by the launcher, plus about
$3 for two runs whose cost wasn't recorded). The AWS box that never answered took about $3 more. The orphaned box
took about $38 (17.5 h at $2.18/h), the biggest single waste of the project.
