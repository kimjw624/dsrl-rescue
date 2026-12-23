# The tuning of 2026-12-23

The first settings were safe but slow: the filter braked hard near trees and sometimes hung in front of a gap. This page
says why, what changed, and what it brings. [method.pdf](method.pdf) still describes the first version; the three
changes below come on top of it. `evaluate.py` flies both (`first` and `full`).

## Why it was slow

1. **Too much room for the final hover.** A plan counts as safe only if it ends where the vehicle can stay. The filter
   always reserved the radius of the whole hover set there (0.40 m), even for a vehicle that had almost stopped.
2. **Escapes only led away.** In front of a tree, half "go on" and half "go back" cancel out. The vehicle stood still.
3. **The fade was blind.** The task share fell with the distance to the nearest obstacle, no matter whether the planned
   escape had plenty of room.

## What changed

**1. The room follows the remaining motion** (`tight_hover`). At a hover ending with level *V(x)*, the plan reserves

&nbsp;&nbsp;&nbsp;&nbsp; ρ(x) = ρ_xy · √(V(x) / c_B)  instead of  ρ_xy.

The hover controller never lets *V* grow, and {V ≤ s² c_B} is the hover set shrunk by *s*, so the vehicle stays within
s ρ_xy of its anchor. What the wind adds is in the hover tube, as before. Check: `check.py --only hover`.

**2. Escapes past the obstacle** (third entry 1 in `variants`). Three of the six recoveries now fly along the free
direction closest to the target, and 25° to each side of it:

&nbsp;&nbsp;&nbsp;&nbsp; v_ref = min(v_i, cruise) · (R(α_i) e_free + Σ_trees push) / max(‖·‖, 1).

e_free is the smallest turn away from the target whose ray keeps `free_margin` (0.5 m) beyond the drone's circle to
every tree, with a preference for the side chosen before. Moving obstacles are not in e_free; the certificate judges
them. The guarantee does not depend on this choice: any law can serve as a recovery, because only its simulated
trajectory is certified. Check: `check.py --only kernel` recomputes 900 certificates from the equations.

**3. The choice among certified candidates.**

&nbsp;&nbsp;&nbsp;&nbsp; max −‖W(u − u_task)‖ + `stay` · [same escape as before] + `ahead` · [escape goes past]
&nbsp;&nbsp;&nbsp;&nbsp; with λ ≤ min(s / `fade_slack`, λ_last allowed + `rise`).

*s* is the room that the candidate's **own certified trajectory** keeps beyond tube and margins. The task share may fall
at once but grows by at most 0.05 per step, which keeps the commands calm.

| setting | first | now |
|---|---|---|
| `variants` | 0.5 m/s at 0°, ±90°; 1.5 m/s at 0°, ±60°, all away | away: 1 m/s at 0°, 2 m/s at ±60°; past: 2 m/s at 0°, ±25° |
| `tight_hover` | – | true |
| `free_margin`, `past_push` | – | 0.5 m, 0.5 m |
| `fade_off`, `fade_slack` | 1.0 m, – | off, 0.3 m |
| `rise`, `stay`, `ahead` | – | 0.05, 0.2, 0.3 |

**For a slow computer** (`per_step`): `tarot650.yaml` tries 3 of the 6 escapes per step, the one flown last and two
others in turn. Still 9 candidates, but all six escapes are in use.

## What it brings

First settings → **tuned**, the same new missions for both. Time: mean, a mission that does not arrive counts as 45 s.
Clearance: beyond the drone's circle, only 5 % of the missions come closer. Roughness: changes of the body-rate command [rad/s per s].

**Contacts while a certificate was valid: 0 in 2,120 flights** with the tuned settings inside the assumptions.

| speed, scene | n | time [s] | arrive [%] | contacts | tree clearance [m] | moving clearance [m] | roughness | largest tilt [deg] |
|---|---|---|---|---|---|---|---|---|
| 2 m/s, dense trees | 160 | 19.3 → **10.0** | 88 → **100** | 0 | 0.35 → **0.33** | – | 8.7 → **8.5** | 14 → **16** |
| 2 m/s, crossing obstacles | 160 | 14.3 → **11.6** | 100 | 0 | 0.37 → **0.33** | 0.51 → **0.47** | 8.6 → **8.2** | 15 → **16** |
| 2 m/s, wandering obstacles | 160 | 14.8 → **11.4** | 100 | 0 | 0.36 → **0.34** | 0.41 → **0.43** | 8.6 → **8.2** | 15 → **17** |
| 2 m/s, two pursuers | 160 | 15.7 → **11.9** | 97 → **98** | 5 → **4** | 0.43 → **0.34** | 0.15 → **0.34** | 8.8 → **8.3** | 15 → **17** |
| 1 m/s, dense trees | 120 | 28.2 → **17.5** | 78 → **100** | 0 | 0.46 → **0.39** | – | 7.4 → **7.0** | 11 → **13** |
| 1 m/s, crossing obstacles | 120 | 22.1 → **19.4** | 99 → **100** | 0 | 0.47 → **0.39** | 0.48 → **0.49** | 6.6 → **6.8** | 12 → **13** |
| 1 m/s, wandering obstacles | 120 | 20.2 → **17.5** | 100 | 0 | 0.47 → **0.40** | 0.41 → **0.46** | 6.0 → **6.5** | 12 → **14** |
| 1 m/s, two pursuers | 120 | 21.6 → **23.0** | 91 → **98** | 9 → **1** | 0.50 → **0.46** | 0.00 → **0.24** | 7.6 → **9.2** | 14 → **15** |

Other conditions:

| case, scene | n | time [s] | arrive [%] | contacts | tree clearance [m] | moving clearance [m] | roughness | largest tilt [deg] |
|---|---|---|---|---|---|---|---|---|
| steering, 2 m/s, dense trees | 80 | 11.4 → **10.0** | 100 | 0 | 0.53 → **0.45** | – | 6.9 → **7.4** | 18 → **19** |
| steering, 2 m/s, crossing obstacles | 80 | 12.8 → **11.3** | 100 | 0 | 0.68 → **0.50** | 0.59 → **0.54** | 8.6 → **8.2** | 16 → **19** |
| steering, 2 m/s, wandering obstacles | 80 | 12.9 → **10.5** | 100 | 0 | 0.65 → **0.50** | 0.44 | 8.6 → **7.7** | 16 → **18** |
| steering, 2 m/s, two pursuers | 80 | 16.0 → **11.4** | 95 → **99** | 4 → **1** | 0.73 → **0.51** | 0.14 → **0.33** | 8.9 → **7.9** | 15 → **17** |
| slow vehicle | 80 | 22.3 → **13.9** | 85 → **100** | 0 | 0.34 → **0.33** | 0.69 → **0.55** | 10.5 → **9.9** | 15 → **17** |
| harsh vehicle | 120 | 22.6 → **16.1** | 92 → **100** | 0 | 0.33 → **0.34** | 0.70 → **0.68** | 12.9 → **11.9** | 19 |
| 3 m/s, dense trees | 80 | 17.8 → **8.2** | 85 → **100** | 0 | 0.27 → **0.32** | – | 9.6 → **9.4** | 19 |
| 3 m/s, crossing obstacles | 80 | 11.6 → **9.3** | 100 | 0 | 0.29 → **0.33** | 0.85 → **0.51** | 9.5 → **9.1** | 19 |
| Tarot setting, 1 m/s, dense trees | 80 | 29.3 → **17.2** | 69 → **100** | 0 | 0.53 → **0.46** | – | 7.0 → **7.4** | 11 → **14** |
| Tarot setting, 1 m/s, crossing obstacles | 80 | 23.1 → **20.4** | 100 | 0 | 0.56 → **0.46** | 0.47 → **0.53** | 6.5 → **7.4** | 12 → **13** |
| Tarot setting, 1 m/s, wandering obstacles | 80 | 22.4 → **18.8** | 100 | 0 | 0.56 → **0.45** | 0.40 → **0.49** | 6.4 → **7.1** | 13 → **14** |
| Tarot setting, 1 m/s, two pursuers | 80 | 26.8 → **21.1** | 85 → **91** | 12 → **6** | 0.59 → **0.50** | 0.00 | 8.6 → **7.0** | 12 → **14** |

Beyond the assumptions, one at a time (dense trees and crossing obstacles, 2 m/s; here contacts under a certificate are possible: 53 with the tuned settings):

| case | n | time [s] | arrive [%] | contacts | tree clearance [m] | moving clearance [m] | roughness | largest tilt [deg] |
|---|---|---|---|---|---|---|---|---|
| delay 0.35 s | 80 | 43.1 → **26.5** | 8 → **65** | 74 → **28** | -0.03 | -0.01 → **0.08** | 8.1 → **9.2** | 62 → **60** |
| push 2.5 m/s² | 80 | 28.3 → **27.1** | 65 → **66** | 13 → **12** | -0.01 → **0.00** | 0.60 → **0.75** | 6.0 → **6.7** | 26 |
| push changes by 1.5 m/s³ | 80 | 21.5 → **15.2** | 95 → **98** | 0 → **2** | 0.09 → **0.06** | 0.62 → **0.39** | 9.0 → **9.2** | 22 → **21** |
| obstacles 1.5 m/s | 80 | 21.9 → **12.7** | 85 → **100** | 0 | 0.34 → **0.33** | 0.55 → **0.12** | 9.6 → **9.2** | 14 → **16** |
| obstacles 2 m/s | 80 | 22.3 → **18.0** | 82 | 1 → **14** | 0.33 | 0.28 → **-0.01** | 9.4 → **9.3** | 15 → **17** |
| obstacle data 0.25 s old | 80 | 22.0 → **13.9** | 86 → **100** | 0 | 0.36 → **0.33** | 0.57 → **0.33** | 10.0 → **9.3** | 14 → **16** |

Contacts over all missions inside the assumptions: 30 → **12** of 2,120 (all with pursuers; paired exact test p = 0.004).

**What got worse.** The vehicle flies closer to trees (mostly 0.02 to 0.10 m less at the 5 % quantile, up to 0.22 m with the
steering task), tilts up to 3° more, and needs a little longer when two pursuers chase it at 1 m/s. It relies more on the speed
bound of the obstacles: at twice the assumed speed, contacts rise from 1 to 14 of 80. **Set `v_c` to what your obstacles
really do**, and the escapes that lead away faster than that. For 2 m/s:

```yaml
filter: '{"v_c": 2.0, "variants": [[1,0], [2.5,60], [2.5,-60], [2,0,1], [2,25,1], [2,-25,1]]}'
```

With this, the same 80 missions have no contact and take 13.8 s.

**Narrowest gap** in a closed row of trees, 1 m/s, 20 missions per width: x500 (radius 0.35 m) 1.8 → **1.6 m**; Tarot
(0.52 m) more than 2.2 → **1.9 m**.

**Computing time** per step: 9 % more with 30 candidates, 6 % more with the 9 of the Tarot setting.

## What did not help

Tried one at a time on 40 missions per case: other tilt limits (20°, 25°), harder braking, other look-aheads (0.8 s,
1.4 s), other gains, more blends (9), more directions (8 escapes). Each changed the flight time by less than 10 %, some
for the worse. Handing over to the learned hover policy earlier (reflex only below 0.6 m) was much worse: 5 % of the
missions arrived. Weakening the fade alone made the flight fast but rough, and halved the distance to the trees.

## How it was tested

About 110 settings on 40 missions per case (seeds 3000 on). The choice was then fixed and flown on missions that no
setting had seen (seeds 4000 on); the tables show only those. `evaluate.py` uses seeds 2000 on, so its missions are new
as well. **Not tested yet with these settings:** PX4 SITL, the Raspberry Pi, a vehicle.
