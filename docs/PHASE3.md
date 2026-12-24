# Phase III: settings from real flights

Phase I trains the recovery, Phase II the task policy. Phase III changes neither. It corrects the numbers of the filter
that describe the vehicle, from its own flight logs, in this order (each step uses the result of the one before):

1. **Identify** the delay `D` and the thrust scale against battery voltage.
2. **Tune** the gain `K` of the plan's tracking law on the logged residuals. No flight is needed to judge a gain.
3. **Calibrate** the tube, separately for horizontal position, height and speed.
4. **Choose** the settings that only select among certified candidates (`fade_slack`, `rise`, `stay`, `ahead`, `free_margin`,
   cruise speed) by trial on the vehicle. They cannot break the certificate.

```bash
pip install pyulog
python3 scripts/phase3.py logs/*.ulg --hover 0.731          # --hover: thrust setpoint that gives 1 g on this vehicle
```

It prints the delay, the thrust line, the size of each error source, the factor each flight needs and a gain, and writes
`phase3.json`. **It changes no setting**, and the filter does not read the file yet: today `delay` and one `tube_gain` for all
axes can be entered by hand; the gain and factors per axis need a change in `tube.py` and `model.py` and a new run of `check.py`.

## The replay

A logged flight gives three residuals at every moment s, whatever controller was flying:

    d_s  = dv/dt - (a_cmd(s - D) R e3 - g e3)     push that the model does not know
    w_s  = omega_measured - omega_cmd(s - D)      error of the rate loop
    wp_s = dp/dt - v                              corrections of the state estimator

For a plan made at time t, with the push estimate d_hat of that time, the tracking error follows

    e_{k+1} = A e_k - B K (e_k + n_k) + dt [wp, d - d_hat(t), w]_k,      no feedback during the first D seconds,

and its score is the largest |e_k| / tube_k over the plan. The residuals do not depend on K, so any gain can be judged on them.
That holds while the tuned gain stays moderate: the rate-loop error does grow with much larger commands (`--rate` limits them).

The factor is 1.1 x the largest of the flights' 99 % scores. The 1.1 covers what the replay underestimates against the
truth in simulation (2 to 10 %). With n flights, a new flight of the same kind stays below the largest of them with
probability n / (n + 1): 5 flights 83 %, 19 flights 95 %. A flight in more wind than any before it is not of the same kind.

## Data flights

| Flight | Shows | How |
|---|---|---|
| normal flights, 60 s or more, 19 or more in all, on at least three days with different wind | tube factors per axis | any mode, as many as there are |
| the same with RTK or motion capture | error of the estimate (`--noise`), which no other log shows | reference logged on the same clock |
| short, clear roll and pitch steps, 3 to 5 deg, 0.5 s | delay, rate loop | 20 steps per axis |
| hover from a full to a low battery | thrust line | 30 s at each of five voltages |
| straight passes at 1, 2 and 3 m/s and full stops from each | drag, braking (`a_evade`, `react`) | three each, free field |
| a person or vehicle walking and running past the sensor | `v_c`, `a_c`, `hazard_err`, `hazard_latency` | tracker output and a reference |

Rates: position 50 Hz, attitude 100 Hz, rates and rate setpoints 200 Hz. `ros2/dsrl_rescue_bridge/config/logger_topics.txt` asks PX4 for that; put it on
the SD card as `etc/logging/logger_topics.txt`. In PX4 1.17 this list **replaces** the default topics, so take it off again
after the data flights. It has not been tried on a flight controller yet; look for dropouts in the first log.
