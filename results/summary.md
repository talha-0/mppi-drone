Backend: numpy. 50 seeds per condition (0 to 49). Total wall time 194 s.

| Condition | Through gate | Crashed | Shut out | Time to gate, mean (min to max) | Smallest clearance, worst run | Rollouts that hit, mean | Mean change in commanded accel per step |
|---|---|---|---|---|---|---|---|
| Still pillars, K = 1000 | 49 / 50 | 0 | 1 | 8.92 s (8.85 to 9.05) | 0.43 m | 28.9 % | 1.39 m/s^2 |
| Still pillars, K = 20 | 0 / 50 | 0 | 50 | n/a | n/a | 21.6 % | 6.06 m/s^2 |
| Moving pillars, K = 1000 | 50 / 50 | 0 | 0 | 7.74 s (7.70 to 7.80) | 0.48 m | 14.4 % | 1.10 m/s^2 |
| Moving pillars, K = 20 | 9 / 50 | 0 | 41 | 8.91 s (8.40 to 9.40) | 0.41 m | 19.7 % | 5.91 m/s^2 |
| Moving pillars, K = 1000, rollouts assume pillars stand still | 0 / 50 | 50 | 0 | n/a | n/a | 30.4 % | 1.64 m/s^2 |
| Still pillars, K = 1000, gate held open | 50 / 50 | 0 | 0 | 9.07 s (8.95 to 9.40) | 0.43 m | 22.7 % | 1.25 m/s^2 |
| Still pillars, K = 20, gate held open | 50 / 50 | 0 | 0 | 11.03 s (9.85 to 12.50) | 0.37 m | 17.9 % | 6.02 m/s^2 |

Smallest clearance is over runs that got through the gate; n/a means none did.

| Time per control step (median) | K = 20 | K = 1000 | K = 10000 | K = 100000 |
|---|---|---|---|---|
| cupy, Tesla T4 | 63.4 ms | 68.5 ms | 59.5 ms | 437.7 ms |
| numpy, Apple M4 Pro CPU, 12 cores | 1.0 ms | 5.2 ms | 42.5 ms | 471.9 ms |
| numpy, x86_64 CPU, 2 cores | 3.4 ms | 27.5 ms | 218.3 ms | 2450.1 ms |
