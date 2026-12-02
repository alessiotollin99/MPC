# Exercise: a mini MPC of grout irrigation, end to end

Build, by yourself, a small version of the irrigation MPC of `carm/mpc/`:
a three-state model of one borehole, its CasADi version, the horizon NLP by
multiple shooting, and the receding-horizon loop. Then use it to see, in a
model small enough to understand completely, the things the real study
showed: the meaning of λ, the tail-off at the end of the horizon, the effect
of the horizon length and of a terminal credit, and what feedback does
against a wrong model.

Background: `mpc-concepts.md` (same folder).

**Rules**

- Don't open `carm/mpc/twin.py`, `horizon.py` or `closed_loop.py` until you
  have finished task 5. Afterwards, reading them is task 9.
- Write everything yourself, no AI. Use the CasADi and IPOPT documentation.
- Rough effort: 1–2 weeks part-time. Tasks 1–5 are the core; 6–8 are
  experiments.

**About the expected numbers.** They come from a reference solution written
to check this exercise. Small differences in your implementation (smoothing
constants, initial guesses, tolerances) will move them in the third
significant digit. Large differences mean something is wrong. Where no
expected result is given, the question is open: find out.

---

## The model

One borehole, hourly steps (Δt = 3600 s). The state at hour k is

    x_k = (θ_k, T_k, Tf_k)

- θ: water content of the grout [-]
- T: temperature of the grout and near ground, one lumped node [°C]
- Tf: fluid temperature at the heat pump [°C]

The input is u_k, the water injected in hour k [m³/h]. The building load Q_k
[W] is given: Q > 0 is cooling (heat removed from the building), Q < 0 is
heating, Q = 0 is the pump off.

### One step, from x_k to x_{k+1}

1. **Heat pump efficiency**, from the step-start fluid temperature (as the
   real twin does: no iteration):

       EER_k = e0 − e1 · (Tf_k − 20)
       COP_k = c0 + c1 · (Tf_k − 5)

2. **Heat into the ground and electric work:**

       q_k = Q_k · (1 + 1/EER_k)    if Q_k > 0   (heat rejected to the ground)
       q_k = Q_k · (1 − 1/COP_k)    if Q_k < 0   (heat extracted, q < 0)
       q_k = 0                       if Q_k = 0

       W_k = Q_k / EER_k  or  −Q_k / COP_k  (0 with the pump off),  × Δt / 3.6e6   [kWh]

   The sign of Q_k is known in advance, so the `if`s are fixed per step: in
   CasADi they become plain Python branches on a number, not on a symbol.

3. **Water balance:**

       S_k  = (θ_k − θr) / (θs − θr)                     saturation [-]
       D_k  = D_sat · (S_k² + 1e-12)^(m/2)               drainage [m³/h], a smooth |S|^m
       E_k  = c_e · q_k  if Q_k > 0, else 0              evaporation [m³/h]
       A_k  = V·θ_k + u_k − V·θr                         water above residual [m³]
       L_k  = smin(D_k + E_k, A_k)                       loss, at most the water available
       θ_{k+1} = (V·θ_k + u_k − L_k) / V

   with the smooth minimum

       smin(a, b) = (a + b − sqrt((a − b)² + ε²)) / 2

   Without the cap, evaporation could dry the grout below residual. A plain
   `min` would be exact but not differentiable, and IPOPT needs smooth
   functions (concepts §4.4).

4. **Conductance between grout and fluid**, from the new water content:

       S_{k+1}  = (θ_{k+1} − θr) / (θs − θr)
       UA_{k+1} = UA_dry + dUA · (S_{k+1}² + 1e-8)^(1/4)          a smooth sqrt(S)

5. **Ground temperature:**

       T_{k+1} = T_k + Δt / C · (q_k − G · (T_k − T_far))

6. **Fluid temperature:**

       Tf_{k+1} = T_{k+1} + q_k / UA_{k+1}

Wetter grout → larger UA → fluid closer to the ground temperature → lower
Tf in cooling (higher EER) and higher Tf in heating (higher COP). That is the
whole mechanism of the real study, in one equation.

### Parameters

| Symbol | Value | Unit | Meaning |
|---|---:|---|---|
| Δt | 3600 | s | step |
| V | 5.9 | m³ | grout volume |
| θs, θr | 0.417, 0.03 | - | saturated and residual water content |
| D_sat | 0.04 | m³/h | drainage at saturation |
| m | 8 | - | drainage exponent (slow drainage far from saturation) |
| c_e | 1.6e-6 | m³/(W·h) | evaporation per W rejected |
| ε | 1e-4 | m³ | smoothing of `smin` |
| UA_dry, dUA | 400, 200 | W/K | conductance dry, and its gain at saturation |
| C | 7e8 | J/K | heat capacity of the lumped ground node |
| G, T_far | 200, 12 | W/K, °C | coupling to the far field |
| e0, e1 | 6, 0.25 | -, 1/K | EER curve |
| c0, c1 | 5, 0.12 | -, 1/K | COP curve |
| u_max | 2.3 | m³/h | irrigation bound |

Initial state: x₀ = (θr, 15 °C, 18 °C), a dry grout.

### Load

    Q(h) = 3000 · max(0, sin(2π · ((h mod 24) − 6) / 24))   W,   h = 0, 1, 2, …

A cooling day: pump on from 6:00 to 18:00, peak 3 kW at noon, off at night.
For heating use −Q(h).

These numbers are made up to behave like the real case. The saving with
water is larger than the real one (about 10 % instead of 3–5 %), which only
makes the effects easier to see.

---

## Task 1: simulate the model in NumPy

Write `step(x, u, Q, p) -> (x_next, W)` and `simulate(x0, u, Q, p)`.

**Checks:**
- With no water, θ stays at residual: 0.0300 (the smoothing leaves about
  3e-5 above it: why?).
- 7 cooling days, no water: electric work ≈ 29.24 kWh; 21 days ≈ 89.32 kWh.
- 1.5 m³ in the very first hour, then nothing, 28 days:
  - cooling: θ ≈ 0.27 after one day, ≈ 0.065 after 28 days;
  - heating: θ ≈ 0.28 after one day, still ≈ 0.23 after 28 days.

  Explain the difference from the equations. This is the result behind
  "water in heating stays for months".

## Task 2: the same step in CasADi

Make `step` work on CasADi symbols too (one function for both, or a second
one), and wrap it in a `casadi.Function`.

**Check:** on a few states and inputs, the CasADi function and the NumPy one
agree to roundoff (≈ 1e-15). This is the "twin seam" of the real project:
the symbolic model must equal the numeric one before you optimise with it.

## Task 3: the horizon NLP

Over N = 168 hours (7 days) from x₀, minimise

    J = Σ_k W_k + λ · Σ_k u_k

by **multiple shooting**: the states x₀ … x_N are decision variables, with
`x_{k+1} = step(x_k, u_k, Q_k)` as equality constraints. Bounds:
0 ≤ u_k ≤ u_max, θ_k ≤ θs, θ_k ≥ θr/2.

Use `casadi.Opti` or `nlpsol`, with IPOPT. Initialise the states with a
forward simulation of the initial guess for u.

**Checks:**
- **Feasibility:** simulate the optimal u forward in NumPy; it reproduces
  the NLP's states.
- **Bounds:** 0 ≤ u ≤ u_max hold exactly. If you see tiny negative values,
  look up IPOPT's `bound_relax_factor`.
- **Expected results** (from dry, 7 days, "saving" against no water):

  | λ [kWh/m³] | water [m³] | saving |
  |---:|---:|---:|
  | 0.01 | 6.43 | 10.0 % |
  | 0.1 | 2.95 | 9.45 % |
  | 0.3 | 1.78 | 8.77 % |
  | 1 | 0.89 | 6.91 % |
  | 3 | 0.35 | 3.97 % |
  | 10 | 0 | 0 |

- Look at the water per day of the horizon. At λ = 0.1 you should see about
  2 m³ on day 1 (filling the dry grout), about 0.22 m³/day after, and
  nothing on day 7. At λ ≥ 1 all the water is on day 1. That is the tail-off
  (concepts §3).

**Experiments:**
- **Scaling.** Write the decision variable in m/s instead of m³/h (divide by
  A_irr · Δt, with A_irr = 1.41 m²: values of order 1e-5). In the reference
  solution, the m/s version (with IPOPT's default bound relaxation) failed
  at λ = 0.1 and 10. Switching to m³/h and `bound_relax_factor = 0` fixed
  both; separate the two causes yourself. Find out why scaling matters to
  an interior-point method.
- **Single shooting** (optional). Keep only u as variables and simulate the
  states inside the objective. Compare iterations, time and robustness.

## Task 4: what λ means

- **Marginal condition.** From the table of task 3, compute the slope
  −ΔW/ΔV between neighbouring λ. Check that it lies between the two λ
  (concepts §2.2). For example, between λ = 0.3 and 1 it should be about
  0.6 kWh/m³.
- **Dual view.** Solve instead: minimise Σ W_k subject to Σ u_k ≤ 1.776 m³
  (keep λ = 1e-6 so that the saturation bound does not degenerate). Read the
  constraint's Lagrange multiplier (`opti.dual(...)`). It should be about
  0.30: the λ that gave 1.776 m³ (concepts §2.3).
- **Average vs. marginal.** For each λ, compute saving / water. Why is it
  always larger than λ?

## Task 5: the receding-horizon loop

21 days (the load must cover 21 days + one horizon). Each day at hour 0:
solve the horizon NLP from the plant's current state, apply the first 24 h
to the plant (your NumPy model), move on.

- Warm-start each solve from the **held plan**: the previous plan shifted by
  a day, padded with zeros.
- Also solve from a **wet guess** (u_max in the first hour, 0.05 m³/h after)
  and keep the converged plan of lower objective.
- **Check the solver status of every solve.** If no start converged, apply
  the held plan. Never apply the iterate of a failed solve: in the reference
  solution, applying them silently made the loop pulse 2.3 m³ every three
  days and use five times the water.

**Expected results** (same model as plant, 21 days, no water: 89.32 kWh):

| λ | horizon | electric work | water | J = W + λ·V |
|---:|---:|---:|---:|---:|
| 0.03 | 48 h | 80.15 kWh | 13.5 m³ | 80.55 |
| 0.03 | 168 h | 80.15 kWh | 13.5 m³ | 80.55 |
| 0.03 | 336 h | 80.15 kWh | 13.5 m³ | 80.55 |
| 0.3 | 48 h | 82.93 kWh | 1.67 m³ | 83.43 |
| 0.3 | 168 h | 81.00 kWh | 3.62 m³ | 82.09 |
| 0.3 | 336 h | 81.00 kWh | 3.63 m³ | 82.09 |
| 1 | 48 h | 85.86 kWh | 1.05 m³ | 86.92 |
| 1 | 168 h | 82.46 kWh | 1.84 m³ | 84.29 |
| 1 | 336 h | 81.42 kWh | 2.58 m³ | 84.00 |

**Questions:**
- Why does the horizon not matter at λ = 0.03, and matter a lot at λ = 1?
  Relate it to the plans' water per day of the horizon.
- Compute the **revision**: the water applied on each day over what the
  previous plan had for it. Why is it exactly 1 with a perfect model at
  λ = 0.03 (hint: the principle of optimality)? What goes wrong with this
  ratio at λ = 1?
- Is the 168 h loop at λ = 1 on the front of task 3 run over 21 days, or
  above it? What does the 336 h loop tell you?

## Task 6: a terminal credit

Add to J a credit for the water left in the grout at the end of the horizon:

    J = Σ W_k + λ · Σ u_k − λ · V · (θ_N − θ_0)

so the controller pays only for the water that leaves the grout
(concepts §3.6).

**Expected:** at λ = 1 with a 168 h horizon, J ≈ 84.00 (water 2.57 m³),
the same as the 336 h horizon without the credit. At λ = 0.03 and 0.3
nothing changes.

**Questions:** why does it work? Look at the plans' last day with and
without the credit. When could this credit overvalue the water?

## Task 7: feedback against a wrong model

Keep the controller's model as it is, but give the plant different
parameters: D_sat × 1.5 and UA_dry × 0.9.

**Expected** (168 h horizon):

| λ | electric work | water | revision |
|---:|---:|---:|---:|
| 0.03 | 81.42 kWh | 14.8 m³ | 1.12 |
| 0.3 | 82.39 kWh | 4.02 m³ | 1.21 |

**Open questions, find out:**
- **Open loop.** Solve once over the 21 days with the controller's model,
  apply the whole plan to the mismatched plant without re-planning, and
  compare with the closed loop. That difference is what feedback buys.
- **Wrong state.** Give the controller θ + 0.05 instead of the plant's θ at
  each decision (a biased sensor). What happens to the water used?

This is the beginning of the "real MPC" question (concepts §4.2): feedback
is worth something only when the model or the information is wrong.

## Task 8: open experiments

- **Heating.** Repeat tasks 3 and 5 with the heating load. Compare the
  saving per m³ with cooling, and the shape of the plans. Explain both from
  task 1.
- **Local optima.** Solve the 7-day NLP from a zero guess and from the wet
  guess, at several λ. In the reference solution, both gave the same optimum
  in this model. In the real problem the zero guess got stuck at "no water"
  on a dry grout (ticket 06). What is different? Hint: compare the slope of
  UA(S) at S = 0 here (a square root) with the real conductivity law, and
  think about evaporation eating small amounts of water. Try
  `UA = UA_dry + dUA · S` instead.
- **Horizon and cost.** Time one NLP at N = 48, 168, 336 and 672. How does
  the cost grow, and why does multiple shooting keep it reasonable?

## Task 9: read the real code

Now open the real implementation and find each piece of yours:

| Your mini MPC | The real code |
|---|---|
| `step` in NumPy | `carm/rom/` (the v1 reduced step) and the full-order model as plant |
| `step` in CasADi | `carm/mpc/twin.py` (`SymbolicTwin`) |
| `smin` for the residual floor | the smooth floor in `twin.py` |
| horizon NLP, bounds, objective | `carm/mpc/horizon.py` (`HorizonNLP`, `Strategy`) |
| receding loop, held plan, wet guess, fallback | `carm/mpc/closed_loop.py` (`ClosedLoop`) |
| plans per day of the horizon | `carm/mpc/study.py` (`horizon_profile`) |

For each, note what the real code does that yours does not, and why
(31 reduced coordinates instead of one temperature, the property law of
the grout, the energy balance solved for `Tf1`, …). Stop wherever you
could not have written it yourself, and work out that part.

## Questions to answer in your own words

Write a short answer to each before you consider the exercise done. They
are the questions a reviewer or a committee will ask.

1. What is λ, in one sentence, and why is it not a penalty?
2. Why does the slope of the front equal λ?
3. Why do the plans stop irrigating before the horizon ends, and why does
   that mostly not matter?
4. When does it matter, and what are two ways to fix it?
5. Why multiple shooting rather than single shooting?
6. Why must the model be smooth, and how did you handle the `min`?
7. What does feedback correct, and what can it not correct?
8. With a perfect model and a perfect forecast, is it still MPC?
