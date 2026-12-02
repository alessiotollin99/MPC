# Exercise: state estimation, from an open-loop copy to MHE

A second exercise, independent of the mini MPC. It uses its own small model,
a heated room, so that you can learn the estimation methods without the
borehole getting in the way. Only the last task (optional) brings them
back into the mini MPC.

**Rules**

- Write everything yourself, no AI. NumPy for tasks 1–5, CasADi + IPOPT
  for task 6 (and the Jacobians of task 5, if you want).
- Fix the random seed (`np.random.default_rng(0)`) so that your runs can be
  repeated. Numbers that depend on the noise will differ from anyone
  else's: checks on them are qualitative or statistical.
- Rough effort: one week part-time. Tasks 1–4 are the core.

---

## Where an estimator sits

In the mini MPC you have two models:

- the **plant**: the "reality", which you simulate and which owns the true state x;
- the **controller's model**: the one inside the NLP.

At every decision the controller reads x directly from the plant. In a real
system that is impossible: the plant gives you only a few noisy
**measurements** y (a temperature, not the water content). The estimator is
a third block between the two:

    today:            plant ──── x ─────────────────────────► MPC ──u──► plant

    with estimator:   plant ── y ──► estimator ── x̂ ──► MPC ──u──► plant
                                        ▲                      │
                                        └───────── u ──────────┘

The estimator contains *a copy of the controller's model*, and at each step:

1. **predicts**: x̂⁻ = f(x̂, u), the model alone, like your `step`;
2. **corrects**: compares the predicted measurement h(x̂⁻) with the real y,
   and moves x̂⁻ by an amount proportional to the difference (the
   *innovation*). How much, and in which direction for each state, is the
   *gain*.

All the methods below are this predict–correct loop. They differ only in
how they choose the gain.

**On the names.** Your MPC is a *receding horizon* controller: at each
decision it looks N steps **into the future**. *Moving Horizon Estimation*
(MHE, task 6) is its mirror image: at each step it looks at the last N
measurements **in the past** and solves an NLP for the state trajectory
that explains them best.

---

## The model

A room heated by a heat pump, two thermal nodes, step Δt = 900 s:

    x_k = (Ti_k, Tw_k)

- Ti: room air (and furniture) temperature [°C], **measured**
- Tw: walls and floor, a heavy node [°C], **not measured**

Inputs, both known: the heating power P_k [W] and the outdoor temperature
To_k [°C].

    Ti_{k+1} = Ti_k + Δt/Ci · ( P_k + Hiw·(Tw_k − Ti_k) + Hio·(To_k − Ti_k) )  + w1_k
    Tw_{k+1} = Tw_k + Δt/Cw · ( Hiw·(Ti_k − Tw_k) + Hwo·(To_k − Tw_k) )        + w2_k
    y_k      = Ti_k + v_k

w is the *process noise* (what the model does not know), v the
*measurement noise* (the sensor). Both are zero-mean Gaussian and
independent from step to step.

| Symbol | Value | Unit | Meaning |
|---|---:|---|---|
| Δt | 900 | s | step |
| Ci, Cw | 2e6, 3e7 | J/K | capacities of air and walls |
| Hiw | 400 | W/K | air ↔ walls |
| Hio, Hwo | 50, 100 | W/K | air ↔ outside, walls ↔ outside |
| σ_w1, σ_w2 | 0.05, 0.01 | K | std of the process noise per step |
| σ_v | 0.2 | K | std of the sensor |

Inputs, with h the hour of the day:

    P(h)  = 3000 W  between 6:00 and 22:00, 0 otherwise
    To(h) = 5 + 5 · sin(2π · (h − 9) / 24)   °C

True initial state x₀ = (18, 16) °C. Simulate 7 days (672 steps) unless a
task says otherwise.

---

## Task 1: the plant and an open-loop copy

Write the plant (`step` with noise, `simulate` that returns the true states
and the measurements y). Then run a "naive estimator": the same model
**without noise and without correction**, started from a wrong guess
x̂₀ = (18, 10) °C.

**Checks:**
- The model is linear: write it as x_{k+1} = A x_k + B u_k + w_k with
  u = (P, To) and y = C x + v. The eigenvalues of A are ≈ 0.787 and
  ≈ 0.996. Convert them to time constants in hours: ≈ 1.0 h and ≈ 61 h.
- Plot the error Tw − T̂w of the naive estimator. It shrinks, but at the
  pace of the slow time constant: how many days until it is below 1 K?

**Question:** the error goes away by itself, so why is it not enough? Think
of what happens if the plant also has noise, and of an unstable system.

## Task 2: observability, and a fixed-gain observer

**Observability.** Can Tw be reconstructed from Ti alone? Build the
observability matrix [C; C·A] and check its rank (2: yes). Then change the
model so that the answer becomes "no" (which parameter would you set to
zero?) and explain physically why.

**Fixed-gain observer (Luenberger).** Correct the prediction with a gain
L = (l1, l2) that you choose by hand:

    x̂_{k+1} = A x̂_k + B u_k + L · (y_k − C x̂_k)

Try a few values: L = (0, 0) is task 1, then small and large values for
l1 and l2.

**Questions:**
- What does l2 do that l1 cannot? Why can Tw be corrected at all, since it
  is never measured?
- With large gains the error starts quickly but then the estimate is
  noisy. Why? There is a trade-off here: trusting the model vs trusting the
  sensor. The Kalman filter chooses this trade-off for you.

## Task 3: the Kalman filter

State a covariance P_k (2×2) with the estimate. The noise covariances are
Q = diag(σ_w1², σ_w2²) and R = σ_v². Look up the predict and update
equations of the discrete Kalman filter (any textbook, or Wikipedia) and
implement them. Start from x̂₀ = (18, 10) and a P₀ that says how unsure you
are about this guess.

**Checks:**
- P_k and the gain K_k converge to constants within a day or two, whatever
  P₀ you choose (P does not depend on the measurements: why?). The steady
  state, after the update: K ≈ (0.141, 0.034), standard deviations
  ≈ 0.075 K on Ti and ≈ 0.051 K on Tw. Compare with
  `scipy.linalg.solve_discrete_are`.
- The real error stays inside ±2σ (from P) about 95 % of the time.
- The innovations y_k − C x̂⁻_k have zero mean and no correlation between
  consecutive steps. That is how you check a filter on real data, where
  the true state is unknown.

**Questions:**
- Multiply Q by 100, then R by 100. What changes in K and in the estimate,
  and why?
- σ on Tw is smaller than the sensor's 0.2 K, even though Tw is never
  measured. How?

## Task 4: a disturbance the model does not know

Give the plant an internal gain that the model does not have: +800 W into
the air node between 10:00 and 16:00 (sun, people). Keep the filter of
task 3 unchanged.

**Check:** the estimate becomes biased, and the innovations stop having
zero mean.

Now **augment the state**: x = (Ti, Tw, d), where d [W] is an unknown
power into the air node, modelled as a random walk (d_{k+1} = d_k + w3_k).
Choose σ_w3 yourself.

**Questions:**
- Does the bias go away? Plot d̂ against the true gain.
- How does σ_w3 trade the speed of d̂ against its noise?
- This is the standard trick of *offset-free MPC*: an MPC given (Ti, Tw, d̂)
  can compensate a model error that it could not otherwise see. Which
  error in the mini MPC's task 7 could be handled this way?

## Task 5: an unknown parameter, the EKF

Now Hiw is unknown: the true value stays 400 W/K, the model believes 250.
Augment the state with it: x = (Ti, Tw, Hiw), Hiw a slow random walk.
The model is now **nonlinear** (Hiw multiplies (Tw − Ti)), so the Kalman
filter does not apply as it is. The *Extended* Kalman filter (EKF) uses the
same equations, with A replaced at each step by the Jacobian of f at the
current estimate. You can write it by hand, or get it from CasADi
(`ca.jacobian`) exactly as IPOPT gets its derivatives.

**Checks (qualitative):**
- Ĥiw moves towards 400 over a few days.
- It moves mostly at some hours of the day and almost not at others.

**Questions:**
- At which hours does Ĥiw learn, and why? Look at the size of (Tw − Ti):
  when it is small, Hiw has no effect on what you measure. Its variance in
  P shows it too.
- Turn off the heating (P = 0 always). What happens to Ĥiw?
- This is the same problem as estimating θ in the borehole: θ is visible
  only through UA(S), and UA matters only when heat is flowing. In which
  hours of the mini MPC's load could θ be estimated from Tf, and in which
  not?

## Task 6: Moving Horizon Estimation

At each step k, solve an NLP over the last M steps (try M = 16, 48, 96):

- decision variables: the states x_{k−M} … x_k (the augmented state of
  task 5) and the process noises w;
- constraints: x_{j+1} = f(x_j, u_j) + w_j, which is **multiple shooting**,
  exactly as in your horizon NLP, and bounds 100 ≤ Hiw ≤ 1000;
- cost: Σ (y_j − C x_j)² / σ_v² + Σ wᵀ Q⁻¹ w, plus an *arrival cost* on
  x_{k−M}: how far it is from the previous estimate of that same state,
  weighted by the inverse of a covariance (keep it fixed to start with,
  e.g. the EKF's P at that step).

Use x_k of the solution as the estimate x̂_k. Warm-start each NLP with the
previous one shifted by one step, as you did in the receding loop.

**Checks:**
- With a long window and good weights, MHE and the EKF give nearly the
  same estimate on this problem.
- Start the EKF and MHE from a bad guess, Hiw = 50: the EKF can propose
  values outside the physical range, MHE cannot.

**Questions:**
- Compare one step of MHE with one decision of your MPC. What is the same
  (variables, constraints, solver), and what is mirrored?
- What does M trade, in accuracy and in time per step?
- What does the arrival cost stand for? What happens to the estimate if
  you drop it?

## Task 7 (optional): close the loop in the mini MPC

Back in the mini MPC: the controller no longer reads x from the plant. The
plant gives only y_k = Tf_k + v_k (σ_v = 0.1 K), and an EKF (or MHE) on the
3-state model gives x̂ to the controller at each decision. Use the
mismatched plant of task 7 there.

**Questions:**
- How much water and electric work does the controller lose compared with
  the exact state? At which λ is the loss largest?
- Is θ observable from Tf when the pump is off at night? What does the
  filter do then, and does it matter for the decision taken in the morning?

---

## Questions to answer in your own words

1. What is the difference between process noise and measurement noise, and
   what does each one do to the gain?
2. Why can an estimator recover a state that is never measured? When can it not?
3. When is a Kalman filter optimal, and what do you lose with an EKF?
4. What does MHE give you that an EKF does not, and at what price?
5. In the real study, which states of the ROM could be measured, and what
   would be needed to run the MPC on a real borehole?
