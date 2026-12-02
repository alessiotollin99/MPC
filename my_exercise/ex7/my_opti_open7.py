import casadi as cd
import numpy as np

from small_mpc import simulate, theta_r, theta_s, umax, x0
from small_mpc import e0, e1, c0, c1, D_sat, c_e, m, V, UAdry, dUA, smin_cd, C, G, dt, Tfar

from pathlib import Path
from typing import Sequence

out = Path(__file__).parent / "results_exercise_7.txt"

k_series = np.array([0.03, 0.3]) # kWh / m3
N_series = np.array([168]) # N hours to foresee
n_steps = 21*24 #21 giorni per 24 ore

def problem_creation(n, credit=False): 
    global Nprevision, opti, k, x, u, in_cond, q, W, obj
    opti = cd.Opti()

    Nprevision = n
    k = opti.parameter(1)
    x = opti.variable(3, Nprevision+1)
    u = opti.variable(Nprevision)
    in_cond = opti.parameter(3)
    q = opti.parameter(Nprevision)

    opti.subject_to(opti.bounded(0, u, umax))
    opti.subject_to(opti.bounded(theta_r/2, x[0,:], theta_s))
    opti.subject_to(x[:,0]==in_cond)

    W = []
    f = to_next_step_casadi()
    for i in range(Nprevision):
        x_next, W_next = f(x[:,i], u[i], q[i])
        opti.subject_to(x[:,i+1]==x_next)
        W.append(W_next)

    W = cd.vertcat(*W)

    obj = cd.sum1(W) + k*cd.sum1(u)
    if credit:
        obj = obj + k*V*(x[0, 0]-x[0, -1])

    opti.minimize(obj)

    opti.solver("ipopt", {"print_time": False, "ipopt": {"print_level": 0, "bound_relax_factor":0.0}})

def to_next_step_casadi():
    x = cd.SX.sym("x", 3) # tre stati: theta, Tgrout, Tfluid
    u = cd.SX.sym("u", 1) # variabile decisionale
    Q = cd.SX.sym("Q", 1) # variabile data

    #writing expressions with casadi symbolic expressions are associated to branches of a graph. To each expression a branch of the
    #graph is connected.

    # hp efficiency
    EER_k = e0-e1*(x[2]-20)
    COP_k = c0+c1*(x[2]-5)

    # water balance
    qk_loc = cd.if_else(Q > 0, Q*(1+1/EER_k), Q*(1-1/COP_k))
    Wk = cd.if_else(Q > 0, Q/EER_k, -Q/COP_k)*dt/3.6e6

    #water balance
    Sk = (x[0]-theta_r)/(theta_s-theta_r) # [-] / [m3 water / m3 grout]
    Dk = D_sat*(Sk**2+1e-12)**(m/2)
    Ek = cd.if_else(Q > 0, c_e * qk_loc, 0)

    Ak = V*x[0]+u[0]-V*theta_r
    Lk = smin_cd(Dk+Ek, Ak)
    theta_k_next = (V*x[0]+u[0]-Lk) / V

    # conductance between grout and fluid
    Snext = (theta_k_next-theta_r)/(theta_s-theta_r)
    UA_next = UAdry+dUA*(Snext**2+1e-8)**(1/4)

    # ground and fluid temperature 
    Tgroutnext = x[1] + dt/C*(qk_loc-G*(x[1]-Tfar))
    Tfnext = Tgroutnext + qk_loc/UA_next

    x_next = cd.vertcat(theta_k_next, Tgroutnext, Tfnext)

    to_next_step = cd.Function("to_next_step", [x,u,Q], [x_next, Wk])
    return to_next_step

def my_optimization(actual_state: Sequence, t: int, new_u_start: Sequence, kloc: float, n:int): #actual state è lo stato x0 alla nuova ottimizzazione
    opti.set_value(k, kloc)
    opti.set_value(q, Qload[t*24: t*24+Nprevision])
    opti.set_value(in_cond, actual_state)
    
    opti.set_initial(u, new_u_start)

    # x_guess, _ = simulate(actual_state, new_u_start, Qload[t*24:t*24+Nprevision], nsteps=n)
    # x_guess = x_guess.T
    x_guess = np.repeat(actual_state[:, None], Nprevision+1, axis = 1)
    opti.set_initial(x, x_guess)

    try:
        sol = opti.solve()
    except RuntimeError:
        return None

    return sol.value(x[:,:]), sol.value(W), sol.value(u), sol.value(obj)

def main():
    global Qload
    pareto = {}
    sol_nofeed = {}
    problem_creation(504, credit=False)
    time_series = np.arange((n_steps), dtype=np.float64)
    Qload = 3000*np.maximum(0, np.sin(2*np.pi*((time_series%24)-6)/24))
    for kloc in k_series:
        pareto[kloc] = {}
        sol_nofeed[kloc] = {}
        state_pareto, Wpareto, upareto, J=my_optimization(x0, 0, 1.3, kloc, 504)
        pareto[kloc]["work"] = np.sum(Wpareto)
        pareto[kloc]["water_used"] = np.sum(upareto)
        pareto[kloc]["water_injected"] = upareto
        pareto[kloc]["obj"] = J
        pareto[kloc]["watercontent"] = state_pareto[0,:]
    
        state_nofeed, W_nofeed = simulate(x0, upareto, Qload, nsteps=504, plant=True)
        sol_nofeed[kloc]["work"] = np.sum(W_nofeed)
        sol_nofeed[kloc]["water_used"] = np.sum(upareto)
        sol_nofeed[kloc]["obj"] = sol_nofeed[kloc]["work"] + kloc * sol_nofeed[kloc]["water_used"]
        sol_nofeed[kloc]["watercontent"] = state_nofeed.T[0, :]

    with open(out, "w") as f:
        print(f"\n{'Open loop results':<10}", file=f)
        print("="*48, file=f)
        print(f"{'Pareto':<10}", file=f)
        print("-"*48, file=f)
        print(f"{'k':>6} {'Horizon':>8} {'Work':>10} {'Water':>10} {'Obj':>10}", file=f)
        for kloc in k_series:
            for n in N_series:
                r = pareto[kloc]
                print(f"{kloc:>6.2f} {n:>8d} {r['work']:>10.2f} {r['water_used']:>10.2f} {r['obj']:>10.2f}", file=f)

        print(f"\n{'Simulation mismatch results':<10}", file=f)
        print("-"*48, file=f)
        print(f"{'k':>6} {'Horizon':>8} {'Work':>10} {'Water':>10} {'obj':>10}", file=f)
        for kloc in k_series:
            for n in N_series:
                r = sol_nofeed[kloc]
                print(f"{kloc:>6.2f} {n:>8d} {r['work']:>10.2f} {r['water_used']:>10.2f} {r['obj']:>10.2f}", file=f)

    my_sol = {}
    for n in N_series:
        problem_creation(n)
        time_series = np.arange((n_steps+n), dtype=np.float64)
        Qload = 3000*np.maximum(0, np.sin(2*np.pi*((time_series%24)-6)/24))
        for kloc in k_series:
            my_sol[(n, kloc)] = {}
            convergence = {"method1": 0, "method2": 0, "both": 0}
            work = np.zeros(n_steps, dtype=np.float64)
            u_agreed = np.zeros(n_steps+n, dtype = np.float64)
            method1 = np.zeros(n, dtype=np.float64) # previous prevision
            method2 = method1.copy() # fixed strategy
            method2[0] = umax
            method2[1:] = 0.05

            my_state = np.zeros((3, n_steps+1), dtype=np.float64)
            my_state[:, 0] = x0
            water_matrix = np.zeros((n_steps//24, n), dtype=np.float64)
            for t in range(n_steps//24): #days
                actual_state = my_state[:, t*24]
                method1 = u_agreed[t*24:t*24+n]

                #comaprison between two optimization
                res_1 = my_optimization(actual_state, t, method1, kloc,n)
                res_2 = my_optimization(actual_state, t, method2, kloc,n)

                results = [r for r in (res_1, res_2) if r is not None]

                if res_1 is None:
                    convergence["method1"] += 1
                if res_2 is None:
                    convergence["method2"] += 1
                if res_1 is None and res_2 is None:
                    convergence["both"] += 1

                if not results:
                    u_agreed[t*24:t*24+n] = method1
                else:
                    best = min(results, key=lambda r: r[-1])
                    u_planned = best[-2]
                    u_agreed[t*24:t*24+n] = u_planned

                water_matrix[t] = u_agreed[t*24:t*24+n]
                my_sol[(n, kloc)]["conv"] = convergence

                my_state_sim, W = simulate(actual_state, u_agreed[t*24:(t+1)*24], Qload[t*24:(t+1)*24], nsteps=24, plant=True) # shape (24+1, 3)
                my_state[:,1+t*24:1+(t+1)*24] = my_state_sim[1:].T
                work[t*24:(t+1)*24] = W

            my_sol[(n, kloc)]["plans"] = water_matrix
            my_sol[(n, kloc)]["work"] = np.sum(work)
            my_sol[(n, kloc)]["water_injected"] = u_agreed[:-n]
            my_sol[(n, kloc)]["water_used"] = np.sum(u_agreed[:-n])
            my_sol[(n, kloc)]["obj"] = my_sol[(n, kloc)]["work"] + kloc*my_sol[(n, kloc)]["water_used"]
            my_sol[(n, kloc)]["watercontent"] = my_state[0,:]

    with open(out, "a") as f: # a per aggiungere in fondo
        print(f"\n{'Closed loop results':<10}", file=f)
        print("-"*48, file=f)
        print(f"{'k':>6} {'Horizon':>8} {'Work':>10} {'Water':>10} {'Obj':>10}", file=f)
        for kloc in k_series:
            for n in N_series:
                r = my_sol[(n, kloc)]
                print(f"{kloc:>6.2f} {n:>8d} {r['work']:>10.2f} {r['water_used']:>10.2f} {r['obj']:>10.2f}", file=f)

    import matplotlib.pyplot as plt
    time = np.arange(n_steps+1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    col = ["red", "green", "cyan"]
    for kloc,c in zip(k_series, col):
        ax1.plot(time, sol_nofeed[kloc]["watercontent"], color = c, linestyle="-", alpha=1, label=f"k: {kloc} - open - no feed")
        ax1.plot(time, pareto[kloc]["watercontent"], color = c, linestyle="--", alpha=0.6, label=f"k: {kloc} - open - pareto")
        ax1.plot(time, my_sol[(168,kloc)]["watercontent"], color = c, linestyle="-.", alpha=0.3, label=f"k: {kloc} - closed - feed")

    ax2.plot(time[1:], my_sol[(168,k_series[0])]["water_injected"], color = "tab:blue", linestyle="-", alpha=1, label=f"k: {k_series[0]} - closed - feed")
    ax2.plot(time[1:], my_sol[(168,k_series[1])]["water_injected"], color = "tab:blue", linestyle="--", alpha=0.6, label=f"k: {k_series[1]} - closed - feed")
    ax2.plot(time[1:], pareto[k_series[0]]["water_injected"], color = "orange", linestyle="-", alpha=1, label=f"k: {k_series[0]} - open - no feed")
    ax2.plot(time[1:], pareto[k_series[1]]["water_injected"], color = "orange", linestyle="--", alpha=0.6, label=f"k: {k_series[1]} - open - no feed")

    ax1.set_xlabel("Time [h]")
    ax1.set_ylabel("Water content [-]")
    ax1.legend(loc="lower right")

    ax2.set_xlabel("Time [h]")
    ax2.set_ylabel("Water used [m3/h]")
    # ax2.set_yscale("log")
    ax2.legend(loc="upper right")
    
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()

    return 

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    co = ["red", "green", "blue"]
    ma = ["o", "*", "^"]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([pareto[j]["water_used"] for j in k_series],
            [pareto[j]["work"] for j in k_series],
            linestyle="--", marker="o", color="black")
    ax.set_xlabel("Water used [m3]")
    ax.set_ylabel("Work [kWh]")

    combo = [(i, j) for i in range(len(N_series)) for j in range(len(k_series))]

    for i, j in combo:
        p, kloc = N_series[i], k_series[j]
        for credit in (False, True):
            ax.scatter(my_sol[(p, kloc, credit)]["water_used"], my_sol[(p, kloc, credit)]["work"],
                    color=co[i], marker=ma[j], facecolors="none" if credit else co[i])

    # Legenda: colore -> N, marker -> k
    handles_N = [Line2D([], [], color=co[i], marker="s", linestyle="", label=f"N = {N_series[i]}")
                for i in range(len(N_series))]
    handles_k = [Line2D([], [], color="gray", marker=ma[j], linestyle="", label=f"k = {k_series[j]}")
                for j in range(len(k_series))]
    handle_pareto = [Line2D([], [], color="black", marker="o", linestyle="--", label="Pareto")]
    # pieno -> senza credito, vuoto -> con credito
    handles_credit = [Line2D([], [], color="gray", marker="o", linestyle="", label="no credit"),
                      Line2D([], [], color="gray", marker="o", markerfacecolor="none", linestyle="", label="credit")]

    ax.legend(handles=handles_N + handles_k + handle_pareto + handles_credit, fontsize=8)

    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

    n_days = n_steps//24
    n_plot = 168

    fig1, ax1 = plt.subplots()
    for j, kloc in enumerate(k_series):
        for credit in (False, True):
            plans = my_sol[(n_plot, kloc, credit)]["plans"]
            per_day = plans.reshape(n_days, n_plot//24, 24).sum(axis=2)
            ax1.plot(np.arange(1, n_plot//24+1), per_day[1:].mean(axis=0), marker="o", color=f"C{j}",
                     linestyle="--" if credit else "-", label=f"λ = {kloc}" + (", credit" if credit else ""))
    ax1.set_xlabel("Day of the horizon")
    ax1.set_ylabel("Planned water [m3/day]")
    ax1.set_title(f"Mean plan profile (days 1–{n_days-1}), N = {n_plot} h")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    plt.tight_layout()
    plt.show()

    # domanda 2: revisione
    fig2, ax2 = plt.subplots()
    for kloc in k_series:
        plans = my_sol[(n_plot, kloc, False)]["plans"]
        applied = plans[1:, :24].sum(axis=1)
        promised = plans[:-1, 24:48].sum(axis=1)
        revision = np.full(n_days-1, np.nan)
        ok = promised > 1e-6
        revision[ok] = applied[ok]/promised[ok]
        ax2.plot(np.arange(1, n_days), revision, marker="o", label=f"λ = {kloc}")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.axhline(1, color="black", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("Day")
    ax2.set_ylabel("Revision = applied / planned the day before [-]")
    ax2.set_title(f"Revision, N = {n_plot} h, no credit")
    ax2.legend()

    plt.tight_layout()
    plt.show()

if __name__=="__main__":
    main()

# at the end of the horizon it is impossible to find a reason to optimize even with a lambda realli low. This is because
# in the simultion we overlook the fact that we have future operation after the first week, so the control strategy is not
# pushed to give water because the saving generated in the following days it is not worth at least lambda kWh. Hence, the 
# last two days have almost no injection of water.