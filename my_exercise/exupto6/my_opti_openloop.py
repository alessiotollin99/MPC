import casadi as cd
import numpy as np

from my_exercise.exupto6.small_mpc import to_next_step_casadi, simulate, theta_r, theta_s, umax, x0


k_series = [0.01, 0.1, 0.3, 1, 3, 10] # kWh / m3
Nprevision = 168 # steps to foresee
time_series = np.arange((Nprevision), dtype=np.float64)
Q = 3000*np.maximum(0, np.sin(2*np.pi*((time_series%24)-6)/24))


opti = cd.Opti()

x = opti.variable(3, Nprevision+1)
u = opti.variable(Nprevision)
k = opti.parameter(1)

opti.subject_to(opti.bounded(0, u, umax))
opti.subject_to(opti.bounded(theta_r/2, x[0,:], theta_s))
opti.subject_to(x[:,0]==x0)

W = []
for n in range(Nprevision):
    f = to_next_step_casadi(Q[n])
    x_next, W_next = f(x[:,n], u[n], Q[n])
    opti.subject_to(x[:,n+1]==x_next)
    W.append(W_next)

W = cd.vertcat(*W)

obj = cd.sum1(W) + k*cd.sum1(u)
opti.minimize(obj)
opti.set_initial(u, 1.3)
x_guess = np.repeat(x0[:, None], Nprevision+1, axis = 1)
opti.set_initial(x, x_guess)


opti.solver("ipopt", {"ipopt": {"bound_relax_factor":0.0}})

def my_optimization(kloc):
    opti.set_value(k, kloc)

    try:
        sol = opti.solve()
    except RuntimeError:
        opti.debug.show_infeasibilities()

    return sol.value(x[0,:]), sol.value(W), sol.value(u)

def main():
    sol_dict = {}
    for kloc in k_series:
        theta_series,W_series,u_series=my_optimization(kloc)
        sol_dict[kloc] = [theta_series, W_series, u_series]

    _, Wref = simulate(np.array([theta_r, 15, 18]), np.zeros(Nprevision, dtype = np.float64), Q)

    savings = [abs(np.sum(Wref)-np.sum(sol_dict[k][1])) / np.sum(Wref) * 100 for k in sol_dict.keys()]
    water = [np.sum(sol_dict[k][2]) for k in sol_dict.keys()]

    water_series = {}
    for k, w in sol_dict.items():
        water_series[k] = [sum(w[2][day*(24):(day+1)*24]) for day in range(Nprevision//24)]

    for s,k,u in zip(savings,k_series, water):
        print(f"k: {k} - Compressor work savings: {s: .2f} %")
        print(f"k: {k} - Water used:              {u: .2f} m3")

    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6))
    ax1.scatter(k_series, savings, color="tab:blue", marker="*", label = "savings")
    ax1_right = ax1.twinx()
    ax1_right.scatter(k_series, water, color = "tab:red", marker="o",label = "water input")
    ax1.set_xlabel("k [kWh/m3]")
    ax1.set_xscale("log")
    ax1.set_ylabel("Savings [%]")
    ax1_right.set_ylabel("Water injected [m3]")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax1_right.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2,
                       loc="upper right", frameon=True,
                       facecolor="white", edgecolor="black", framealpha=1)

    shadow = np.linspace(0.1,1,len(k_series))
    for k, a in zip(k_series, shadow):
        ax2.plot(np.arange(0, 168//24), water_series[k], color="tab:red", alpha = a, label=f"{k} kWh/m3")

    ax2.set_xlabel("Time [h]")
    ax2.set_ylabel("Water input [m3/h]")
    ax2.legend(loc="upper right", frameon=True,facecolor="white", edgecolor="black", framealpha=1)

    ax1.grid(True, linestyle="--", alpha=0.6)
    ax2.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

    # task 4
    work = np.array([np.sum(sol_dict[k][1]) for k in sol_dict.keys()])
    water_used = np.array([np.sum(sol_dict[k][2]) for k in sol_dict.keys()])
    my_slope = -np.diff(work)/np.diff(water_used)

    k_slope = np.array(k_series)
    k_slope = (k_slope[1:]+k_slope[:-1])/2

    fig, ax = plt.subplots(figsize=(5,4))
    ax.plot(k_slope, my_slope, color = "tab:green", marker="o")
    ax.set_xlabel("k [kWh/m3]")
    ax.set_xscale("log")
    ax.set_ylabel("dW/du [kWh/m3]")

    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

    # front W(V) with the iso-cost lines W = J - k*V touching it at each optimum
    fig, ax = plt.subplots(figsize=(5,4))
    ax.plot(water_used, work, color="black", marker="o", label="front")
    V_line = np.linspace(0, water_used.max()*1.1, 50)
    for k, w, v in zip(k_series, work, water_used):
        ax.plot(V_line, w - k*(V_line - v), linestyle="--", alpha=0.7, label=f"k = {k}")
    ax.set_ylim(work.min() - 0.5, work.max() + 0.5)
    ax.set_xlabel("Water used V [m3]")
    ax.set_ylabel("Electric work W [kWh]")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="black", framealpha=1)
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

    # marginal and average saving
    wsaved = -(work-np.sum(Wref))

    fig,ax = plt.subplots(figsize=(5,4))
    ax.scatter(k_series, k_series, color="black", alpha = 0.5, marker="o")
    ax.plot(k_series, wsaved/water_used, color="tab:orange", marker="^")
    ax.set_xlabel("k [kWh/m3]")
    ax.set_ylabel("Saving / m3")
    ax.set_xscale("log")
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

    # dual view
    opti = cd.Opti()
    my_k = 1e-6
    ulim = 1.776 # m3

    x = opti.variable(3, Nprevision+1)
    u = opti.variable(Nprevision)
    k = opti.parameter(1)

    con_ulim = cd.sum1(u) <= ulim
    opti.subject_to(opti.bounded(0, u, umax))
    opti.subject_to(opti.bounded(theta_r/2, x[0,:], theta_s))
    opti.subject_to(x[:,0]==x0)
    opti.subject_to(con_ulim)

    W = []
    for n in range(Nprevision):
        f = to_next_step_casadi(Q[n])
        x_next, W_next = f(x[:,n], u[n], Q[n])
        opti.subject_to(x[:,n+1]==x_next)
        W.append(W_next)

    W = cd.vertcat(*W)

    obj = cd.sum1(W) + k*cd.sum1(u)
    opti.minimize(obj)
    opti.set_initial(u, 1.3)
    x_guess = np.repeat(x0[:, None], Nprevision+1, axis = 1)
    opti.set_initial(x, x_guess)


    opti.solver("ipopt", {"ipopt": {"bound_relax_factor":0.0}})

    opti.set_value(k, my_k)
    sol = opti.solve()
    lam = sol.value(opti.dual(con_ulim))
    print(f"lam: {lam}")

if __name__=="__main__":
    main()

# at the end of the horizon it is impossible to find a reason to optimize even with a lambda realli low. This is because
# in the simultion we overlook the fact that we have future operation after the first week, so the control strategy is not
# pushed to give water because the saving generated in the following days it is not worth at least lambda kWh. Hence, the 
# last two days have almost no injection of water.