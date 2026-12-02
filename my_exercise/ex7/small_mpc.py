import casadi as cd
import numpy as np

from typing import Dict, Sequence

e0 = 6 # [-]
e1 = 0.25 # [1/K]
c0 = 5 # [-]
c1 = 0.12 # [1/K]

theta_r = 0.03
theta_s = 0.417
D_sat = 0.04 # [m3 / h]
m = 8 # [-]
c_e = 1.6e-6 # [m3/(Wh)]
V = 5.9 # [m3]
umax = 2.3 # [m3/h]
eps = 1e-4 # [m3]
smin= lambda a,b: (a+b-np.sqrt((a-b)**2+eps**2))/2
smin_cd= lambda a,b: (a+b-cd.sqrt((a-b)**2+eps**2))/2

UAdry = 400 # [W/K]
dUA =  200 # [W/K]
C = 7e8 # [J/K]
G = 200 # [W/K]
Tfar = 12 # [°C]

dt = 3600 # [s]

x0 = np.array([theta_r, 15, 18])
nsteps = 7*24 #steps to simulate
time_series = np.arange(nsteps)

def to_next_step_numpy(xk: Sequence, Qk: float, uk: float, plant: bool): #theta_k, Tgrout_k, Tf_k; Q = building load; uk = irr. step
    Tf_k_loc = xk[2]
    Tgrout_k_loc = xk[1]
    theta_k_loc = xk[0]

    if plant:
        D_sat_loc = D_sat*1.5
        UAdry_loc = UAdry*0.9
    else:
        D_sat_loc = D_sat
        UAdry_loc = UAdry

    # hp efficiency
    EER_k = e0-e1*(Tf_k_loc-20)
    COP_k = c0+c1*(Tf_k_loc-5)

    # water balance
    if Qk > 0:
        qk_loc = Qk*(1+1/EER_k)
        Wk = Qk/EER_k*dt/3.6e6
    elif Qk < 0:
        qk_loc = Qk*(1-1/(COP_k))
        Wk = -Qk/COP_k*dt/3.6e6
    else:
        qk_loc=Qk
        Wk=0

    #water balance
    Sk = (theta_k_loc-theta_r)/(theta_s-theta_r) # [-] / [m3 water / m3 grout]
    Dk = D_sat_loc*(Sk**2+1e-12)**(m/2)
    if Qk > 0:
        Ek = c_e * qk_loc
    else:
        Ek = 0

    Ak = V*theta_k_loc+uk-V*theta_r
    Lk = smin(Dk+Ek, Ak)
    theta_k_next = (V*theta_k_loc+uk-Lk) / V

    # conductance between grout and fluid
    Snext = (theta_k_next-theta_r)/(theta_s-theta_r)
    UA_next = UAdry_loc+dUA*(Snext**2+1e-8)**(1/4)

    # ground and fluid temperature 
    Tgroutnext = Tgrout_k_loc + dt/C*(qk_loc-G*(Tgrout_k_loc-Tfar))
    Tfnext = Tgroutnext + qk_loc/UA_next

    return np.array([theta_k_next, Tgroutnext, Tfnext]), Wk

def simulate(x0: Sequence, u: Sequence[float], Qload: Sequence[float], nsteps=nsteps, plant: bool = False):
    mystate = np.empty((nsteps+1, 3), dtype=np.float64)
    mystate[0] = x0
    W = np.empty(nsteps)

    for t in range(nsteps):
        mystate_next, W_loc = to_next_step_numpy(mystate[t], Qload[t], u[t], plant)
        mystate[t+1] = mystate_next
        W[t] = W_loc

    return mystate, W

def to_next_step_casadi(Qk):
    x = cd.SX.sym("x", 3) # tre stati: theta, Tgrout, Tfluid
    u = cd.SX.sym("u", 1) # variabile decisionale
    Q = cd.SX.sym("Q", 1) # variabile data

    #writing expressions with casadi symbolic expressions are associated to branches of a graph. To each expression a branch of the
    #graph is connected.

    # hp efficiency
    EER_k = e0-e1*(x[2]-20)
    COP_k = c0+c1*(x[2]-5)

    # water balance
    if Qk > 0:
        qk_loc = Q*(1+1/EER_k)
        Wk = Q/EER_k*dt/3.6e6
    elif Qk < 0:
        qk_loc = Q*(1-1/(COP_k))
        Wk = -Q/COP_k*dt/3.6e6
    else:
        qk_loc=Q
        Wk=0

    #water balance
    Sk = (x[0]-theta_r)/(theta_s-theta_r) # [-] / [m3 water / m3 grout]
    Dk = D_sat*(Sk**2+1e-12)**(m/2)
    if Qk > 0:
        Ek = c_e * qk_loc
    else:
        Ek = 0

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

def simulate_casadi(x0: Dict[str,float], u: Sequence[float], Q: Sequence[float]):
    cd_state = np.empty((nsteps+1, 3), dtype = np.float64)
    x0_cd = x0.copy()
    cd_state[0] = x0_cd
    W = np.empty(nsteps, dtype=np.float64)

    for t in range(nsteps):
        casadi_func_loc = to_next_step_casadi(Q[t])
        x_new_cd, W_loc_cd = casadi_func_loc(cd_state[t], u[t], Q[t])
        cd_state[t+1]=np.array(x_new_cd).flatten()
        W[t] = float(W_loc_cd)

    return cd_state, W

def main():
    u = np.zeros(nsteps, dtype = np.float64)
    #u[0] = 1.5
    Q = 3000*np.maximum(0, np.sin(2*np.pi*((time_series%24)-6)/24))

    mystate, W = simulate(x0, u, Q) # numpy simulation

    state_matrix = mystate.copy()

    cd_state, W_cd = simulate_casadi(x0, u, Q)
    state_matrix_cd = cd_state.copy()

    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2,1, figsize = (10, 6))
    ax1_right = ax1.twinx()
    ax1.plot(time_series, W, color= "tab:red", linestyle= "-", label = "Compressor work")
    ax1.set_xlabel("Time [h]")
    ax1.set_ylabel("Power [kW]")
    ax1_right.plot(time_series, state_matrix[:-1, 0], color = "tab:blue", linestyle="--", label =r"$\theta$")
    ax1_right.set_ylabel("Water content [m3 / m3]")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax1_right.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left")

    ax2.plot(time_series, state_matrix[:-1, 1], color = "grey", marker="o", label = "Grout")
    ax2.plot(time_series, state_matrix[:-1, 2], color = "cyan", marker= "*", label = "Fluid")
    ax1.sharex(ax2)
    ax2.set_ylabel("Temperature [°C]")
    ax2.legend(loc="upper left")

    plt.tight_layout()
    plt.show()

    print(f"{nsteps//24} cooling days - total compressor work: {np.sum(W)} kWh\n")
    print(f"\nCasadi vs Numpy\nMax temperature error:{np.max(abs(state_matrix[:-1, 2]-state_matrix_cd[:-1, 2])): .15f}\nMax Power error: {np.max(abs(W-W_cd)): .15f} ")
    print(f"\nTotal compressor work: {np.sum(W):.1f} kWh")

if __name__ == "__main__":
    main()