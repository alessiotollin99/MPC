import casadi as cd
import numpy as np

from typing import Sequence

"""
In this file we have the plant that simulates our reality and the controller model that try to predict the accurately the state. Hence, at each timestep the controller read the exact state of the plant to start the optimization from that one. However, in the reality, this is impossible. Indeed, a state estimator is necessary to couple the real measurments (affected by noise) with another model (inside the state estimator) to polish this noise and to agree with the real state of the plant. Here, we don't have measurments to thei are replaced by our numpy plant.
"""
dt = 900 # s
Ci = 2e6 # J/K
Cw = 3e7 # J/K
Hiw = 400 # W/K
Hio = 50 # W/K
Hwo = 100 # W/K
sigmaw1 = 0.05 # K
sigmaw2 = 0.01 # K
sigmav = 0.2 # K

days = 7
n_steps = round(3600/dt*24*days)
time_series = np.arange(0, 3600*24*days, dt)
time_cal = time_series / 3600 % 24
Power = np.zeros(len(time_series), dtype=np.float64)
mask1 = (time_cal >= 6) & (time_cal < 22)
Power[mask1] = 3000
Text_arr = 5 + 5 *np.sin(2*np.pi*(time_cal-9)/24)

unknown = np.zeros(len(time_series), dtype=np.float64)
mask2 = (time_cal >= 10) & (time_cal < 16)
unknown[mask2] = 800 # W

def to_next_step_numpy(xk: Sequence, P: float, Text: float, rng: np.random.Generator | None = None, unk:bool = None, i:int|None = None):
    w1, w2 = 0, 0
    if rng is not None:
        w1, w2 = rng.normal(0, [sigmaw1, sigmaw2])

    unc = 0
    if unk:
        unc = unknown[i]

    Tindoor_next = xk[0] + dt/Ci * (P + unc + Hiw*(xk[1]-xk[0]) + Hio*(Text-xk[0])) + w1
    Twall_next = xk[1] + dt/Cw*(Hiw*(xk[0]-xk[1])+Hwo*(Text-xk[1]))+ w2

    return Tindoor_next, Twall_next

def simulate(unk: bool = None):
    rng = np.random.default_rng(42)

    x0 = np.array([18.0, 16.0])
    x_state = np.zeros((2, n_steps+1), dtype=np.float64)
    x_state[:, 0] = x0
    y = np.zeros(n_steps+1, dtype= np.float64)
    y[0] = x_state[0, 0] + rng.normal(0, sigmav)

    for i in range(n_steps):
        x_old = x_state[:, i]
        x_state[0, i+1], x_state[1, i+1] = to_next_step_numpy(x_old, Power[i], Text_arr[i], rng, unk, i)

        v = rng.normal(0, sigmav)
        y[i+1] = x_state[0, i+1] + v

    return x_state, y

def naive_est():
    x0 = np.array([18.0, 10.0])
    x_est = np.zeros((2, n_steps+1), dtype=np.float64)
    x_est[:, 0] = x0

    for i in range(n_steps):
        x_old = x_est[:, i]
        x_est[0, i+1], x_est[1, i+1] = to_next_step_numpy(x_old, Power[i], Text_arr[i])

    return x_est

def check_alg(A = None, B = None, C = None):
    if (A is None) and (B is None) and (C is None):
        A = np.array([[1-dt/Ci*(Hio+Hiw), dt/Ci*Hiw],[dt/Cw*Hiw, 1-dt/Cw*(Hiw+Hwo)]])
        B = np.array([[dt/Ci, dt/Ci*Hio],[0, dt/Cw*Hwo]])
        C = np.array([1, 0])

    if len(A[0]) == 2:
        O = np.vstack([C, C@A])
    elif len(A[0]) == 3:
        O = np.vstack([C, C@A, C@(A@A)])
    rk = np.linalg.matrix_rank(O) 

    eigval, eigvec = np.linalg.eig(A)
    eigval = np.real_if_close(eigval)
    eigvec = np.real_if_close(eigvec)

    for i, (l, v) in enumerate(zip(eigval, eigvec.T), 1):
        print(f"λ{i} = {l:.4f}, vec = {v}, tau = {-dt/np.log(l)/3600: .1f}")

    print(f"O is observable: rk= {rk:.0f}")

    return A, B, C

def new_matrix(A, B, C):
    B_aug = np.vstack([B, [0,0]])
    C_aug = np.hstack([C, 0])
    A_aug = np.zeros((3,3), dtype = np.float64)
    A_aug[:2,:2] = A
    A_aug[2,:] = np.array([0,0,1])
    A_aug[:2, 2] = np.array([dt/Ci, 0])

    return A_aug, B_aug, C_aug

def luenberger(P:Sequence, To: Sequence, A: np.ndarray, B:np.ndarray, C: np.ndarray, y: np.ndarray, L:np.ndarray, n=n_steps):

    x_obs = np.zeros((2, n+1), dtype=np.float64)
    x0 = np.array([18.0, 10.0])
    x_obs[:,0] = x0
    for t in range(n):
        u = np.array([P[t], To[t]])
        x_obs[:, t+1] = A @ x_obs[:,t] + B @ u + L * (y[t]-C @ x_obs[:, t])

    return x_obs

def kalman(A:np.ndarray, B:np.ndarray, C:np.ndarray, y:np.ndarray, Q:np.ndarray, R:np.ndarray, P0:np.ndarray, n=n_steps, **inputs):
    # size input
    dim = len(A[0])
    Ploc = inputs["P"]
    Toloc = inputs["To"]
    x0_start = [18,10]
    x0 = np.zeros(dim, dtype=np.float64)
    x0[:len(x0_start)] = x0_start
    I = np.eye(dim)
    
    x_est = np.zeros((dim, n+1), dtype=np.float64)
    x_est[:, 0] = x0
    Plist =  [P0]
    Klist = []
    innovation = []
    u = np.zeros(2, dtype=np.float64)
    for t in range(n):
        u[:2] = [Ploc[t], Toloc[t]]
        # predict
        P_predict = A @ Plist[t] @ A.T + Q
        x_pred = A @ x_est[:, t] + B @ u

        #update
        S = C @ P_predict @ C.T + R
        K = P_predict @ C.T / S
        innovation.append(y[t+1] - C @ x_pred)
        x_est[:, t+1] = x_pred + K * innovation[t]
        
        Plist.append((I - np.outer(K, C)) @ P_predict)
        Klist.append(K)

    return x_est, Plist, Klist, innovation

def to_next_step_casadi(rng: np.random.Generator | None = None):
    x = cd.SX.sym("x", 2)
    P = cd.SX.sym("P", 1)
    T = cd.SX.sym("T", 1)

    w1, w2 = rng.random(2) # aggiunhere dopo
    v=rng.random(1)[0]

    Tindoor_next = x[0] + dt/Ci * (P + Hiw*(x[1]-x[0]) + Hio*(T-x[0])) + w1
    Twall_next = x[1] + dt/Cw*(Hiw*(x[0]-x[1])+Hwo*(T-x[1]))+ w2

    y=x[0]+v

    xnext = cd.vertcat([Tindoor_next, Twall_next])

    f = cd.Function("f", [x, P, T], [xnext, y])

    return f

def main():
    x_state, y = simulate(True)
    x_est = naive_est()

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, (ax1_left, ax2_left) = plt.subplots(2, 1, figsize=(10, 8),sharex=True)
    ax1_right = ax1_left.twinx()

    ax1_left.plot(time_series / 3600 / 24, x_state[0, :-1], color="tab:red", linestyle="-", label= "Indoor")
    ax1_left.plot(time_series / 3600 / 24, x_state[1, :-1], color="tab:orange", linestyle="--", label= "Wall")
    ax1_left.plot(time_series / 3600 / 24, y[:-1], color = "cyan", linestyle="-.")

    ax1_left.set_ylabel("Temperature [°C]")
    ax1_left.set_xlabel("Time [dd]")

    ax1_left.grid(True, linestyle="--", alpha=0.6)

    ax2_right = ax2_left.twinx()
    ax2_left.plot(time_series / 3600 / 24, x_state[1,:-1], color="tab:blue", label="Real-wall")
    ax2_left.plot(time_series / 3600 / 24, x_state[0,:-1], color="tab:red", label="Real-indoor")
    ax2_left.plot(time_series / 3600 / 24, x_est[1,:-1], color="tab:green", label="Estimated-wall")
    ax2_right.plot(time_series / 3600 / 24, x_state[1, :-1]-x_est[1, :-1], color="tab:orange")
    ax2_right.axhline(y=1, color="orange", linestyle="--", alpha=0.6)
    ax2_left.axvline(x=60.7/24, color="black", linestyle="--", label="tau slow", alpha=0.6)
    ax2_left.axvline(x=1/24, color="black", linestyle="--", label="tau fast", alpha=0.6)

    ax2_left.set_ylabel("Indoor air temperature [°C]")
    ax2_right.set_ylabel("Error [°C]")
    ax2_left.set_xlabel("Time[dd]")
    ax2_left.set_xlim(0, 168 / 24)
    ax2_left.grid(True, linestyle="--", alpha=0.6)

    for left, right in [(ax1_left, ax1_right), (ax2_left, ax2_right)]:
        right.legend(*left.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0, 1.02), ncol=1, frameon=True, facecolor="white", edgecolor="black", framealpha=1)
    plt.tight_layout()
    plt.show()

    A, B, C = check_alg()
    L = np.array([[0, 0.5, 0.9],[0, 0.05, 0.1]], dtype=np.float64)
    my_dict = {}
    for i in range(len(L[0])):
        l = L[:, i]
        l1, l2 = l
        my_dict[(l1, l2)] = luenberger(Power, Text_arr, A, B, C, y, l)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    t_days = time_series / 3600 / 24

    # riferimento: stato vero
    ax1.plot(t_days, x_state[1,:-1], "k", lw=2, label="Tw vero")

    for i in range(L.shape[1]):
        l1, l2 = L[:, i]
        x_obs = my_dict[(l1, l2)]
        label = f"l1={l1:.2f}, l2={l2:.2f}"

        ax1.plot(t_days, x_obs[1,:-1], label=label)           # Tw stimata
        ax2.plot(t_days, x_state[0,:-1] - x_obs[0, :-1], label=label)  # errore Ti

    ax1.set_ylabel("Tw [°C]")
    ax1.legend(fontsize=8)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_ylabel("errore Ti (vero − stimato) [°C]")
    ax2.set_xlabel("tempo [giorni]")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax2.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

    # kalman
    Q = np.diag([sigmaw1**2, sigmaw2**2])
    R = sigmav**2
    P0 = np.diag([1., 6.**2])
    x_kf, Plist, Klist, innovation = kalman(A, B, C, y, Q, R, P0, P=Power, To=Text_arr)
    P_arr = np.array(Plist) # (n+1, 2, 2)
    K_arr = np.array(Klist) # (n, 2)
    innovation_arr = np.array(innovation)

    print(f"Innovation mean: {np.mean(innovation_arr): .2f}")
    
    sigma = np.sqrt(np.stack([P_arr[:, 0, 0], P_arr[:, 1, 1]])) # (2, n+1)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    ax1.plot(t_days, x_state[0,:-1], color="tab:red", label="Ti vero")
    ax1.plot(t_days, x_kf[0,:-1], color="tab:red", linestyle="--", label="Ti stimata")
    ax1.plot(t_days, x_state[1,:-1], color="tab:blue", label="Tw vero")
    ax1.plot(t_days, x_kf[1,:-1], color="tab:blue", linestyle="--", label="Tw stimata")
    ax1.set_ylabel("Temperatura [°C]")
    ax1.legend(fontsize=8)

    # errore vero con banda ±2σ da P
    for i, (name, color) in enumerate([("Ti", "tab:red"), ("Tw", "tab:blue")]):
        ax2.plot(t_days, x_state[i,:-1] - x_kf[i,:-1], color=color, label=f"errore {name}")
        ax2.fill_between(t_days, -2*sigma[i,:-1], 2*sigma[i,:-1], color=color, alpha=0.2, label=f"±2σ {name}")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_ylabel("errore (vero − stimato) [°C]")
    ax2.set_ylim(-1, 1)
    ax2.legend(fontsize=8)

    ax3.plot(t_days, K_arr[:, 0], color="tab:red", label="K Ti")
    ax3.plot(t_days, K_arr[:, 1], color="tab:blue", label="K Tw")
    ax3.set_ylabel("guadagno K [-]")
    ax3.set_xlabel("tempo [giorni]")
    ax3.legend(fontsize=8)

    for ax in (ax1, ax2, ax3):
        ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

    # frazione di passi con errore dentro ±2σ, escluso il primo giorno
    day = round(24*3600/dt)
    err = x_state[:, day:] - x_kf[:, day:]
    inside = np.abs(err) <= 2*sigma[:, day:]
    for i, name in enumerate(["Ti", "Tw"]):
        print(f"{name}: dentro ±2σ = {100*inside[i].mean():.1f} %")

    #task 4
    sigmaw3 = 8 # W
    A_aug, B_aug, C_aug = new_matrix(A,B,C)
    Q_aug = np.diag([sigmaw1**2, sigmaw2**2, sigmaw3**2])

    _,_,_ = check_alg(A_aug, B_aug, C_aug)
    P0_aug = np.diag([1., 6.**2, 1000.**2]) # d0 = 0 ± 1000 W: nessuna idea del carico
    x_kf_aug, Plist_aug, Klist_aug, innovation_aug = kalman(A_aug, B_aug, C_aug, y, Q_aug, R, P0_aug, P=Power, To=Text_arr)
    P_aug_arr = np.array(Plist_aug) # (n+1, 3, 3)
    sigma_aug = np.sqrt(np.stack([P_aug_arr[:, i, i] for i in range(3)])) # (3, n+1)

    print(f"Innovation mean (aug): {np.mean(innovation_aug): .3f}")
    err_aug = x_state[:, day:] - x_kf_aug[:2, day:]
    inside_aug = np.abs(err_aug) <= 2*sigma_aug[:2, day:]
    for i, name in enumerate(["Ti", "Tw"]):
        print(f"{name} (aug): dentro ±2σ = {100*inside_aug[i].mean():.1f} %")

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    # errore con e senza d, banda ±2σ del filtro aumentato
    for i, (name, color) in enumerate([("Ti", "tab:red"), ("Tw", "tab:blue")]):
        ax1.plot(t_days, x_state[i,:-1] - x_kf[i,:-1], color=color, alpha=0.4, label=f"errore {name} (2 stati)")
        ax1.plot(t_days, x_state[i,:-1] - x_kf_aug[i,:-1], color=color, label=f"errore {name} (3 stati)")
        ax1.fill_between(t_days, -2*sigma_aug[i,:-1], 2*sigma_aug[i,:-1], color=color, alpha=0.15)
    ax1.axhline(0, color="k", lw=0.8)
    ax1.set_ylabel("errore (vero − stimato) [°C]")
    ax1.set_ylim(-1, 1)
    ax1.legend(fontsize=8)

    # d stimato contro il carico vero
    ax2.plot(t_days, unknown, color="k", label="carico vero")
    ax2.plot(t_days, x_kf_aug[2,:-1], color="tab:green", label="d stimato")
    ax2.fill_between(t_days, x_kf_aug[2,:-1]-2*sigma_aug[2,:-1], x_kf_aug[2,:-1]+2*sigma_aug[2,:-1], color="tab:green", alpha=0.2, label="±2σ d")
    ax2.set_ylabel("d [W]")
    ax2.set_ylim(-500, 1500)
    ax2.legend(fontsize=8)

    # innovazioni con e senza d
    ax3.plot(t_days, innovation_arr, color="tab:gray", alpha=0.5, label="2 stati")
    ax3.plot(t_days, np.array(innovation_aug), color="tab:green", alpha=0.7, label="3 stati")
    ax3.axhline(0, color="k", lw=0.8)
    ax3.set_ylabel("innovazione [°C]")
    ax3.set_xlabel("tempo [giorni]")
    ax3.legend(fontsize=8)

    for ax in (ax1, ax2, ax3):
        ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

    # sigma_w3: velocità contro rumore di d stimato
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_days, unknown, color="k", label="carico vero")
    for s3 in [0.8, 8, 80]:
        Q_s3 = np.diag([sigmaw1**2, sigmaw2**2, s3**2])
        x_s3, _, _, _ = kalman(A_aug, B_aug, C_aug, y, Q_s3, R, P0_aug, P=Power, To=Text_arr)
        ax.plot(t_days, x_s3[2,:-1], label=f"σ_w3 = {s3} W")
    ax.set_ylabel("d stimato [W]")
    ax.set_xlabel("tempo [giorni]")
    ax.set_ylim(-500, 1500)
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


if __name__=="__main__":
    main()