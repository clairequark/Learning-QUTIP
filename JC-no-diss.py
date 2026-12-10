import numpy as np
import matplotlib.pyplot as plt
from qutip import * 

nmax = 4# max number of allowed photons 
wc = 1
wa = 2
delw = wc - wa # detuning parameter

g = .3 # interaction strength. 

a = tensor(destroy(nmax),qeye(2))
sz = tensor(qeye(nmax), sigmaz())
sp = tensor(qeye(nmax),sigmap())
sm =tensor(qeye(nmax),sigmam()) 

N = a.dag() * a + sz / 2 

#rotated free hamiltonian
H0 =  (delw / 2) * sz
#unrotated free hamiltonian
H0_prime = wc * a.dag() * a + 0.5 * wa * sz 
#interaction hamiltonian
H1= g*(a.dag() * sm + sp * a)

H = H0 + H1

# Solving time dynamics of the model 
psi0 = tensor(basis(nmax,nmax-2), basis(2,0)) # | nmax - 2 , e >
tlist = np.linspace(0,10,100)
res = mesolve(H,psi0,tlist,[])

print(res)

fig, ani = anim_matrix_histogram(res, limits=[0,1],
                                   bar_style='abs',color_style='phase')
plt.show()

#plotting energy level splitting
fig2, ax = plot_energy_levels([H0,H1],h_labels=["bare", "+ interaction"],N=10)
ax.set_title("JC Model Interaction Splitting")
plt.show()

#expectation value of sigmaz 
fig3, ax3 = plt.subplots(1,1)
ax3.plot(tlist,expect(sz, res.states))
ax3.set_xlabel(r"$t$", fontsize=20)
ax3.set_ylabel(r"$\left<\sigma_z\right>$", fontsize=20);
plt.show()