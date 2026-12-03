# The Fields and the Action 

Conventions (quaternions, sigma and gamma matrices) are in
[conventions.md](conventions.md).

Starting already on a Euclidean 4D lattice. Whether this maps to
any real  non-zero temperature equilibrium is an open question
to me. Using the quantum ensemble

$$
  Z = \mathrm{Tr}\, e^{-\frac{1}{T} \hat H }
$$

A fermion action on a lattice point with normal global symmetries
would be

$$
  S(\bar\Psi,\Psi) = \sum_x \left [
    \bar\Psi_x \gamma_\mu \partial_\mu \Psi_x +
    m\bar \Psi_x \Psi_x 
  \right]
$$

with

$$
  \partial_\mu \Psi_x = \frac{\Psi_{x+\mu} - \Psi_{x-\mu}}{2}
$$

To simplify things later we can use the Weyl basis to split the fermion
$\Psi$ into $\psi_L$ and $\psi_R$, each a 2 index Weyl spinor.

$$
\gamma_\mu = \begin{pmatrix} 0 & \sigma_\mu \cr \bar\sigma_\mu & 0 \end{pmatrix}, \,
\Psi = \begin{pmatrix} \psi_L \cr \psi_R \end{pmatrix}, \,
\bar\Psi = \begin{pmatrix} \bar\psi_R & \bar\psi_L \end{pmatrix}
$$

$$
  S(\bar\psi_L,\psi_L,\bar\psi_R,\psi_R) =
  \sum_x \left [
    \bar\psi_{Lx} \bar \sigma_\mu \partial_\mu \psi_{Lx} +
    \bar\psi_{Rx} \sigma_\mu \partial_\mu \psi_{Rx} +
    m\bar \psi_{Lx} \psi_{Rx} + m \bar \psi_{Rx} \psi_{Lx}
  \right ]
$$


