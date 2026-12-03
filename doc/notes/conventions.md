# Conventions

Quaternions, Pauli matrices and Euclidean gamma matrices, matching the code
(nalgebra, Hamilton's convention). Directions $\mu = 0, 1, 2, 3$ as in the
code.

## Quaternions

Hamilton's convention:

$$
i^2 = j^2 = k^2 = ijk = -1, \qquad ij = k, \quad jk = i, \quad ki = j
$$

A quaternion $q = (q_0, \vec q)$ corresponds to the $2\times 2$ matrix

$$
q \;\leftrightarrow\; q_0 \mathbb{1} - i\, \vec q \cdot \vec\sigma,
$$

so the units are

$$
1 \leftrightarrow \mathbb{1}, \quad
i \leftrightarrow -i\sigma_1, \quad
j \leftrightarrow -i\sigma_2, \quad
k \leftrightarrow -i\sigma_3,
$$

and the quaternion conjugate $q^\dagger = (q_0, -\vec q)$ is the hermitian
conjugate of the matrix. Pauli matrices:

$$
\sigma_1 = \begin{pmatrix} 0 & 1 \cr 1 & 0 \end{pmatrix}, \quad
\sigma_2 = \begin{pmatrix} 0 & -i \cr i & 0 \end{pmatrix}, \quad
\sigma_3 = \begin{pmatrix} 1 & 0 \cr 0 & -1 \end{pmatrix}
$$

## Euclidean sigma matrices

$\sigma_\mu$ are the quaternion units, $\bar\sigma_\mu$ their conjugates:

$$
\sigma_\mu = (\mathbb{1}, -i\vec\sigma), \qquad
\bar\sigma_\mu = \sigma_\mu^\dagger = (\mathbb{1}, i\vec\sigma)
$$

So for a real 4-vector $V$, $V_\mu \sigma_\mu$ is the quaternion $V$ and
$V_\mu \bar\sigma_\mu$ is $V^\dagger$. They satisfy

$$
\sigma_\mu \bar\sigma_\nu + \sigma_\nu \bar\sigma_\mu
= \bar\sigma_\mu \sigma_\nu + \bar\sigma_\nu \sigma_\mu
= 2\delta_{\mu\nu}
$$

## Euclidean gamma matrices (Weyl basis)

$$
\gamma_\mu = \begin{pmatrix} 0 & \sigma_\mu \cr \bar\sigma_\mu & 0 \end{pmatrix}, \qquad
\gamma_\mu \gamma_\nu + \gamma_\nu \gamma_\mu = 2\delta_{\mu\nu}, \qquad
\gamma_\mu^\dagger = \gamma_\mu
$$

$$
\gamma_5 = \gamma_0 \gamma_1 \gamma_2 \gamma_3
= \begin{pmatrix} -\mathbb{1} & 0 \cr 0 & \mathbb{1} \end{pmatrix}
$$

The upper components are left-handed ($\gamma_5 = -1$), the lower
right-handed:

$$
\Psi = \begin{pmatrix} \psi_L \cr \psi_R \end{pmatrix}, \qquad
\bar\Psi = \begin{pmatrix} \bar\psi_R & \bar\psi_L \end{pmatrix}
$$
