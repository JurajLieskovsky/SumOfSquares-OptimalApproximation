using Infiltrator

using DynamicPolynomials
using SumOfSquares
using LinearAlgebra
using SpecialFunctions

using SCS
#src # using Mosek, MosekTools
#src # using Dualization
#src # using Clarabel

using DifferentialEquations
using Plots

# # Problem description
# In this example we show the approach of approximate dynamic programming using
# sum of squares (SOS) on a simple pendulum.

# We use a simple model of a pendulum defined by its length, mass, and
# gravitational acceleration

struct Parameters
    g
    m
    l
end

p = Parameters(9.81, 1, 0.5)

# For its dynamics to be polynomial, we describe its orientation in the state
# vector using the sine and cosine of the angle θ: `x[1]` ≡ sin(θ),
# `x[2]` ≡ cos(θ), and `x[3]` ≡ ω. This representation does not strictly meet
# the definition of "state" as `x[1]` and `x[2]` are constrained to the manifold
# `x[1]^2 + x[2]^2 == 1`. This however is a common practice, also used when
# representing the orientation of autonomous vehicles/robots using quaternions. 

# For this representation the dynamics of the system take the form 

dynamics(x, u) = [
    x[2] * x[3],
    -x[1] * x[3],
    (p.g * p.m * p.l * x[1] + u) / (p.m * p.l^2)
]

# with an equilibrium point in the upright configuration

x_eq = [0, 1.0, 0]

# As for the running cost, we use

Q = 5 * I(3)
R = 1

running_cost(x, u) = (x - x_eq)' * Q * (x - x_eq) + u^2 * R

# # Region of interest
# In approximate dynamic programming we maximize the integral of the value
# function's approximation over a particular region of interest. In our case we
# are interested in the entire unit circle `x[1]^2 + x[2]^2 == 1` and a range of
# angular velocities `-ω_max <= x[2] <= ω_max`: 

ω_max = 2 * pi

# Together they form a cylinder in the state-space. In regard to the stability
# of the system, we also consider torque limits `-u_max <= u <= u_max`

u_max = 1.8

# as the aim is to design a controller that makes the system stable either on
# the region of interest or the entire state manifold

globally_stable = true

# # Implemenation
# For the implementation we start by choosing the maximal polynomial degree used
# in our value function

deg = 0:4

# As the next step we define polynomial variables `s` ≡ x[1], `c` ≡ x[2],
# `ω` ≡ x[3]

@polyvar s c ω
x = [s, c, ω]

# and `u` ≡ u[1]

@polyvar u

# Finally we define a vector of monomials for the Lyapunov function

monomial_base = monomials(x, deg)

# ## Sum of squares optimization
# We start by initializing a sum of squares model

model = SOSModel(dual_optimizer(SCS.Optimizer))
#src # model = SOSModel(Mosek.Optimizer)
#src # model = SOSModel(Clarabel.Optimizer)

# and converting functions into polynomial expressions

f = dynamics(x, u)
l = running_cost(x, u)

# The Lyapunov function is simply a general purpose polynomial built from the
# monomials

@variable(model, V, Poly(monomial_base))

# constrained to be zero at the desired equilibrium point

@constraint(model, V(x_eq) == 0)

# Additionally we must enforce its positivity either on the entire state
# manifold or on the region of interest

D = if globally_stable
    @set (s^2 + c^2 == 1)
else
    @set (s^2 + c^2 == 1) && (ω >= -ω_max) && (ω <= ω_max)
end

@constraint(model, V >= 0, domain = D)

# and similarly the Bellman inequality

S = if globally_stable
    @set (s^2 + c^2 == 1) && (u >= -u_max) && (u <= u_max)
else
    @set (s^2 + c^2 == 1) && (u >= -u_max) && (u <= u_max) && (ω >= -ω_max) && (ω <= ω_max)
end

@constraint(model, l + differentiate(V, x)' * f >= 0, domain = S)

# For the objective function, we need the weights by which to multiply
# every coefficient of the value function to evaluate its integral on
# the region of interest

weights = ones(length(monomial_base))

# We use exact formulas using the beta function identities for
# sin(θ) and cos(θ) on the unit circle

for a in deg, b in deg
    # find all monomials with specific degree of sin(θ) and cos(θ)
    idx = findall(e -> degree.(e, c) == a && degree(e, s) == b, monomial_base)

    # beta function formula if both are even, otherwise zero
    if (a % 2 == 0) && (b % 2 == 0)
        weights[idx] *= 2 * beta(a / 2 + 0.5, b / 2 + 0.5)
    else
        weights[idx] .= 0
    end
end

# and exact integrals for the angular velocity range

poly_int(d, ξ) = ξ^(d + 1) / (d + 1)

for k in deg
    # find all monomials with specific degree of ω
    idx = findall(e -> degree(e, ω) == k, monomial_base)

    # exact integral
    weights[idx] *= poly_int(k, ω_max) - poly_int(k, -ω_max)
end

# Lastly we normalize the weights just to be safe

weights ./= maximum(abs.(weights))

# and add the objective function

@objective(model, Max, weights' * V.a)

# This completes our problem which we may now optimize

optimize!(model)
display(termination_status(model))

# # Visualization of results
# To reduce the dimensionally of figures, we will unfold the representation
# into the θ-ω plane. We define a mapping function

phase2x(α, β) = [sin(α), cos(α), β]

# and a helper function for evaluating the value function

value_func_value(α, β) = value(V)(phase2x(α, β))

# The countour plot of the value function can be produced as follow

α = range(-pi, pi, length=101)
β = range(-ω_max, ω_max, length=101)
γ = @. value_func_value.(α', β)

contourf(α, β, γ, color=:turbo, xlabel="θ", ylabel="ω")
