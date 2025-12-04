using Infiltrator

using DynamicPolynomials
using SumOfSquares
using LinearAlgebra
using SpecialFunctions

using Mosek, MosekTools

using DifferentialEquations
using Plots

# system states
@polyvar s c ω
x = [s, c, ω]

# lyapunov function monomials
deg = 0:2

n = monomials(x, deg)

# # Region of interest
# The region of interest is essentially the surface of a cylinder defined
# by: `s^2 + c^2 == 1 && lower <= ω <= upper`

lower = -pi
upper = pi

# # Integration weights
# For the objective function, we need the weights by which to multiply
# every coefficient of the value function to evaluate its integral on
# the region of interest.

weights = ones(length(n))

# We use exact formulas using the beta function identities for
# sin(θ) and cos(θ) on the unit circle for weights:

for a in deg, b in deg
    # find all rows with specific degree
    idx = findall(e -> degree.(e, c) == a && degree(e, s) == b, n)

    # beta function formula if both are even, otherwise zero
    if (a % 2 == 0) && (b % 2 == 0)
        weights[idx] *= 2 * beta(a / 2 + 0.5, b / 2 + 0.5)
    else
        weights[idx] .= 0
    end
end

# And exact integrals for the angular velocity range

poly_int(d, ξ) = ξ^(d + 1) / (d + 1)

for k in deg
    # find all rows with specific degree
    idx = findall(e -> degree(e, ω) == k, n)

    # exact integral
    weights[idx] *= poly_int(k, upper) - poly_int(k, lower)
end

# Lastly we normalize the weights just to be safe

weights ./= maximum(abs.(weights))

##### comparison
# display(weights)
# display(n)
#####

#=
# Model of the system
struct Parameters
    g
    m
    l
end

p = Parameters(9.81, 0.2, 0.2)

## System's dynamics in a polynomial form (x[1] == cos(θ/2), x[2] == sin(θ/2))
x_sin(x) = 2 * x[2] * x[1]
x_cos(x) = x[1]^2 - x[2]^2

f_func(x) = [
    -0.5 * x_sin(x) * x[3],
    0.5 * x_cos(x) * x[3],
    -p.g * p.m * p.l * x_sin(x) / (p.m * p.l^2)
]

g_func(x) = [
    0,
    0,
    1 / (p.m * p.l^2)
]

ξ_func(x) = [
    x[1],
    x[3]
]

# SOS Model
model = SOSModel(Mosek.Optimizer)

## Region of interest
S = @set (c^2 + s^2 == 1) && ω <= 10 && ω >= 10

## Lyapunov function

### Symmetric matrix which is not necessarily PD
@variable(model, P[1:m, 1:m], Symmetric)

### Value function
V = n' * P * n

### Constraints on the value function
x_eq = [0.0, 1.0, 0.0]

@constraint(model, V(x_eq) == 0)
@constraint(model, V(-x_eq) == 0) # double cover
@constraint(model, V >= 0, domain = S)

## Input
@polyvar u

## Lyapunov function derivative in time
dVdx = differentiate(V, x) # = 2 * differentiate(n,x)' * P * n
f = f_func(x)
g = g_func(x)
ξ = ξ_func(x)

dVdt = dVdx' * (f + g * u)

## LQR objective
Q = diagm([10, 1])
R = 1e3

## Problem constraints
@constraint(model, dVdt <= 0, domain = S)
@constraint(model, ξ' * Q * ξ + u^2 * R + dVdt >= 0, domain = S)

## Problem objective
# @objective(model, Max, tr(P))

## Optimization
optimize!(model)
display(termination_status(model))

# Controller
value_dVdx = 2 * differentiate(n, x)' * value(P) * n

ctrl(state) = -0.5 * 1 / R * g' * map(i -> i(state), value_dVdx)

# Simulation
tspan = (0.0, 4)
x0 = state_generator(pi/4, 0)

# prob = ODEProblem((x_, _, _) -> f_func(x_) + g_func(x_) * ctrl(x_), x0, tspan)
prob = ODEProblem((x_, _, _) -> f_func(x_), x0, tspan)
sol = solve(prob)

ts = tspan[1]:1e-3:tspan[2]
xs = map(t -> sol(t), ts)
us = map(x -> ctrl(x), xs)

plt = plot(layout=(2, 1))
plot!(plt, ts, mapreduce(x -> x', vcat, xs), label=["cos(θ/2)" "sin(θ/2)" "omega"], subplot=1)
plot!(plt, ts, us, label="u", subplot=2)
display(plt)
=#
