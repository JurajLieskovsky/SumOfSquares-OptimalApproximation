using DynamicPolynomials
using SumOfSquares
using LinearAlgebra

using Mosek, MosekTools

using DifferentialEquations
using Plots

# system states
@polyvar s c ω
x = [c, s, ω]

# lyapunov function monomials
n = monomials(x, 0:3)

# utility for generating a state of the polynomial system
state_generator(θ, ω) = [cos(θ/2), sin(θ/2), ω]

# region parameters
ω_range = 100

# integration weights
N = 100
ω_step = ω_range / N
θ_step = pi / N

integration_weights = zeros(length(n))

for ω in -ω_range:ω_step:ω_range, θ in -pi:θ_step:pi
    xk = state_generator(θ, ω)
    integration_weights .+= map(p -> p(xk), n)
end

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

## Input
u_max = 0.5
@polyvar u

## Lyapunov function
@variable(model, V, Poly(n))

## Lyapunov function derivative in time
dVdx = differentiate(V, x)
f = f_func(x)
g = g_func(x)
ξ = ξ_func(x)

dVdt = dVdx' * (f + g * u)

## Set of interest
S = @set (c^2 + s^2 == 1) && (ω <= ω_range) && (ω >= -ω_range)#  && (u <= u_max) && (u >= -u_max)

## LQR objective
Q = diagm([10, 1])
R = 1e3

## Problem constraints
x_eq = [0.0, 1.0, 0.0]

@constraint(model, V(x_eq) == 0)
@constraint(model, V(-x_eq) == 0)
@constraint(model, V >= 0, domain = S)
@constraint(model, dVdt <= 0, domain = S)
@constraint(model, ξ' * Q * ξ + u^2 * R + dVdt >= 0, domain = S)

## Problem objective
@objective(model, Max, integration_weights' * V.a)

## Optimization
optimize!(model)
display(termination_status(model))

# Controller
w = value(V.a)
dndx = differentiate(w' * n, x)
fun_dVdx(x) = map(p -> p(x), dndx)

ctrl(x) = -0.5 * 1 / R * g' * fun_dVdx(x)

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
