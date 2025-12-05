using Infiltrator

using DynamicPolynomials
using SumOfSquares
using LinearAlgebra
using SpecialFunctions

using Dualization
using Mosek, MosekTools
using Clarabel
using SCS

using DifferentialEquations
using Plots

# system states
@polyvar s c ω
x = [s, c, ω]

# lyapunov function monomials
deg = 0:4

n = monomials(x, deg)

# # Region of interest
# The region of interest is essentially the surface of a cylinder defined
# by: `s^2 + c^2 == 1 && lower <= ω <= upper`

lower = -2 * pi
upper = 2 * pi

u_max = 1.8

globally_stable = true

# # Integration weights
# For the objective function, we need the weights by which to multiply
# every coefficient of the value function to evaluate its integral on
# the region of interest.

weights = ones(length(n))

# We use exact formulas using the beta function identities for
# sin(θ) and cos(θ) on the unit circle for weights:

for a in deg, b in deg
    # find all monomials with specific degree of sin(θ) and cos(θ)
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
    # find all monomials with specific degree of ω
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

# Model of the system
struct Parameters
    g
    m
    l
end

p = Parameters(9.81, 1, 0.5)

## System's dynamics in a polynomial form where
#  x[1] == sin(θ), x[2] == cos(θ), x[3] == ω

f_func(x, u) = [
    x[2] * x[3],
    -x[1] * x[3],
    (p.g * p.m * p.l * x[1] + u) / (p.m * p.l^2)
]

## running_cost
x_eq = [0, 1.0, 0]
Q = diagm(5 * ones(3))
R = 1

l_func(x, u) = (x - x_eq)' * Q * (x - x_eq) + u^2 * R

# SOS Model
model = SOSModel(dual_optimizer(SCS.Optimizer))
# model = SOSModel(Mosek.Optimizer)
# model = SOSModel(Clarabel.Optimizer)

## Input
@polyvar u

## polynomial expressions
f = f_func(x, u)
l = l_func(x, u)

## Lyapunov function
@variable(model, V, Poly(n))

## Equilibrium constraint
@constraint(model, V(x_eq) == 0)

## Bellman inequality
S = if globally_stable
    @set (s^2 + c^2 == 1) && (u >= -u_max) && (u <= u_max)
else
    @set (s^2 + c^2 == 1) && (u >= -u_max) && (u <= u_max) && (ω >= lower) && (ω <= upper)
end

@constraint(model, l + differentiate(V, x)' * f >= 0, domain = S)

## Value function positivity
D = if globally_stable
    @set (s^2 + c^2 == 1)
else
    @set (s^2 + c^2 == 1) && (ω >= lower) && (ω <= upper)
end

@constraint(model, V >= 0, domain = D)

## Problem objective
@objective(model, Max, weights' * V.a)

## Optimization
optimize!(model)
display(termination_status(model))

# Plotting
function value_func_value(α, β)
    x_i = [sin(α), cos(α), β]
    value(V)(x_i)
end

α = range(-pi, pi, length=101)
β = range(lower, upper, length=101)
γ = @. value_func_value.(α', β)

contourf(α, β, γ, color=:turbo)


#=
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
