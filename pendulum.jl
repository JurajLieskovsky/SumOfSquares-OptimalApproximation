using Infiltrator

using DynamicPolynomials
using SumOfSquares
using LinearAlgebra
using SpecialFunctions

#src # using Dualization
#src # using SCS
using Mosek, MosekTools
#src # using Clarabel

using GLMakie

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

dynamics(x) = [
    x[2] * x[3],
    -x[1] * x[3],
    p.g * p.m * p.l * x[1] / (p.m * p.l^2)
]

B = [0; 0; 1/(p.m*p.l^2);;]

# Additionally we will also define the jacobian that maps between ẋ and [ω ω̇], e.i.
# ẋ = G(x) [ω ω̇], [ω ω̇] = G(x)' ẋ

jacobian(x) = [
    x[2] 0
    -x[1] 0
    0 1
]

# This nonlinear system has an equilibrium point in the upright configuration

x_eq = [0, 1.0, 0]

# around which we will try to stabilize the system. As for the running cost, we use

Q = 5 * I(3)
R = I(1)

running_cost(x) = (x - x_eq)' * Q * (x - x_eq)

# # Region of interest
# In approximate dynamic programming we maximize the integral of the value
# function's approximation over a particular region of interest. In our case we
# are interested in the entire unit circle `x[1]^2 + x[2]^2 == 1` and a range of
# angular velocities `-ω_max <= x[2] <= ω_max`: 

ω_max = 2 * pi

# Together they form a cylinder in the state-space. In regard to the stability
# of the system, we also consider torque limits `-u_max <= u <= u_max`

u_max = 1.8

# # Implemenation
# For the implementation we start by choosing the maximal polynomial degree used
# in our value function

deg = 0:4

# As the next step we define polynomial variables `s ≡ x[1]`, `c ≡ x[2]`, and
# `ω ≡ x[3]`

@polyvar s c ω
x = [s, c, ω]

# We can decide if we take the approach taken by L. Yang, H. Dai, A. Amice and R. Tedrake in "Approximate Optimal Controller Synthesis for Cart-Poles and Quadrotors via Sums-of-Squares" or we use a novel approach

novel = true

if !novel
    @polyvar τ
    u = [τ]
end

# Finally we define a vector of monomials for the Lyapunov function

monomial_base = monomials(x, deg)

# ## Sum of squares optimization
# We start by initializing a sum of squares model

#src # model = SOSModel(dual_optimizer(SCS.Optimizer))
model = SOSModel(Mosek.Optimizer)
#src # model = SOSModel(Clarabel.Optimizer)

# The Lyapunov function is simply a general purpose polynomial built from the
# monomials

@variable(model, V, SumOfSquares.Poly(monomial_base))

# constrained to be zero at the desired equilibrium point

@constraint(model, V(x_eq) == 0)

# Additionally we enforce its positivity on the region of interest

D = @set (s^2 + c^2 == 1) && (ω >= -ω_max) && (ω <= ω_max)

@constraint(model, V >= 0, domain = D)

# and similarly the Bellman inequality

f = dynamics(x)
l = running_cost(x)
dVdx = differentiate(V, x)

if novel
    M = [
        l+dVdx'*f 0.5*dVdx'*B
        0.5*B'*dVdx R
    ]

    @constraint(model, M in PSDCone(), domain = D)

    # constraints that don't make anything better
    # @constraint(model, -0.5 * inv(R) * B' * dVdx .<= u_max, domain=D)
    # @constraint(model, -0.5 * inv(R) * B' * dVdx .>= -u_max, domain=D)

else
    S = @set D && (τ >= -u_max) && (τ <= u_max)

    @constraint(
        model,
        l + u' * R * u + dVdx' * (f + B * u) >= 0,
        domain = S
    )
end

# For the objective function, we need the weights by which to multiply
# every coefficient of the value function to evaluate its integral on
# the region of interest

weights = ones(length(monomial_base))

# We use exact formulas using the beta function identities for
# sin(θ) and cos(θ) on the unit circle

for a in deg, b in deg
    ## find all monomials with specific degree of sin(θ) and cos(θ)
    idx = findall(e -> degree.(e, c) == a && degree(e, s) == b, monomial_base)

    ## beta function formula if both are even, otherwise zero
    if (a % 2 == 0) && (b % 2 == 0)
        weights[idx] *= 2 * beta(a / 2 + 0.5, b / 2 + 0.5)
    else
        weights[idx] .= 0
    end
end

# and exact integrals for the angular velocity range

poly_int(d, ξ) = ξ^(d + 1) / (d + 1)

for k in deg
    ## find all monomials with specific degree of ω
    idx = findall(e -> degree(e, ω) == k, monomial_base)

    ## exact integral
    weights[idx] *= poly_int(k, ω_max) - poly_int(k, -ω_max)
end

# Lastly we normalize the weights just to be safe

weights ./= maximum(abs.(weights))

# and add the objective function

@objective(model, Max, weights' * V.a)

# This completes our problem which we may now optimize

optimize!(model)
display(termination_status(model))

# # Controller
# If the dynamics of our system can be written as f(x,u) = f₁(x) + B u and our
# running cost as l(x,u) = l₁(x) + u' R u then obtaining the optimal input
# becomes a quadratic program in u
#nb # ```math
#nb #  min_u l(x) + u' R u + V_x(x)' (f(x) + B u) \\
#nb #  \text{s.t.} u_max <= u <= u_max
#nb # ```

ctrl(ξ) = map(
    ui -> abs(ui) >= u_max ? sign(ui) * u_max : ui,
    -0.5 * inv(R) * B' * map(e -> e(ξ), value.(dVdx))
)

ctrl_dynamics(ξ) = dynamics(ξ) + B * ctrl(ξ)

dVdt(ξ) = map(e -> e(ξ), value.(dVdx))' * ctrl_dynamics(ξ)

# # Visualization of results
# To reduce the dimensionally of figures, we will unfold the representation
# into the θ-ω plane. We define a mapping function

phase2x(α, β) = [sin(α), cos(α), β]

# and a helper function for evaluating the value function

value_func_value(α, β) = value(V)(phase2x(α, β))
value_func_value_dot(α, β) = dVdt(phase2x(α, β))
input_func_value(α, β) = ctrl(phase2x(α, β))[1]

# The countour plot of the value function can be produced as follow

θ_range = range(-pi, pi, length=51)
ω_range = range(-ω_max, ω_max, length=51)

θs = [θ_i for θ_i in θ_range, _ in ω_range]
ωs = [ω_i for _ in θ_range, ω_i in ω_range]

fig = Figure()

titles = ["V", "dVdt", "u"]

for (i, func) in enumerate([value_func_value, value_func_value_dot, input_func_value])
    ax = Axis(fig[i, 1], xlabel="θ", ylabel="ω", title=titles[i])
    values = func.(θs, ωs)

    contourf!(ax, θs, ωs, values)
    contour!(ax, θs, ωs, values, levels=10, labels=true, color=:white)

    if minimum(values) <= 0 && maximum(values) >= 0
        contour!(ax, θs, ωs, values, levels=[0], labels=true, color=:red)
    end
end

fig

## Arrows
#= function dx(α, β)
    ξ = phase2x(α, β)
    dzdt = jacobian(ξ)' * ctrl_dynamics(ξ)
    Point2f(dzdt)
end
arr = dx.(θs, ωs)

arr_norm = map(a -> norm(a), arr)
arr_scaled = arr ./ arr_norm

arrows2d(θ_range, ω_range, map(a->a[1], arr_scaled), map(a->a[2], arr_scaled), lengthscale=0.2) =#

