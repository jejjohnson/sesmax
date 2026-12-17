---
title: A planet in boxes
subtitle: "Simulating the ocean and the atmosphere with sesmax, gridax and spectraldiffx: 61 notebooks in eleven parts"
short_title: Contents of the series
description: "The contents of the simulation tutorials for sesmax: 61 notebooks in 22 chapters and eleven parts, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

Cut the sea into boxes. Write down how much water, heat and spin each box holds, and then work out, again and again, what its neighbours pass to it. That is a simulation, and it is how we know where an eddy will drift, when a tsunami will arrive and how a planet can freeze over. This series builds one from nothing, first on a grid of boxes and then with waves, and takes it apart again to see which piece does what. It uses [gridax](https://jejjohnson.github.io/gridax/) for the boxes, [spectraldiffx](https://jejjohnson.github.io/spectraldiffx/) for the waves and [sesmax](https://jejjohnson.github.io/sesmax/) for whole models that you can run, change and take gradients through. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 39 notebooks with a ★ are the core path, which goes from the anatomy of one equation to a model that has learned its own missing term. It can be read alone and in order, and it needs no code that we don't have. If you already know grids and fluxes, read [Part I](#pib-part-1) and then start at [Part VI](#pib-part-6).

**Who does what.** gridax says where each number lives on the grid, what flows between the boxes, and what happens at a coast. spectraldiffx does the same job with sines, cosines and other functions that cover the whole domain. sesmax puts the pieces together into models, and adds wind, friction, long runs and gradients. [integrix](https://jejjohnson.github.io/integrix/) and [diffrax](https://docs.kidger.site/diffrax/) take the steps, and JAX differentiates all of it. Each chapter has an *Under the hood* paragraph that says who does what in that chapter.

**What the letters mean.** [One table](#pib-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Where the proofs are.** The notebooks use an equation, show it working and then break it. The derivations are in the guides and design pages of this site and in the docs of gridax and spectraldiffx, and every chapter links its pages.

**Status.** *New* means the notebook has not been written. *Rework* means that a page in one of our docs already does part of it, and moves into the series. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#pib-build-list) says what is missing. Every number under *Where it breaks* was measured, on a small version of the system it names.

(pib-contents)=
## Contents

The name in brackets is the [system](#pib-systems) the notebook runs on.

```text
A planet in boxes (61)        ★ = core path, ⚒ = needs new code
├── I · The anatomy of a PDE (8): what is every simulation made of?
│   ├── 1  The slope
│   │   ├── ★ 1.1  The whole animal: a state, a slope, a start, an edge, a step  [warm eddy]
│   │   ├── ★ 1.2  Cut it by physics: run each term alone, and see how far each one reaches  [warm eddy]
│   │   ├── ★ 1.3  Cut it by what we know: resolved, approximated, given, missing  [North Atlantic gyre]
│   │   └── ★ 1.4  Which term wins? A few numbers that say what a run is  [North Atlantic gyre]
│   ├── 2  The start and the edge
│   │   ├── ★ 2.1  Where does it begin? Balanced, random and spun-up starts, and how long a model remembers  [ocean jet]
│   │   └── ★ 2.2  What happens at the edge? How many conditions each term wants, and letting waves leave  [ocean swell]
│   └── 3  The step
│       ├── ★ 3.1  From a slope to a step: what a scheme does, and which term sets its limit  [warm eddy]
│       └── ★ 3.2  Cut it by speed: fast terms, slow terms, and a scheme for each  [lake waves]
├── II · A grid of boxes (6): where does each number live?
│   ├── 4  Boxes and walls
│   │   ├── ★ 4.1  What comes in, minus what goes out: the budget of one box  [river plume]
│   │   ├── ★ 4.2  Why the current sits on the walls: staggering, and the pattern a plain grid can't see  [lake]
│   │   ├── ★ 4.3  Land, sea and the line between: one mask and a ring of ghost boxes  [island sea]
│   │   └──   4.4  Round planets, uneven boxes: spheres, stretched levels, layers  [globe]
│   └── 5  Reading the neighbours
│       ├── ★ 5.1  A slope from a few boxes: weights, order, and waves that run slow on a grid  [ocean swell]
│       └── ★ 5.2  Spin and squeeze: vorticity, divergence, and sums that cancel to the last digit  [ocean eddies]
├── III · Move it, mix it (4): what carries a thing from box to box?
│   └── 6  Fluxes
│       ├── ★ 6.1  Smear or wiggle: the choice every transport scheme makes  [ash cloud]
│       ├── ★ 6.2  Sharp edges that stay sharp: limiters and WENO, in two dimensions  [ash cloud]
│       ├──   6.3  Up against the coast, and up through the water: narrower stencils, vertical fluxes  [river plume]
│       └── ★ 6.4  Smooth only what the grid can't hold: diffusion, fourth-order diffusion, stress  [temperature front]
├── IV · The answer everyone must agree on (5): what if one box depends on all of them?
│   └── 7  Elliptic solves
│       ├── ★ 7.1  One eddy is felt everywhere: from spin to flow, and how far the pull reaches  [ocean eddies]
│       ├── ★ 7.2  Turn a solve into a division: sines, cosines, and the wall each one fits  [closed basin]
│       ├── ★ 7.3  A coastline breaks the trick, and a small matrix mends it: capacitance  [island sea]
│       ├──   7.4  Or guess and improve: conjugate gradients and multigrid, with the easy solve as a helper  [island sea]
│       └──   7.5  Water you can't squeeze: the pressure that keeps it so, and flow through a strait  [strait]
├── V · Waves instead of boxes (4): what if every number covers the whole domain?
│   └── 8  Spectral methods
│       ├── ★ 8.1  A slope is a multiplication: Fourier, and the false waves a product makes  [solitons inside the sea]
│       ├── ★ 8.2  Small eddies merge, thin threads tear: turbulence, with waves and then with boxes  [ocean eddies]
│       ├──   8.3  Crowd the points at the wall: Chebyshev  [wind on the sea surface]
│       └──   8.4  All the way round, poles included: spherical harmonics  ⚒  [planetary waves]
├── VI · Water on a turning planet (11): which motions do you keep?
│   ├── 9  Shallow water
│   │   ├── ★ 9.1  A wave crosses an ocean: gravity waves, a seabed, and the step they force  [tsunami]
│   │   ├── ★ 9.2  Drop a bump of water and spin it: adjustment, and the radius that decides who wins  [warm eddy]
│   │   ├── ★ 9.3  Steep and swirling: potential vorticity, and what each scheme keeps  [ocean jet]
│   │   ├──   9.4  How El Niño travels: waves trapped at the equator  [equatorial Pacific]
│   │   └──   9.5  The Moon pulls on a bay: tides  ⚒  [tidal bay]
│   ├── 10 Quasi-geostrophy
│   │   ├── ★ 10.1 Leave the fast waves out: one equation, one solve, longer steps  [ocean eddies]
│   │   └── ★ 10.2 Why the Gulf Stream hugs the west  [North Atlantic gyre]
│   ├── 11 Layers
│   │   ├── ★ 11.1 Stack the layers: vertical modes, one radius each  [North Atlantic gyre]
│   │   ├── ★ 11.2 Where eddies get their energy: an unstable jet, and a budget for every scale  [ocean jet]
│   │   └──   11.3 Layers that move freely: the fast surface wave, what balance threw away, and layers that vanish  ⚒  [ocean jet]
│   └── 12 The sphere
│       └──   12.1 A jet around the planet: shallow water on a band of latitudes  [mid-latitude jet]
├── VII · A model you can take apart (2): how do you change one thing and nothing else?
│   └── 13 Small parts that add up
│       ├── ★ 13.1 Write your own model: every part of the anatomy as an object, then swap one  [lake]
│       └── ★ 13.2 Wind, seasons and everything that comes from outside  [North Atlantic gyre]
├── VIII · Can you trust it? (6): is the code right, is the run right, will it last?
│   ├── 14 Checks
│   │   ├── ★ 14.1 Catch the bug before the run: budgets, symmetry, walls, order, adjoints  [lake]
│   │   └── ★ 14.2 Looks right, is wrong: a current too thin for the grid, and an energy that won't add up  [North Atlantic gyre]
│   └── 15 Long runs
│       ├── ★ 15.1 Ten years in chunks: watch it, stop it, pick it up again  [North Atlantic gyre]
│       ├──   15.2 A run from a file, and a basin with a real coast and seabed  ⚒  [Mediterranean]
│       ├──   15.3 Sixty-four oceans at once: random starts that know the coast, who survives, what the average hides  [ocean eddies]
│       └──   15.4 Why is it slow? Stencils, their gradients, and cutting the sea into pieces  ⚒  [ocean eddies]
├── IX · What the model leaves out (9): what stands in for the rest?
│   ├── 16 Many scales
│   │   ├── ★ 16.1 Keep, drop, stand in: the exact term a coarse sea is missing  [ocean eddies]
│   │   ├── ★ 16.2 Two clocks: drop the fast part, average it, or let it shake the slow one  [weather over the sea]
│   │   └──   16.3 A few patterns instead of a million boxes: reduced models, and what they lose  [ocean eddies]
│   ├── 17 Stand-ins
│   │   ├── ★ 17.1 Too small for the grid: friction laws, and what they must never create  [ocean eddies]
│   │   ├── ★ 17.2 Not in the equations at all: missing physics, and how to tell it from a coarse grid  [North Atlantic gyre]
│   │   └──   17.3 Eddies slide along the layers, and spend energy doing it  ⚒  [ocean jet]
│   └── 18 Learn it
│       ├── ★ 18.1 Which drag made this flow? Gradients through a model, and how far back they hold  [ocean eddies]
│       ├── ★ 18.2 Learn the missing term, let it run, and race it against the fine model  [ocean eddies]
│       └──   18.3 Match the climate, not the weather  ⚒  [ocean eddies]
├── X · The rest of the planet (3): what else is a sum of terms?
│   └── 19 Air, ice and sea
│       ├──   19.1 A planet's temperature in one equation, and how it freezes over  [energy balance]
│       ├──   19.2 Storms on a jet: a two-layer atmosphere  ⚒  [mid-latitude jet]
│       └──   19.3 A slab of sea, a skin of ice, the air above: coupling that loses nothing  ⚒  [polar sea]
└── XI · Put it to work (3): does it hold up on a real problem?
    ├── 20 Ocean
    │   └──   20.1 A Gulf Stream from scratch: from an empty grid to a run you would defend  [North Atlantic gyre]
    ├── 21 Atmosphere
    │   └──   21.1 Ash over a continent: where a jet takes an eruption  [ash cloud, mid-latitude jet]
    └── 22 Coast
        └──   22.1 How high at the harbour? A tsunami, and the gradient that finds its source  [tsunami]
```

(pib-systems)=
## The systems

Every example is something you could go and look at. Each one is small enough to run in a notebook.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Warm eddy | a patch of warm water, carried and mixed | the smallest model with more than one term |
| North Atlantic gyre | a basin-wide swirl with a Gulf Stream on its west side | wind, rotation, friction and a coast in one problem |
| Ocean jet, mid-latitude jet | a fast current or wind that breaks into swirls | energy that moves from the mean flow to the eddies |
| Ocean eddies | hundreds of swirls that merge and shred | turbulence, and the test of every scheme and every closure |
| Ocean swell, lake waves, tsunami | long waves that cross water | a known speed and a known arrival time to check against |
| Lake, closed basin, island sea, strait | water with walls around it and land inside it | edges, masks and solves that must respect them |
| River plume, temperature front, ash cloud | something carried by a flow, with a sharp edge | the choice between smearing and wiggling |
| Solitons inside the sea | single waves that meet and pass through each other | a problem that waves solve better than boxes |
| Wind on the sea surface | a thin layer that turns with depth | points that must crowd at a wall |
| Globe, planetary waves | a whole round planet | boxes of unequal size, and poles |
| Equatorial Pacific, tidal bay | waves that are trapped, and water pulled by the Moon | rotation that changes sign, and forcing with exact periods |
| Mediterranean | a sea with a real coast and a real seabed | what changes when the map is not a rectangle |
| Weather over the sea | a slow ocean shaken by fast storms | two clocks in one problem |
| Energy balance, polar sea | sunlight, heat and ice | the rest of the planet, and parts that must trade fairly |

(pib-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector, a bold capital is a matrix, and $D$ counts entries: $D_x$ numbers in the state and $D_\theta$ parameters. A field on the grid is an array of shape $(N_y, N_x)$, and the state holds all the fields of a model in one long vector. Each chapter defines what it adds before its equations.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $x$, $y$, $z$ | numbers | a place: to the east, to the north and up, in m |
| $N_x$, $N_y$; $\Delta x$, $\Delta y$ | numbers | how many boxes there are each way, and how wide one is, in m |
| $t$, $\Delta t$ | numbers | time, and the length of one step, in s |
| $\mathbf{x}(t)$, $\mathbf{x}_n$ | $(D_x,)$ | the state of the whole model, and its value after $n$ steps |
| $\mathbf{F}(t, \mathbf{x})$ | $(D_x,)$ | the slope: how fast every entry of the state is changing |
| $\mathcal{B}$ | $(D_x,)$ in, $(D_x,)$ out | the rule that fills the ring of boxes around the edge |
| $\Phi_{\Delta t}$ | $(D_x,)$ in, $(D_x,)$ out | one step: it takes the state from $t$ to $t + \Delta t$ |
| $\mathbf{u} = (u, v)$ | $(2,)$ at each place | the current, to the east and to the north, in m s⁻¹ |
| $\phi$ | a number at each place | anything the current carries: heat, salt, ash |
| $\psi$ | a number at each place | the streamfunction, with $u = -\partial_y \psi$ and $v = \partial_x \psi$ |
| $\zeta = \partial_x v - \partial_y u$ | a number at each place | the vorticity: how fast the water spins, in s⁻¹ |
| $q$ | a number at each place | the potential vorticity: the spin that a piece of water keeps |
| $h$, $H$, $\eta$ | numbers at each place | the depth of the water, its depth at rest, and the height of the surface, in m |
| $g$ | a number | gravity, 9.81 m s⁻² |
| $f$, $\beta = \partial_y f$ | numbers | how strongly the planet's turning acts here, in s⁻¹, and how that grows to the north |
| $c_0 = \sqrt{g H}$ | a number | the speed of a long surface wave, in m s⁻¹ |
| $L_d$ | a number | the deformation radius: the size at which rotation matters as much as gravity, in m |
| $\kappa$, $\nu$, $r$ | numbers | mixing of a carried thing and of the current, in m² s⁻¹, and drag, in s⁻¹ |
| $E$, $Z$ | numbers | the energy of the flow, and its enstrophy, which is half the mean of $\zeta^2$ |
| $\boldsymbol{\theta}$ | $(D_\theta,)$ | the parameters of a model |
| $\mathcal{J}$ | a number | a cost, or any single number you want the gradient of |

$\partial_x$ is a slope to the east, and $\partial_t$ is a rate of change in time. $\nabla = (\partial_x, \partial_y)$ is the gradient, $\nabla \cdot \mathbf{u}$ is the divergence and $\nabla^2$ is the Laplacian. $J(a, b) = \partial_x a \partial_y b - \partial_y a \partial_x b$ is the Jacobian, so $J(\psi, q)$ is the current $\psi$ carrying $q$. An index $i$ counts boxes to the east and $j$ to the north, and $i + \frac{1}{2}$ is the wall between box $i$ and box $i + 1$. $O(\Delta x^p)$ means an error that shrinks by $2^p$ when the boxes are halved.

(pib-course)=
## The series

**What it is.** Part I takes one equation apart and names its pieces, and every later part is about one of those pieces. Parts II to V are the tools: boxes, fluxes, solves that cover the whole domain, and waves in place of boxes. Part VI uses them to write down the sea, from one layer of water to several on a round planet. Parts VII and VIII are about models as objects: how to change one piece, and how to know that you can trust the run. Part IX is about what every model leaves out, and part X adds air and ice. Part XI puts it all to work on three larger problems.

**The essence.** A simulation is a list of terms, a start, an edge and a step, and every one of them is a choice.

**Objectives.** By the end of the series you can:

- read any model as a sum of terms, and say what each one does;
- choose a grid, a scheme and a step, and say what would make them fail;
- write a model of the ocean from an empty grid, with wind, a coast and layers;
- test a model so that a wrong one gets caught;
- say what a coarse model is missing, and put something in its place;
- take a gradient through a run, and know when to stop believing it.

(pib-part-1)=
## Part I · The anatomy of a PDE

*What is every simulation made of?*

**What it is.** A partial differential equation (PDE) looks like one thing, and it is five: a state, a slope, a start, an edge and a step. This part runs a tiny model and points at each piece in turn. It then cuts the slope itself in three different ways, because each way answers a different question, and later parts are sorted by them.

| Cut | The question it answers | The pieces |
| --- | --- | --- |
| By physics | which operator do I need? | carrying, mixing, turning, pushing, adding |
| By knowledge | who decides this term? | resolved, approximated, given, missing |
| By speed | which time scheme do I need? | slow, fast |

Every notebook that runs a model opens with the same anatomy card: which terms are on, which are off, and why.

**The essence.** Name the pieces first, and the rest of the subject is one piece at a time.

**Objectives.** By the end of the part you can:

- point to the state, slope, start, edge and step of any model;
- cut a slope by physics, by knowledge and by speed;
- say from a few numbers which terms will matter.

(pib-ch1)=
### 1 · The slope

**ELI5.** A patch of warm water is drifting across the sea. It moves because the current carries it, and it fades because it mixes with the cold water around it. At any moment you can ask both helpers how much they are changing the patch right now, and just add the two answers up. But you can't let one helper work all day, then the other, and add up the two days. While they work together, each one keeps changing what the other one sees.

**What it is.** The first notebook runs the smallest model that has every piece, and names them. The second switches the terms on one at a time: carrying, mixing, turning, pushing and adding from outside. The third cuts the same slope by what we know. Some terms we resolve, some we approximate with a formula and a few numbers, some are given to us as data, and some are missing. The fourth compares the terms by size, so that a few numbers say what a run will look like before you start it.

**The essence.** Slopes add up, and runs don't.

**Objectives.** By the end of the chapter you can:

- write a model as a sum of terms and run each one alone;
- say for each term whether it is resolved, approximated, given or missing;
- say what one experiment treats as unknown, which is its control;
- work out which term wins from the size, the speed and the turning of the flow.

**Symbols.** $\mathbf{F}_k$ is the slope that term $k$ gives, $(D_x,)$. $\mathbf{c}(t)$ holds the $D_c$ covariates, the fields that come from outside, such as wind, $(D_c,)$. $\mathbf{P}$ is an approximated term with parameters $\boldsymbol{\theta}$, $\mathbf{S}$ is a supplied term with weights $\mathbf{w}$, $(D_w,)$, and $\boldsymbol{\epsilon}(t)$ is what is missing; all three are $(D_x,)$. $U$ is a typical speed and $L$ is a typical size.

**Key equations**

- The five pieces: $\frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t} = \mathbf{F}(t, \mathcal{B}(\mathbf{x}))$ with $\mathbf{x}(0) = \mathbf{x}_0$, and $\mathbf{x}_{n+1} = \Phi_{\Delta t}(\mathbf{x}_n)$
- Cut by physics: $\mathbf{F} = \mathbf{F}_\text{carry} + \mathbf{F}_\text{mix} + \mathbf{F}_\text{turn} + \mathbf{F}_\text{push} + \mathbf{F}_\text{add}$
- Cut by knowledge: $\mathbf{F} = \mathbf{F}_\text{resolved}(\mathbf{x}) + \mathbf{P}(\mathbf{x}, \mathbf{c}; \boldsymbol{\theta}) + \mathbf{S}(t, \mathbf{c}; \mathbf{w}) + \boldsymbol{\epsilon}(t)$
- The control is not a fifth piece: it is whatever one experiment treats as unknown among $\mathbf{x}_0$, $\boldsymbol{\theta}$, $\mathbf{w}$ and $\boldsymbol{\epsilon}$
- A warm patch: $\partial_t \phi = -\mathbf{u} \cdot \nabla \phi + \kappa \nabla^2 \phi$
- Who wins: $U L / \kappa$ compares carrying with mixing, $U / (f L)$ compares carrying with turning, and $L / L_d$ compares the size of the flow with the deformation radius

**Under the hood.** A term is an object in sesmax: `sesmax_core.Term`, and `Sum` adds them. `Covariates` holds the fields from outside, and `sesmax_param.Parameterization` is a term with parameters of its own.

**Derivations.** sesmax: [the core design](../design/sesmax_core.md) for terms, and [the param design](../design/sesmax_param.md) for what is approximated. gridax: [the spatial operators](https://jejjohnson.github.io/gridax/spatial-operators/).

**Where it breaks.** Take a patch 3 °C warmer than the sea around it and about 20 km wide, in a current that squeezes it, and run one day. Carrying alone cools the centre by 0.03 °C, and mixing alone cools it by 0.80 °C. Together they cool it by 1.68 °C, twice the sum, because the current keeps sharpening the edges that mixing feeds on.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 1.1 ★ | The whole animal: a state, a slope, a start, an edge, a step | warm eddy | state, slope, start, edge, step; an experiment as a map from the control to a run | new |
| 1.2 ★ | Cut it by physics: run each term alone, and see how far each one reaches | warm eddy | operators one by one, slopes that add, runs that do not | rework, [composable models](composable_models.ipynb), [step 4](step04_burgers_1d.ipynb), [step 8](step08_burgers_2d.ipynb) |
| 1.3 ★ | Cut it by what we know: resolved, approximated, given, missing | North Atlantic gyre | resolved, approximated, given, missing; covariates and controls | new |
| 1.4 ★ | Which term wins? A few numbers that say what a run is | North Atlantic gyre | sizes and speeds, ratios of terms, a forecast of the run before the run | new |

(pib-ch2)=
### 2 · The start and the edge

**ELI5.** You are filming a pond through a small window. A ripple that swims out of the window should simply be gone. But the computer thinks that the window is the whole world, so you have to tell it what lies behind the frame. Tell it "the water there never moves" and the ripple bounces back, upside down. And you have to choose the first picture of the film, or else the pond begins with a splash that nobody threw.

**What it is.** The first notebook starts the same jet in three ways: balanced, random, and after letting the model run by itself for a while. It measures how long each start can still be seen. The second goes to the edge. It counts how many conditions each kind of term needs, and then compares four ways to let a wave leave.

**The essence.** The start is forgotten in the end, and the edge never is.

**Objectives.** By the end of the chapter you can:

- build a start that doesn't make false waves;
- say how long a run remembers where it began;
- count the conditions that a term needs at an edge;
- let a wave leave the domain without an echo.

**Symbols.** $\mathbf{x}_0$ is the first state, $(D_x,)$, and $\mathbf{x}'_0$ is another one close to it. $\lambda$ is how fast two nearby runs drift apart, in s⁻¹. $\phi_\text{b}$ and $\eta_\text{b}$ are values given at the edge, and $n$ is the direction out of the domain. $\gamma$ is the strength of a sponge, in s⁻¹, and it is zero away from the edge.

**Key equations**

- A balanced start: $f v = g \partial_x \eta$ and $f u = -g \partial_y \eta$, so that turning and pushing cancel
- How two runs part: $\Vert \mathbf{x}(t) - \mathbf{x}'(t) \Vert \approx e^{\lambda t} \Vert \mathbf{x}_0 - \mathbf{x}'_0 \Vert$ while the gap is small
- How many conditions: carrying needs one where water comes in and none where it leaves, mixing needs one on every side, and a solve for pressure needs one all the way round
- A wall: $\mathbf{u} \cdot \mathbf{n} = 0$; an open edge: $\partial_t \eta + c_0 \partial_n \eta = 0$, so that a wave leaves at its own speed
- A sponge: $\partial_t \eta = \dots - \gamma (\eta - \eta_\text{b})$
- Filling twice changes nothing: $\mathcal{B}(\mathcal{B}(\mathbf{x})) = \mathcal{B}(\mathbf{x})$

**Under the hood.** `gridax.BC` holds one condition for each face, such as `Dirichlet`, `Wall`, `Outflow` or `Sponge`, and `fill_ghosts` writes them into the ring around the grid. The starts come from `sesmax_ocean.initial_conditions`.

**Derivations.** gridax: [boundary conditions](https://jejjohnson.github.io/gridax/boundary-conditions/). sesmax: [the C-grid and boundary conditions](cgrid_and_boundaries.ipynb).

**Where it breaks.** Send one long wave at the edge of the model. If the edge holds the surface at a fixed height, the whole wave comes back upside down, with 99.95% of its height. If the edge lets it leave at the wave speed, 0.7% comes back, and with a sponge 0.5%.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 2.1 ★ | Where does it begin? Balanced, random and spun-up starts, and how long a model remembers | ocean jet | balance, random starts, spin-up, how long a start is remembered | new |
| 2.2 ★ | What happens at the edge? How many conditions each term wants, and letting waves leave | ocean swell | conditions per term, walls, open edges, sponges | rework, [the C-grid and boundaries](cgrid_and_boundaries.ipynb), [gridax, boundary conditions](https://jejjohnson.github.io/gridax/boundary-conditions/) |

(pib-ch3)=
### 3 · The step

**ELI5.** You know how fast everything is changing right now, and you want to know what the sea looks like tomorrow. So you take a small step, look again, and take another one. If the step is so long that the water would jump over a whole box, your picture goes mad. Some things are quick and some are slow, and the quickest one sets the pace for all of them. Unless you treat the quick one separately.

**What it is.** The first notebook turns a slope into a step, and finds the longest step that each term allows. Carrying cares about the width of a box, and mixing cares about its square, so the two swap places when the boxes shrink. The second cuts the slope by speed, and gives each half its own scheme. There are whole books on time stepping, and a series of ours: [Add it up](https://jejjohnson.github.io/integrix/tutorials/), where the schemes themselves are taught.

**The essence.** The grid and the fastest term choose your step, and you don't.

**Objectives.** By the end of the chapter you can:

- turn a slope into a run;
- work out the longest step that each term allows;
- split a slope into a fast and a slow part, and step each one well.

**Symbols.** $U$ is the fastest current on the grid. $\mathbf{F}_\text{slow}$ and $\mathbf{F}_\text{fast}$ are the two halves of the slope, $(D_x,)$ each.

**Key equations**

- The simplest step: $\Phi_{\Delta t}(\mathbf{x}) = \mathbf{x} + \Delta t \mathbf{F}(t, \mathcal{B}(\mathbf{x}))$
- What carrying allows: $\Delta t \le \Delta x / U$, up to a number that depends on the scheme
- What mixing allows: $\Delta t \le \Delta x^2 / (2 \kappa)$ in one direction, and half of it in two
- What waves allow: $\Delta t \le \Delta x / c_0$
- Two speeds: $\mathbf{x}_{n+1} = \mathbf{x}_n + \Delta t \mathbf{F}_\text{slow}(\mathbf{x}_n) + \Delta t \mathbf{F}_\text{fast}(\mathbf{x}_{n+1})$, with the fast half taken at the new time

**Under the hood.** `explicit` and `implicit` in sesmax mark each term, `build_diffrax_terms` hands the two halves to diffrax, and `stable_step` works out the limit.

**Derivations.** gridax: [time integration](https://jejjohnson.github.io/gridax/time-integration/). integrix: [the series on time stepping](https://jejjohnson.github.io/integrix/tutorials/).

**Where it breaks.** With boxes of 2 km, a current of 0.5 m s⁻¹ and mixing of 1000 m² s⁻¹, a step of 1300 s runs well. Halve the boxes to see more detail and keep the step: the carrying limit has only dropped to 2000 s, but the mixing limit is now 500 s. After 26 steps the temperature is past a million degrees.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 3.1 ★ | From a slope to a step: what a scheme does, and which term sets its limit | warm eddy | a step as a map, the limit of each term, halving the boxes | rework, [step 1](step01_linear_convection_1d.ipynb), [step 3](step03_diffusion_1d.ipynb) |
| 3.2 ★ | Cut it by speed: fast terms, slow terms, and a scheme for each | lake waves | fast and slow terms, implicit and explicit, small steps inside large ones | new |

(pib-part-2)=
## Part II · A grid of boxes

*Where does each number live?*

**What it is.** A grid is more than a list of points. It says what each number means, which numbers are neighbours, and where the walls and the land are. This part builds one with care, because most mistakes in a model are made here and show up much later.

**The essence.** Heat lives in the box and the current lives on its walls.

**Objectives.** By the end of the part you can:

- place each field where its slope will be needed;
- build a grid with land, with uneven boxes or on a globe;
- say how well a stencil sees a wave.

(pib-ch4)=
### 4 · Boxes and walls

**ELI5.** Think of a house with many rooms and a counter at every door. If you know how many people went through each door, you know how many are in each room, and nobody gets lost. So you keep the crowd in the rooms, and the counting at the doors. A room with no doors is land. And around the house you build a ring of pretend rooms, so that every real room has neighbours.

**What it is.** The first notebook follows the budget of one box, with a river running into the sea. The second moves the current onto the walls between the boxes, and shows a pattern that a plain grid can't feel at all. The third adds land with one mask, and the ring of extra boxes that holds the edge. The fourth makes the boxes uneven: on a globe, in a stretched water column, and in layers that move up and down.

**The essence.** What leaves one box enters the next, so the total can only change at the edge.

**Objectives.** By the end of the chapter you can:

- write the budget of a box as four fluxes;
- place heat, current and spin on a staggered grid;
- add an island with one array;
- measure boxes that are not all the same size.

**Symbols.** $A_{i,j}$ is the area of box $(i, j)$ and $\phi_{i,j}$ is the mean of $\phi$ over it. $\mathcal{F}$ is the flux through a wall, for each metre of the wall. $m_{i,j}$ is the mask, 1 for water and 0 for land, so the whole mask is $(N_y, N_x)$. $R$ is the radius of the planet, $\lambda$ is longitude and $\varphi$ is latitude.

**Key equations**

- One box: $A_{i,j} \partial_t \phi_{i,j} = -\Delta y (\mathcal{F}_{i+\frac{1}{2},j} - \mathcal{F}_{i-\frac{1}{2},j}) - \Delta x (\mathcal{F}_{i,j+\frac{1}{2}} - \mathcal{F}_{i,j-\frac{1}{2}})$
- The whole sea: $\partial_t \sum_{i,j} A_{i,j} \phi_{i,j}$ is only what crosses the outer edge, because every inner wall is counted twice with opposite signs
- Staggered: $\partial_t u_{i+\frac{1}{2}} = -g (\eta_{i+1} - \eta_i) / \Delta x$, with two neighbours and no gap between them
- A wall with land on either side is shut: $m^u_{i+\frac{1}{2},j} = m_{i,j} m_{i+1,j}$
- On a globe: $\Delta x = R \cos \varphi \Delta \lambda$ and $\Delta y = R \Delta \varphi$

**Under the hood.** `CartesianCGrid2D`, `StretchedCGrid2D` and `SphericalCGrid2D` from gridax hold the widths and areas. `Mask2D` works out the mask on every wall and corner from the one in the boxes. `CField` is an array that knows where on the grid it lives.

**Derivations.** gridax: [the C-grid](https://jejjohnson.github.io/gridax/cgrid-discretization/), [masks](https://jejjohnson.github.io/gridax/masks/), [fields](https://jejjohnson.github.io/gridax/fields/), [layers and 3-D](https://jejjohnson.github.io/gridax/multilayer-vs-3d/).

**Where it breaks.** Put a checkerboard on the surface of a lake, 10 cm up in one box and 10 cm down in the next, with boxes of 1 km. On a plain grid the slope of the surface is exactly zero, so the pattern stays for ever. On the staggered grid the same surface pushes the water with 0.00196 m s⁻², and it starts to fall at once.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 4.1 ★ | What comes in, minus what goes out: the budget of one box | river plume | cell means, fluxes through walls, a total that closes | new |
| 4.2 ★ | Why the current sits on the walls: staggering, and the pattern a plain grid can't see | lake | collocated and staggered grids, the checkerboard, the four kinds of points | rework, [the C-grid and boundaries](cgrid_and_boundaries.ipynb) |
| 4.3 ★ | Land, sea and the line between: one mask and a ring of ghost boxes | island sea | one mask for centres, walls and corners, ghost boxes, dry boxes | rework, [gridax, masks](https://jejjohnson.github.io/gridax/demo-masks/) |
| 4.4 | Round planets, uneven boxes: spheres, stretched levels, layers | globe | widths and areas, longitude and latitude, stretched levels, moving layers | new |

(pib-ch5)=
### 5 · Reading the neighbours

**ELI5.** You are standing on a hill in thick fog, and you want to know how steep it is. You can ask a friend one step ahead and a friend one step behind how high they are. With two friends you get a fair guess, and with four you get a better one. But if the ground goes up and down between you and your friends, none of you will notice. On a grid, short waves are bumps like that: the computer sees them poorly, so it moves them too slowly.

**What it is.** The first notebook makes a slope from two boxes and then from more, and measures how fast a wave travels on the result. The second builds spin and squeeze from the same differences. It shows that some sums cancel to the last digit on a staggered grid, whatever the field looks like.

**The essence.** A stencil is a pair of glasses, and short waves are always out of focus.

**Objectives.** By the end of the chapter you can:

- work out the weights of a stencil, and measure its order;
- predict how late a wave will arrive because of the grid;
- compute spin and squeeze on a staggered grid;
- name the identities that your grid keeps exactly.

**Symbols.** $a_m$ is the weight of the neighbour $m$ boxes away. $k$ is the wavenumber of a wave, $2 \pi$ over its length, and $k_\text{grid}$ is the wavenumber that the grid sees in its place.

**Key equations**

- A slope from neighbours: $\partial_x \phi \approx \frac{1}{\Delta x} \sum_m a_m \phi_{i+m}$, with an error of $O(\Delta x^p)$
- What a plain grid sees: $k_\text{grid} = \sin(k \Delta x) / \Delta x$; on a staggered one: $k_\text{grid} = 2 \sin(k \Delta x / 2) / \Delta x$
- A wave on the grid travels at $c_0 k_\text{grid} / k$, which is always slower
- Spin and squeeze: $\zeta = \partial_x v - \partial_y u$ and $\delta = \partial_x u + \partial_y v$
- Exact on the grid: the spin of a gradient is zero, and the squeeze of $(-\partial_y \psi, \partial_x \psi)$ is zero

**Under the hood.** `gridax.difference` and `interpolate` move between the points of the grid. `curl`, `divergence`, `gradient` and `grad_perp` are built from them.

**Derivations.** gridax: [stencils](https://jejjohnson.github.io/gridax/stencils/), [interpolation](https://jejjohnson.github.io/gridax/interpolation/), [spatial operators](https://jejjohnson.github.io/gridax/spatial-operators/).

**Where it breaks.** A swell whose waves are only four boxes long runs at 64% of its true speed on a plain grid, at 90% on a staggered one and at 97.5% with a wider staggered stencil. On the plain grid the energy of those waves doesn't move at all: the crests crawl forward and the group stands still.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 5.1 ★ | A slope from a few boxes: weights, order, and waves that run slow on a grid | ocean swell | weights from a Taylor series, order, waves that run late | rework, [spectraldiffx, grid against waves](https://jejjohnson.github.io/spectraldiffx/ps-vs-fd2-eigenvalues/) |
| 5.2 ★ | Spin and squeeze: vorticity, divergence, and sums that cancel to the last digit | ocean eddies | curl, divergence, identities that hold to rounding | new |

(pib-part-3)=
## Part III · Move it, mix it

*What carries a thing from box to box?*

**What it is.** Two of the pieces from Part I get a part of their own, because nearly every model has them: carrying and mixing. Both are fluxes through walls. The trouble is that a wall needs one value, and the grid only has the two on either side.

**The essence.** The whole subject is one question: what is the value at the wall?

**Objectives.** By the end of the part you can:

- choose a scheme by what you can't accept;
- treat a coast with care;
- add only as much mixing as the grid needs.

(pib-ch6)=
### 6 · Fluxes

**ELI5.** A cloud of ash has a sharp edge: ash on this side, clean air on that side. The computer has to push the cloud from box to box. A careful helper always passes on the average, and after a while the cloud is a smudge. A bold helper guesses the shape of the edge, and gets it wrong in a funny way: somewhere there is less than no ash. A clever helper is bold where the cloud is smooth, and careful at the edge.

**What it is.** The first notebook shows the two ways to be wrong, with the simplest schemes of each kind. The second adds limiters and WENO, which look at the data before they decide, and runs them in two dimensions. The third goes to a coast, where half of the stencil is on land, and then up and down through the water. The fourth is about mixing: ordinary, fourth-order, and the stress that slows a current.

**The essence.** You can have a sharp edge or a simple scheme, and not both.

**Objectives.** By the end of the chapter you can:

- say from a picture what kind of scheme made it;
- keep a tracer between its smallest and its largest value;
- narrow a stencil near land;
- remove noise at the size of a box and leave the eddies alone.

**Symbols.** $\hat{\phi}_{i+\frac{1}{2}}$ is the value that a scheme puts at the wall. $\rho$ compares the slope behind the wall with the slope at it, and $\chi(\rho)$ is the limiter, a number from 0 to 2. $\omega_s$ are the weights of WENO, one for each small stencil $s$, and $\hat{\phi}^{(s)}$ is what that stencil says. $\kappa_4$ is fourth-order mixing, in m⁴ s⁻¹.

**Key equations**

- Carrying is a flux: $\partial_t \phi = -\nabla \cdot (\mathbf{u} \phi)$, with $\mathcal{F}_{i+\frac{1}{2}} = u_{i+\frac{1}{2}} \hat{\phi}_{i+\frac{1}{2}}$
- Careful: $\hat{\phi}_{i+\frac{1}{2}} = \phi_i$ when the current goes to the east, which mixes like $\kappa_\text{false} = u \Delta x / 2$
- Bold: $\hat{\phi}_{i+\frac{1}{2}} = \frac{1}{2} (\phi_i + \phi_{i+1})$, which wiggles
- With a limiter: $\hat{\phi}_{i+\frac{1}{2}} = \phi_i + \frac{1}{2} \chi(\rho) (\phi_{i+1} - \phi_i)$
- WENO: $\hat{\phi} = \sum_s \omega_s \hat{\phi}^{(s)}$, where a stencil that crosses the edge gets almost no weight
- Mixing: $\partial_t \phi = \nabla \cdot (\kappa \nabla \phi)$, and fourth order $-\kappa_4 \nabla^4 \phi$, which takes 16 times less from a wave that is twice as long

**Under the hood.** `gridax.advect` takes the scheme as an object: `Upwind`, `Centred`, `TVD` or `WENO`. Near a coast it falls back to narrower stencils. `diffuse`, `biharmonic` and `stress_divergence` do the mixing.

**Derivations.** gridax: [advection](https://jejjohnson.github.io/gridax/advection/), [schemes](https://jejjohnson.github.io/gridax/schemes/), [spatial operators](https://jejjohnson.github.io/gridax/spatial-operators/).

**Where it breaks.** Turn a round ash cloud once, on 100 by 100 boxes, with a true maximum of 1. The careful scheme leaves 0.41 of it. The bold one ends between −0.42 and 1.53, so a warning based on it would invent ash in clean air. With a limiter or with WENO the cloud stays between 0 and 1.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 6.1 ★ | Smear or wiggle: the choice every transport scheme makes | ash cloud | upwind, centred, false mixing, over- and undershoots | rework, [gridax, 1-D schemes](https://jejjohnson.github.io/gridax/advection-1d-schemes/), [step 2](step02_nonlinear_convection_1d.ipynb), [step 5](step05_linear_convection_2d.ipynb) |
| 6.2 ★ | Sharp edges that stay sharp: limiters and WENO, in two dimensions | ash cloud | limiters, WENO, one turn of a cloud | rework, [gridax, rotation](https://jejjohnson.github.io/gridax/advection-2d-rotation/), [step 6](step06_nonlinear_convection_2d.ipynb) |
| 6.3 | Up against the coast, and up through the water: narrower stencils, vertical fluxes | river plume | stencils beside land, vertical carrying, mixing up and down | rework, [gridax, with a coast](https://jejjohnson.github.io/gridax/advection-2d-masked/) |
| 6.4 ★ | Smooth only what the grid can't hold: diffusion, fourth-order diffusion, stress | temperature front | second and fourth order, noise at the size of a box, stress | rework, [step 7](step07_diffusion_2d.ipynb) |
(pib-part-4)=
## Part IV · The answer everyone must agree on

*What if one box depends on all of them?*

**What it is.** Up to here a box only talked to its neighbours. Some fields can't be found that way. The current around an eddy is felt across the whole basin at once, and the pressure that keeps water from piling up has to be right everywhere or nowhere. This part solves that kind of problem in several ways and says when to use each.

**The essence.** One field, one solve, and every box has a say.

**Objectives.** By the end of the part you can:

- recognise a problem that needs a solve;
- pick the fastest solver that fits your walls and your coast;
- make water that can't be squeezed.

(pib-ch7)=
### 7 · Elliptic solves

**ELI5.** Stretch a rubber sheet over a frame and push a finger into it. The whole sheet moves, not only the bit under your finger. If I tell you how hard every finger pushes, you can work out the shape of the sheet, but not one point at a time, because every point leans on its neighbours. If the frame is a plain rectangle there is a magic trick that makes it easy. If there is an island in the middle the trick fails, and a small extra sum repairs it.

**What it is.** The first notebook goes from spin to flow, and adds a screen that makes the pull die out with distance. The second turns the solve into a division, by writing the field as waves that fit the walls. The third puts an island in the basin, which breaks the waves, and mends them with a small matrix made once. The fourth solves the same problem by guessing and improving, with the easy solve as a helper. The fifth uses a solve to find the pressure that keeps water from being squeezed, and sends it through a strait.

**The essence.** In the right basis a solve is a division.

**Objectives.** By the end of the chapter you can:

- turn vorticity into a current, with the right walls;
- match each kind of wall to its sine or cosine;
- solve around an island, directly or by iterating;
- project a velocity so that it no longer piles up.

**Symbols.** $\lambda$ is the screening, in m⁻², which is $1 / L_d^2$ in a rotating sea, and $s$ is the right-hand side, a number in each box. $\hat{\psi}_k$ is the part of $\psi$ in wave $k$, and $\mu_k$ is what the Laplacian does to that wave, a negative number. $\mathcal{G}$ is the easy solve on the full rectangle, and $N_c$ is the number of boxes along the coast. $\mathbf{E}$ puts a number on each of those boxes, $(N_x N_y, N_c)$, $\boldsymbol{\rho}$ holds those numbers, $(N_c,)$, and $\mathbf{C}$ is the capacitance matrix, $(N_c, N_c)$. $p$ is the pressure divided by density, and $\tilde{\mathbf{u}}$ is a current before the pressure has acted.

**Key equations**

- From spin to flow: $\nabla^2 \psi = \zeta$ with $\psi = 0$ on the wall, and then $\mathbf{u} = (-\partial_y \psi, \partial_x \psi)$
- With a screen: $(\nabla^2 - \lambda) \psi = s$, whose pull fades like $e^{-\sqrt{\lambda} d}$ with the distance $d$
- A division: $\hat{\psi}_k = \hat{s}_k / (\mu_k - \lambda)$
- An island: $\psi = \mathcal{G}(s + \mathbf{E} \boldsymbol{\rho})$, where $\mathbf{C} \boldsymbol{\rho} = -\mathbf{E}^\top \mathcal{G}(s)$ and $\mathbf{C} = \mathbf{E}^\top \mathcal{G} \mathbf{E}$
- Water you can't squeeze: $\nabla^2 p = \nabla \cdot \tilde{\mathbf{u}} / \Delta t$, and then $\mathbf{u} = \tilde{\mathbf{u}} - \Delta t \nabla p$

**Under the hood.** spectraldiffx has one solver for each pair of walls, such as `DirichletHelmholtzSolver2D` and `MixedBCHelmholtzSolver2D`, and `build_capacitance_solver` for an island. gridax has the masked operators, a multigrid solver, and `make_spectral_preconditioner`, which hands the easy solve to an iterative one. How the iterations work is taught in [the linear algebra series](https://jejjohnson.github.io/gaussx/tutorials/).

**Derivations.** spectraldiffx: [elliptic solvers](https://jejjohnson.github.io/spectraldiffx/elliptic-solvers/), [capacitance](https://jejjohnson.github.io/spectraldiffx/capacitance/), [the transforms](https://jejjohnson.github.io/spectraldiffx/spectral-transforms/). gridax: [elliptic solvers](https://jejjohnson.github.io/gridax/elliptic-solvers/), [multigrid](https://jejjohnson.github.io/gridax/multigrid-solver/). sesmax: [elliptic inversions](../guide/elliptic_inversions.md).

**Where it breaks.** Put an eddy beside an island in a basin 400 km wide, and use the fast solver for a plain rectangle. It sends 5,500 m² s⁻¹ straight through the island, 38% of the whole range of the streamfunction. The capacitance method and the iterative solver both send nothing, and they agree with each other to ten digits.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 7.1 ★ | One eddy is felt everywhere: from spin to flow, and how far the pull reaches | ocean eddies | vorticity to streamfunction, screening, the reach of one eddy | rework, [streamfunction](streamfunction_inversion.ipynb), [screening](helmholtz_screening.ipynb), [step 9](step09_laplace_2d.ipynb), [step 11](step11_helmholtz_2d.ipynb) |
| 7.2 ★ | Turn a solve into a division: sines, cosines, and the wall each one fits | closed basin | eigenfunctions of a box, sine and cosine transforms, which wall needs which | rework, [step 10](step10_poisson_2d.ipynb), [spectraldiffx, elliptic solvers](https://jejjohnson.github.io/spectraldiffx/demo-elliptic-solvers/), [spectraldiffx, walls and waves](https://jejjohnson.github.io/spectraldiffx/eigenfunction-gallery/), [spectraldiffx, mixed walls](https://jejjohnson.github.io/spectraldiffx/mixed-bc-solvers/) |
| 7.3 ★ | A coastline breaks the trick, and a small matrix mends it: capacitance | island sea | a correction on the coast, a small matrix made once | rework, [spectraldiffx, capacitance](https://jejjohnson.github.io/spectraldiffx/demo-capacitance/) |
| 7.4 | Or guess and improve: conjugate gradients and multigrid, with the easy solve as a helper | island sea | conjugate gradients, multigrid, a good helper | rework, [inversion methods](inversion_methods.ipynb), [spectraldiffx, comparison](https://jejjohnson.github.io/spectraldiffx/solver-comparison/) |
| 7.5 | Water you can't squeeze: the pressure that keeps it so, and flow through a strait | strait | projection, a pressure with the right walls, water through a gap | rework, [pressure Poisson](pressure_poisson.ipynb), [uneven walls](inhomogeneous_bcs_tutorial.ipynb), [step 12](step12_cavity_flow.ipynb), [step 13](step13_channel_flow.ipynb) |

(pib-part-5)=
## Part V · Waves instead of boxes

*What if every number covers the whole domain?*

**What it is.** A box knows one place. A wave covers the whole domain, and a smooth field is a short list of waves. This part gives up the boxes, gains a great deal of accuracy, and finds out what it costs.

**The essence.** A slope becomes a multiplication, and a product becomes the hard part.

**Objectives.** By the end of the part you can:

- say when waves beat boxes, and when they don't;
- keep a product from making false waves.

(pib-ch8)=
### 8 · Spectral methods

**ELI5.** You can describe a tune by drawing the wiggle of the air, or by writing down its notes. With notes, some things get very easy: to make the tune twice as fast, you just change each note. But play two tunes at the same time and new notes appear that were in neither. If your notebook has no line for a note that high, it gets written on the wrong line, and the music turns to noise.

**What it is.** The first notebook takes a slope by multiplying, and meets the false waves that a product makes, on waves that live inside the sea. The second runs the same turbulence with waves and with boxes. The third puts walls back, with points that crowd towards them. The fourth goes all the way round a planet, poles included.

**The essence.** On a smooth field with no coast, nothing beats a short list of waves.

**Objectives.** By the end of the chapter you can:

- differentiate with a Fourier transform;
- remove the false waves from a product;
- choose between Fourier, Chebyshev and spherical harmonics;
- compare a spectral run with a run on boxes fairly.

**Symbols.** $\hat{\phi}_k$ is the part of $\phi$ in the wave with wavenumber $k$, a complex number. $N$ is the number of points in one direction, and $k_\text{max}$ is the highest wavenumber they can hold. $T_m$ is the $m$-th Chebyshev polynomial, and $a_m$ is its coefficient. $Y_\ell^m$ is a spherical harmonic with total wavenumber $\ell$ and $m$ waves around the planet, $R$ is the radius, $\lambda$ longitude and $\varphi$ latitude.

**Key equations**

- A slope is a multiplication: $\widehat{\partial_x \phi}_k = \mathrm{i} k \hat{\phi}_k$
- A product makes new waves: $k_1$ and $k_2$ give $k_1 + k_2$, and past $k_\text{max}$ the grid mistakes it for $k_1 + k_2 - 2 k_\text{max}$
- The two-thirds rule: set $\hat{\phi}_k = 0$ for $\vert k \vert > \frac{2}{3} k_\text{max}$
- Turbulence: $\partial_t \zeta + J(\psi, \zeta) = \nu \nabla^2 \zeta$
- With walls: $\phi(x) = \sum_m a_m T_m(x)$ at the points $x_j = \cos(\pi j / N)$
- On a planet: $\nabla^2 Y_\ell^m = -\ell (\ell + 1) Y_\ell^m / R^2$

**Under the hood.** `FourierGrid2D`, `SpectralDerivative2D` and `SpectralFilter2D` from spectraldiffx, with `ChebyshevGrid1D` and `SphericalHarmonicTransform` for the other two geometries.

**Derivations.** spectraldiffx: [Fourier](https://jejjohnson.github.io/spectraldiffx/fourier/), [Chebyshev](https://jejjohnson.github.io/spectraldiffx/chebyshev/), [spherical harmonics](https://jejjohnson.github.io/spectraldiffx/spherical/).

**Where it breaks.** Run turbulence on 128 by 128 points without viscosity. With the two-thirds rule the energy stays the same to four digits for as long as we ran it. Without the rule the energy is still right to 0.03% halfway to the end, and then the run is gone, before an eddy has turned once.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 8.1 ★ | A slope is a multiplication: Fourier, and the false waves a product makes | solitons inside the sea | derivatives by multiplying, false waves, the two-thirds rule | rework, [spectraldiffx, solitons](https://jejjohnson.github.io/spectraldiffx/kdv/), [spectraldiffx, products](https://jejjohnson.github.io/spectraldiffx/pseudospectral-part2/) |
| 8.2 ★ | Small eddies merge, thin threads tear: turbulence, with waves and then with boxes | ocean eddies | energy to large scales, enstrophy to small ones, waves against boxes | rework, [spectraldiffx, turbulence](https://jejjohnson.github.io/spectraldiffx/navier-stokes-2d/) |
| 8.3 | Crowd the points at the wall: Chebyshev | wind on the sea surface | points at the wall, boundary layers, solves with walls | new |
| 8.4 | All the way round, poles included: spherical harmonics | planetary waves | harmonics, planetary waves, no trouble at the pole | new ⚒ |

(pib-part-6)=
## Part VI · Water on a turning planet

*Which motions do you keep?*

**What it is.** The sea has fast waves, slow eddies and a slower swirl the size of an ocean. Nobody computes all of them at once. This part writes down one layer of water, then removes the fast waves on purpose, then stacks layers, and then wraps it all around a planet.

**The essence.** Every model of the sea is a choice of which waves to leave out.

**Objectives.** By the end of the part you can:

- choose between shallow water, quasi-geostrophy and layers for a question;
- say which waves each one has, and what step they force;
- explain why strong currents sit on the western side of oceans.

(pib-ch9)=
### 9 · Shallow water

**ELI5.** Tip a tray of water and let go: it sloshes from side to side. Now do it on a merry-go-round. The water starts to run downhill, the turning pushes it sideways, and it ends up going round the bump and not away from it. A small bump runs off before it feels the turning. A big bump stays, and becomes an eddy.

**What it is.** The first notebook sends a tsunami across an ocean with a shelf at the far side. The second drops a bump of water on a turning planet, and finds the size that decides whether it stays. The third makes the waves steep and the flow swirling, and shows that a scheme can keep the energy or the enstrophy. The fourth goes to the equator, where the turning changes sign and traps waves along a line. The fifth lets the Moon pull on a bay.

**The essence.** Water wants to run downhill, and the planet won't let it.

**Objectives.** By the end of the chapter you can:

- predict when a long wave arrives;
- say whether a bump becomes a wave or an eddy;
- follow potential vorticity, and choose a scheme by what it keeps;
- explain how a signal crosses the Pacific along the equator.

**Symbols.** $z_b$ is the height of the seabed, in m, so that $h = \eta + H - z_b$. $B$ is the Bernoulli potential, in m² s⁻², and $\hat{\mathbf{z}}$ points up. $L_\text{eq}$ is the width of the trapped waves at the equator, in m. $\eta_\text{tide}$ is the height that the Moon and the Sun ask for, in m.

**Key equations**

- Water that piles up: $\partial_t h + \nabla \cdot (h \mathbf{u}) = 0$
- Water that is pushed: $\partial_t \mathbf{u} + (\zeta + f) \hat{\mathbf{z}} \times \mathbf{u} = -\nabla B$ with $B = g \eta + \frac{1}{2} \Vert \mathbf{u} \Vert^2$
- The speed of a long wave: $c_0 = \sqrt{g H}$, which is 200 m s⁻¹ over 4,000 m and 31 m s⁻¹ over 100 m
- The size that decides: $L_d = c_0 / f$
- What each piece of water keeps: $q = (\zeta + f) / h$
- At the equator, where $f = \beta y$: the width is $L_\text{eq} = \sqrt{c_0 / \beta}$
- With a tide: $g \nabla \eta$ becomes $g \nabla (\eta - \eta_\text{tide})$

**Under the hood.** `sesmax_ocean.swm.NonlinearShallowWater2D` is the full model. `gridax.advect_momentum` has a form that keeps the energy and one that keeps the enstrophy. The tsunami's seabed is written by hand on `GridOps`, because no model in sesmax has a seabed yet.

**Derivations.** sesmax: [rotating flows](../guide/rotating_flows.md), [the ocean design](../design/sesmax_ocean.md). gridax: [spatial operators](https://jejjohnson.github.io/gridax/spatial-operators/).

**Where it breaks.** A tsunami crosses 3,000 km of deep ocean and then a shelf 250 km wide and 100 m deep. Leave the shelf out and the model says that it arrives after 210 minutes, with a height of 1.0 m. With the shelf it takes 326 minutes and is 2.0 m high: later, and twice as tall.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 9.1 ★ | A wave crosses an ocean: gravity waves, a seabed, and the step they force | tsunami | long waves, a sloping seabed, arrival times | rework, [step 14](step14_gravity_waves_1d.ipynb), [step 15](step15_shallow_water_1d.ipynb), [gridax, linear shallow water](https://jejjohnson.github.io/gridax/swm-linear/) |
| 9.2 ★ | Drop a bump of water and spin it: adjustment, and the radius that decides who wins | warm eddy | adjustment, the deformation radius, what stays and what leaves | rework, [step 16](step16_geostrophic_adjustment.ipynb) |
| 9.3 ★ | Steep and swirling: potential vorticity, and what each scheme keeps | ocean jet | potential vorticity, schemes that keep energy or enstrophy | rework, [step 17](step17_shallow_water_2d.ipynb), [gridax, shallow water](https://jejjohnson.github.io/gridax/shallow-water/) |
| 9.4 | How El Niño travels: waves trapped at the equator | equatorial Pacific | Kelvin and Rossby waves, a changing sign of the turning | new |
| 9.5 | The Moon pulls on a bay: tides | tidal bay | tidal forcing, resonance in a bay, exact periods | new ⚒ |

(pib-ch10)=
### 10 · Quasi-geostrophy

**ELI5.** You want a film of a glacier, and a fly keeps buzzing through the picture. If you film fast enough to catch the fly, you need a million pictures to see the ice move. So you put up a net. In the sea, the fly is a fast wave on the surface and the glacier is an eddy. Take the fast waves out of the equation, and you can take long steps and watch the eddies drift for years.

**What it is.** The first notebook removes the fast waves by assuming that the turning and the pressure nearly balance. What is left is one field, potential vorticity, that the flow carries around, and one solve that gives the flow back. The second uses it to answer an old question: the wind blows all over the North Atlantic, so why is the Gulf Stream a narrow band on the west side?

**The essence.** One thing is carried and one thing is solved, and the whole flow follows.

**Objectives.** By the end of the chapter you can:

- say what balance is, and what it costs to assume it;
- write the model as one carry and one solve;
- predict how wide a western current is from friction and the turning.

**Symbols.** $\tau$ is the wind stress, in N m⁻², $\rho_0$ is the density of the water and $S$ is what the wind adds to $q$. $\delta_M$ is the width of a western current that sideways friction makes, and $\delta_S$ of one that drag makes, both in m.

**Key equations**

- Balance: $\mathbf{u} = (-\partial_y \psi, \partial_x \psi)$ with $\psi = g \eta / f$
- One carry: $\partial_t q + J(\psi, q) = S - r \zeta + \nu \nabla^2 \zeta$
- One solve: $\nabla^2 \psi - \psi / L_d^2 = q - \beta y$
- The slow drift to the west: long waves travel at $-\beta L_d^2$
- Far from the coast: $\beta H v = \mathrm{curl}(\tau) / \rho_0$, the wind decides how much water goes north or south
- How wide the return current is: $\delta_M = (\nu / \beta)^{1/3}$ and $\delta_S = r / \beta$

**Under the hood.** `sesmax_ocean.qg.BarotropicQG` carries $q$ with `gridax.arakawa_jacobian` and finds $\psi$ with one of the solvers of chapter 7.

**Derivations.** sesmax: [rotating flows](../guide/rotating_flows.md), [the ocean design](../design/sesmax_ocean.md).

**Where it breaks.** Write the carrying term in the obvious way, as four differences and two products. With no friction at all, the energy of a field of eddies grows by 2.6% in half a turn of an eddy, doubles in two and a half turns and is infinite before the fourth. The Arakawa form reads the same boxes, and keeps the energy to five digits for the ten turns that we ran.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 10.1 ★ | Leave the fast waves out: one equation, one solve, longer steps | ocean eddies | balance, carrying potential vorticity, the Arakawa Jacobian | rework, [spectraldiffx, quasi-geostrophy](https://jejjohnson.github.io/spectraldiffx/qg-model/), [gridax, one layer and a half](https://jejjohnson.github.io/gridax/qg-1p5-layer/) |
| 10.2 ★ | Why the Gulf Stream hugs the west | North Atlantic gyre | wind, the return flow, friction and the width of a current | rework, [step 18](step18_barotropic_qg.ipynb) |

(pib-ch11)=
### 11 · Layers

**ELI5.** A bottle with oil on top of water has two surfaces: one that you see and one inside. Tip it, and the inner one makes slow, tall waves. The sea is like that, with warm water on cold water. When the line between them is tilted, energy is stored in it, like in a hill of snow. An eddy is an avalanche: it lets the warm water slide over the cold, and takes the energy.

**What it is.** The first notebook stacks layers and finds a change of variables that turns them into separate seas, each with its own radius. The second tilts the layers and watches eddies grow, and then follows the energy from one size to another. The third lets the layers move freely. That brings back the fast surface wave and the parts that balance threw away, and a layer can thin to nothing.

**The essence.** Stacked seas are separate seas, if you look at the right mixtures of them.

**Objectives.** By the end of the chapter you can:

- find the vertical modes of a stack of layers, and their radii;
- say how small the boxes must be for eddies to grow;
- read an energy budget for every scale;
- say what is lost when layers are kept in balance.

**Symbols.** $N_\ell$ is the number of layers, $\ell$ counts them from the top, and $H_\ell$ is how thick layer $\ell$ is at rest. $g'_\ell$ is the reduced gravity between layer $\ell$ and the one above it, in m s⁻². $\boldsymbol{\psi}$ holds $\psi$ for all the layers at one place, $(N_\ell,)$, and $\mathbf{A}$ couples them, $(N_\ell, N_\ell)$, in m⁻². $\mathbf{M}$ turns layers into modes, $(N_\ell, N_\ell)$, and $\mu_m$ is the eigenvalue of mode $m$. $\sigma$ is how fast an eddy grows, in s⁻¹, $k$ is a wavenumber and $\hat{E}(k)$ is the energy at that wavenumber.

**Key equations**

- Layers pull on each other: $\mathbf{q} = \nabla^2 \boldsymbol{\psi} - \mathbf{A} \boldsymbol{\psi} + \beta y$, with $q_\ell$ in layer $\ell$
- Separate seas: $\mathbf{M} \mathbf{A} \mathbf{M}^{-1}$ is diagonal, and mode $m$ has the radius $L_m = \mu_m^{-1/2}$
- An eddy grows: $\vert \psi \vert \propto e^{\sigma t}$, fastest for waves about ten radii long in the case we measured
- The energy at one scale: $\partial_t \hat{E}(k) = \text{transfer}(k) + \text{conversion}(k) + \text{wind}(k) - \text{loss}(k)$

**Under the hood.** `StratificationProfile` and `ModalTransform` hold the layers and their modes, `BaroclinicQG` runs them, and `spectral_energy_budget` gives every term of the budget together with what is left over. `MultilayerShallowWater2D` is the model with free layers.

**Derivations.** sesmax: [the ocean design](../design/sesmax_ocean.md). gridax: [layers and 3-D](https://jejjohnson.github.io/gridax/multilayer-vs-3d/).

**Where it breaks.** Eddies that should grow 150 times grow only 26 times when the boxes are three radii wide, because the grid slows the growth to 66% of its true rate. With boxes two radii wide it is 81%, and with one radius 95%. Nothing in the run warns you: it looks like a calm sea.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 11.1 ★ | Stack the layers: vertical modes, one radius each | North Atlantic gyre | coupling matrix, modes, one radius per mode | new |
| 11.2 ★ | Where eddies get their energy: an unstable jet, and a budget for every scale | ocean jet | a tilted jet, growth rates, energy from scale to scale | new |
| 11.3 | Layers that move freely: the fast surface wave, what balance threw away, and layers that vanish | ocean jet | free layers, the surface wave, layers with no water | new ⚒ |

(pib-ch12)=
### 12 · The sphere

**ELI5.** Lines on a globe that run north all meet at the pole. So boxes between those lines are wide at the equator and thin as a needle at the top. A wave that crosses a wide box in six minutes crosses the thin one in three seconds. And the thinnest box on the whole planet sets the pace for everyone.

**What it is.** One notebook wraps the shallow-water model around a band of latitudes and lets a jet run around the planet until it buckles. It adds the curved terms, checks them with a flow that should never change, and shows why most models cut off the poles.

**The essence.** The equations stay the same, and the boxes are what changes.

**Objectives.** By the end of the chapter you can:

- write a gradient and a divergence on a globe;
- check a model on a globe with a steady flow;
- say what the poles do to the step.

**Symbols.** $R$ is the radius of the planet and $\Omega$ is how fast it turns, in s⁻¹. $\lambda$ is longitude and $\varphi$ is latitude.

**Key equations**

- The turning: $f = 2 \Omega \sin \varphi$
- The gradient: $\nabla \phi = \left( \frac{1}{R \cos \varphi} \partial_\lambda \phi, \frac{1}{R} \partial_\varphi \phi \right)$
- The divergence: $\nabla \cdot \mathbf{u} = \frac{1}{R \cos \varphi} \left( \partial_\lambda u + \partial_\varphi (v \cos \varphi) \right)$
- The step: $\Delta t \le R \cos \varphi \Delta \lambda / c$ for waves of speed $c$, at the latitude nearest the pole

**Under the hood.** `sesmax_ocean.spherical.SphericalSWM` runs on `gridax.SphericalCGrid2D`, between two latitudes that you choose.

**Derivations.** gridax: [the C-grid](https://jejjohnson.github.io/gridax/cgrid-discretization/). spectraldiffx: [spherical harmonics](https://jejjohnson.github.io/spectraldiffx/spherical/), for the other way.

**Where it breaks.** On a grid of one degree, a box is 111 km wide at the equator and 1 km wide next to the pole. For a wave of 300 m s⁻¹ the longest step falls from 371 s to 3.2 s, so most of the computer's time would go to a few boxes of polar sea.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 12.1 | A jet around the planet: shallow water on a band of latitudes | mid-latitude jet | metric terms, a steady test flow, a jet that buckles | new |

(pib-part-7)=
## Part VII · A model you can take apart

*How do you change one thing and nothing else?*

**What it is.** By now there are many pieces: operators, edges, solves, schemes. This part makes each one an object, so that you can swap it and compare two runs that differ in one thing.

**The essence.** A good experiment changes one piece, and a good model lets you.

**Objectives.** By the end of the part you can:

- write a model as a list of terms;
- feed it with data from outside.

(pib-ch13)=
### 13 · Small parts that add up

**ELI5.** A toy made of bricks can become anything, and a toy made of one piece can only be itself. If you want to know what the wheels do, you take off the wheels and keep everything else. So we build the sea out of bricks. There is one for waves, one for turning, one for rubbing and one for wind.

**What it is.** The first notebook writes a model with every piece of the anatomy as an object of its own, and then swaps one. The second brings in what comes from outside: wind, seasons and measured fields, read between the times at which we have them.

**The essence.** If the slope is a sum, the code should be a sum.

**Objectives.** By the end of the chapter you can:

- write a term, a state and a model;
- swap a scheme, an edge or a closure without touching the rest;
- feed a model from a record of weather;
- mark which parameters may be learned.

**Symbols.** $\mathbf{F}_k$ is the slope of term $k$, $(D_x,)$, and $a_k$ is a number in front of it. $\mathbf{c}_j$ is the record from outside at time $t_j$, $(D_c,)$. $\boldsymbol{\tau}$ is the wind stress, $(2,)$ at each place, and $\rho_0$ is the density of the water.

**Key equations**

- A model is a sum: $\mathbf{F}(t, \mathbf{x}) = \sum_k a_k \mathbf{F}_k(t, \mathbf{x})$, and a term left out is $a_k = 0$
- Wind on the top layer: $\mathbf{F}_\text{wind} = \boldsymbol{\tau}(t) / (\rho_0 H)$
- Between two records: $\mathbf{c}(t) = \mathbf{c}_j + \frac{t - t_j}{t_{j+1} - t_j} (\mathbf{c}_{j+1} - \mathbf{c}_j)$

**Under the hood.** `TermModel` takes a sum of terms, with `Params`, `State` and `PhysConsts` as its data. `InterpolatedForcing` and `SeasonalWindForcing` bring in the outside, and `frozen` hides a parameter from the gradient.

**Derivations.** sesmax: [the core design](../design/sesmax_core.md), [the param design](../design/sesmax_param.md).

**Where it breaks.** On a staggered grid, $u$ and $v$ sit on different walls. Use them in the turning term as if they sat together, and the slope is wrong by 14% for eddies 16 boxes wide, and by 29% for eddies 8 boxes wide. The usual check passes: after five days the energy is still exactly what it was. If the fields are `CField`s, gridax refuses to combine the two and says which one sits where.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 13.1 ★ | Write your own model: every part of the anatomy as an object, then swap one | lake | terms, states, parameters, swapping one piece | rework, [composable models](composable_models.ipynb), [gridax, operators](https://jejjohnson.github.io/gridax/pipekit-composition/) |
| 13.2 ★ | Wind, seasons and everything that comes from outside | North Atlantic gyre | wind stress, seasons, records read between their times | new |
(pib-part-8)=
## Part VIII · Can you trust it?

*Is the code right, is the run right, and will it last?*

**What it is.** A simulation always gives you a picture, and the picture always looks like the sea. This part is about not being fooled. It tests the code before the run, then the run itself, and then asks what ten years or 64 oceans can tell you that one run can't.

**The essence.** A wrong model looks just like a right one.

**Objectives.** By the end of the part you can:

- write tests that a broken model fails;
- notice a run that is too coarse for its own current;
- manage a long run, and say how sure its average is.

(pib-ch14)=
### 14 · Checks

**ELI5.** You bought a kitchen scale, and before you bake you want to know if it works. You put nothing on it and it should say zero. You put on the same apple twice and it should say the same thing twice. None of this proves that the scale is right, but a broken one is caught very quickly. A model has checks like that too: water in minus water out, a mirror image, a wall that nothing goes through.

**What it is.** The first notebook writes the checks and then plants bugs, to see which check catches which bug. The second looks at runs that pass by eye and are wrong. One has a western current that is too thin for its boxes, and one has an energy formula that forgets how deep the water is.

**The essence.** A check is only worth something if a wrong model fails it.

**Objectives.** By the end of the chapter you can:

- write a budget, a symmetry, a wall, an order and an adjoint test;
- say which bugs each of them can't see;
- compare the width of a current with the width of a box before you run.

**Symbols.** $M$ is the total of something that should be kept, such as water. $\mathcal{S}$ is a change that should not matter, such as moving everything one box to the east, $(D_x,)$ in and $(D_x,)$ out. $e_{\Delta x}$ is the error with boxes of width $\Delta x$, and $p$ is the order. $\mathbf{J} = \partial \Phi_{\Delta t} / \partial \mathbf{x}$ is the Jacobian of a step, $(D_x, D_x)$, and $\mathbf{a}$ and $\mathbf{b}$ are any two vectors, $(D_x,)$. $\delta_M$ is the width of a western current, as in chapter 10.

**Key equations**

- Budget: $M(t) - M(0) = \int_0^t (\text{in} - \text{out}) \mathrm{d}t'$, to the last digits
- Symmetry: $\mathbf{F}(\mathcal{S} \mathbf{x}) = \mathcal{S} \mathbf{F}(\mathbf{x})$
- Order: $p = \log_2 (e_{\Delta x} / e_{\Delta x / 2})$
- Adjoint: $\mathbf{a}^\top (\mathbf{J} \mathbf{b}) = (\mathbf{J}^\top \mathbf{a})^\top \mathbf{b}$
- Is the current resolved? $\Delta x < \delta_M = (\nu / \beta)^{1/3}$, with a few boxes to spare
- The energy of shallow water: $E = \sum_{i,j} A_{i,j} \left( \frac{1}{2} h \Vert \mathbf{u} \Vert^2 + \frac{1}{2} g \eta^2 \right)$, and the $h$ in the first term matters

**Under the hood.** `sesmax_testing.checks` has `conservation`, `translation`, `boundary`, `convergence` and `adjoint`, and `check_all` runs the ones that fit a model. `sesmax_ocean.resolution.check_munk_width` compares the current with the boxes.

**Derivations.** sesmax: [the testing design](../design/sesmax_testing.md).

**Where it breaks.** Give a gyre a western current that should be 40 km wide, and boxes of 125 km. It runs for three years without a complaint. The swirl then carries 41% more water than with boxes of 31 km, and the current on its west side is a third too slow.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 14.1 ★ | Catch the bug before the run: budgets, symmetry, walls, order, adjoints | lake | planted bugs, five checks, what each one misses | new |
| 14.2 ★ | Looks right, is wrong: a current too thin for the grid, and an energy that won't add up | North Atlantic gyre | a current against a box, a wrong energy, runs that pass by eye | new |

(pib-ch15)=
### 15 · Long runs

**ELI5.** You want to know how warm a normal summer is. One summer won't tell you, so you need many. You can wait ten years, or you can look at ten places at once. Either way some things go wrong on the way: the power fails, a thermometer breaks. If you quietly drop the broken ones, be careful. Maybe they broke because it was hot.

**What it is.** The first notebook runs ten years in chunks: it watches the run, stops it when something is wrong, and picks it up again from a file. The second starts a run from a file, in a basin with a real coast and a real seabed. The third runs 64 oceans at once from random starts that respect the coast, counts the survivors, and looks at what their average hides. The fourth asks why it is slow, and cuts the sea into pieces for several devices.

**The essence.** An average is only as good as the runs that were left out of it.

**Objectives.** By the end of the chapter you can:

- run for years, and stop and restart without a jump;
- write a run down so that someone else can repeat it;
- put an error bar on a long average;
- say what a missing member does to an ensemble.

**Symbols.** $o(t)$ is a number that you watch, such as the energy, $\bar{o}$ is its average over a run that ends at $t_\text{end}$, and $\sigma_o$ is how much it wanders. $\tau_o$ is how long it remembers itself, in s. $M$ is the number of members, $\mathbf{x}^{(m)}$ is the state of member $m$, $(D_x,)$, and $\mathbf{K}$ is the covariance of the random starts, $(D_x, D_x)$.

**Key equations**

- A long average: $\bar{o} = \frac{1}{t_\text{end}} \int_0^{t_\text{end}} o(t) \mathrm{d}t$, with a standard error of about $\sigma_o (2 \tau_o / t_\text{end})^{1/2}$
- Many oceans: $\bar{o} = \frac{1}{M} \sum_m o^{(m)}$, with a standard error of $\sigma_o / M^{1/2}$
- Random starts: $\mathbf{x}^{(m)}_0 \sim \mathcal{N}(\bar{\mathbf{x}}_0, \mathbf{K})$, where $\mathbf{K}$ comes from a solve that stops at the coast
- In pieces: each device has its own boxes and a ring of its neighbours' boxes, as wide as the stencil reads

**Under the hood.** `run_chunks` in sesmax runs and asks its monitors after every chunk, `restart` carries on from a saved state, and `survival_fraction` counts the members that reach the end. pipekit runs the loop and says when each thing is due.

**Derivations.** sesmax: [the design of the run](../design/sesmax_experiment_run.md), [scaling](../design/sesmax_scaling.md). gridax: [performance](https://jejjohnson.github.io/gridax/performance/), [random fields that know the coast](https://jejjohnson.github.io/gridax/spde-prior/).

**Where it breaks.** Run 64 oceans, some lively and some calm, with a step that is a little too long. 51 of them reach the end. Their average energy is 39% below the true one, because the 13 that were lost were the lively ones.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 15.1 ★ | Ten years in chunks: watch it, stop it, pick it up again | North Atlantic gyre | chunks, monitors, checkpoints, a restart without a jump | new |
| 15.2 | A run from a file, and a basin with a real coast and seabed | Mediterranean | a run as a file, a real coast, a real seabed | new ⚒ |
| 15.3 | Sixty-four oceans at once: random starts that know the coast, who survives, what the average hides | ocean eddies | random fields that stop at the coast, survivors, averages | rework, [gridax, random fields](https://jejjohnson.github.io/gridax/spde-prior/) |
| 15.4 | Why is it slow? Stencils, their gradients, and cutting the sea into pieces | ocean eddies | memory traffic, the cost of a gradient, edges sent between devices | new ⚒ |

(pib-part-9)=
## Part IX · What the model leaves out

*What stands in for the rest?*

**What it is.** Every box hides something smaller than itself, and every set of equations hides something that nobody wrote down. This part says exactly what is missing, puts formulas in its place, and then learns one from data. It keeps two kinds of missing things apart, because only one of them goes away when you buy a bigger computer.

**The essence.** First write down the term that is missing, and then argue about what to put there.

**Objectives.** By the end of the part you can:

- compute the exact term that a coarse model lacks;
- tell a coarse grid from wrong physics;
- judge a closure by the run it makes.

(pib-ch16)=
### 16 · Many scales

**ELI5.** Look at a photo of a crowd from far away. You see the crowd moving, but no faces. Most of the time you don't need the faces. But sometimes one person trips and the whole crowd stops, and from far away it looks like magic. A coarse model is the photo from far away. It needs somebody to tell it what the people it can't see are doing.

**What it is.** A model keeps some of the world and drops the rest, and there are three ways to choose what to keep. The first notebook drops what is small: it averages a fine sea over blocks of boxes and computes the missing term exactly. The second drops what is fast, and compares leaving it out, averaging it, and letting it shake the slow part. The third keeps a few patterns in place of a million boxes, and looks at what they can't say.

**The essence.** Averaging and stepping don't swap places, and the difference has a name.

**Objectives.** By the end of the chapter you can:

- compute the missing term from a fine run;
- say how much of it depends on what you kept;
- decide whether to drop, average or imitate a fast process;
- build a model from a few patterns, and test it outside its data.

**Symbols.** $\mathcal{R}$ takes the full state to what is kept, $(D_x,)$ in and $(\bar{D},)$ out, and $\bar{\mathbf{x}} = \mathcal{R}(\mathbf{x})$ is what is kept. $\mathbf{F}_c$ is the slope of the coarse model and $\mathbf{m}$ is the missing term, both $(\bar{D},)$. $T$ is the temperature of the sea, $\tau_T$ is how long it remembers, and $\xi(t)$ is fast, random weather with strength $\sigma_\xi$. $\mathbf{V}$ holds $K$ patterns, $(D_x, K)$ with orthonormal columns, and $\mathbf{a}(t)$ says how much of each there is, $(K,)$.

**Key equations**

- What is missing, exactly: $\mathbf{m}(\mathbf{x}) = \mathcal{R} \mathbf{F}(\mathbf{x}) - \mathbf{F}_c(\mathcal{R} \mathbf{x})$
- With it, the coarse model is right: $\frac{\mathrm{d} \bar{\mathbf{x}}}{\mathrm{d} t} = \mathbf{F}_c(\bar{\mathbf{x}}) + \mathbf{m}(\mathbf{x})$
- But it needs the full state, so something has to stand in: $\mathbf{m}(\mathbf{x}) \approx \mathbf{P}(\bar{\mathbf{x}}; \boldsymbol{\theta}) + \text{memory} + \text{noise}$
- A slow sea under fast weather: $\mathrm{d}T / \mathrm{d}t = -T / \tau_T + \sigma_\xi \xi(t)$
- A few patterns: $\mathbf{x} \approx \mathbf{V} \mathbf{a}$ and $\mathrm{d}\mathbf{a} / \mathrm{d}t = \mathbf{V}^\top \mathbf{F}(\mathbf{V} \mathbf{a})$

**Under the hood.** `sesmax_param.residual` is the first equation: it takes a fine model, a coarse model and the map between them. `Accumulated` carries an average along with the run.

**Derivations.** sesmax: [the multiscale design](../design/sesmax_multiscale.md).

**Where it breaks.** Average a turbulent sea over blocks of 8 by 8 boxes. The blocks still hold 96% of the energy of the motion, so the picture looks complete. But the missing term is 88% as large as the slope that the blocks should have.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 16.1 ★ | Keep, drop, stand in: the exact term a coarse sea is missing | ocean eddies | averaging over blocks, the exact missing term, what a coarse sea still holds | new |
| 16.2 ★ | Two clocks: drop the fast part, average it, or let it shake the slow one | weather over the sea | separate clocks, averaging, noise in place of weather | new |
| 16.3 | A few patterns instead of a million boxes: reduced models, and what they lose | ocean eddies | patterns from data, projection, drift outside the data | new |

(pib-ch17)=
### 17 · Stand-ins

**ELI5.** When you stir milk into tea, you don't follow every little thread. You say "it mixes", and that is good enough. A model says the same about swirls that are smaller than its boxes. But "it mixes" must not make new milk, or slow down the spoon. And if the tea is cold because someone opened a window, no amount of stirring will explain it.

**What it is.** The first notebook tries friction laws for the swirls that are too small for the grid, and writes down what such a law must never do. The second looks at the other kind of gap, where the equations themselves lack something. It tells the two apart by making the grid finer. The third adds the eddies of a layered sea, which slide warm water over cold and release energy while they do it.

**The essence.** A closure may move things about, and it must not create them.

**Objectives.** By the end of the chapter you can:

- choose a friction law by what it takes from the large eddies;
- check that a closure keeps momentum and only removes energy;
- tell a coarse grid from missing physics with three runs;
- say what eddies do to layers.

**Symbols.** $\mathbf{S}$ is the strain, how fast the current stretches the water, $(2, 2)$ at each place, and $\Vert \mathbf{S} \Vert$ is its size, in s⁻¹. $C_s$ is a number near 0.1 to 0.2, and $\nu_p$ is friction of order $2 p$, in m$^{2p}$ s⁻¹. $\boldsymbol{\mathcal{T}}$ is the stress of a closure, $(2, 2)$ at each place and divided by density, with $\boldsymbol{\mathcal{T}} = 2 \nu_s \mathbf{S}$ for a simple friction law. $\kappa_h$ is how fast eddies smooth the thickness of a layer, in m² s⁻¹. $e(\Delta x)$ is the error against what was observed, with boxes of width $\Delta x$.

**Key equations**

- Friction of higher order: $\partial_t \zeta = \dots + (-1)^{p+1} \nu_p \nabla^{2p} \zeta$, which spares the large eddies more as $p$ grows
- Friction that follows the flow: $\nu_s = (C_s \Delta x)^2 \Vert \mathbf{S} \Vert$
- It moves momentum and makes none: $\mathbf{P} = \nabla \cdot \boldsymbol{\mathcal{T}}$, so the sum over a sea without walls is zero, and beside a wall it is what the wall takes
- It only takes energy: $\sum_{i,j} A_{i,j} \boldsymbol{\mathcal{T}} : \mathbf{S} \ge 0$ for a friction law
- Which gap is it? $e(\Delta x) \to 0$ when the boxes shrink if the grid was to blame, and $e(\Delta x) \to e_0 > 0$ if physics is missing
- Eddies and layers: $\partial_t h = \dots + \nabla \cdot (\kappa_h \nabla h)$ inside each layer, which flattens the line between warm and cold

**Under the hood.** `HarmonicDiffusion`, `BiharmonicDiffusion`, `Hyperviscosity`, `Smagorinsky` and `QuadraticDrag` are terms in `sesmax_param`, so each one can be added to a model and taken out again. `ModelError` stands for what is missing and has no formula.

**Derivations.** sesmax: [the param design](../design/sesmax_param.md), [the multiscale design](../design/sesmax_multiscale.md).

**Where it breaks.** Let the same eddies decay on 256 by 256 boxes, and on 64 by 64 with friction in place of what is missing. The fine run keeps 89% of its energy. Ordinary friction, strong enough to remove a thread as thin as a box some thirty times faster than an eddy turns, keeps 27%: it has killed the large eddies too. Fourth-order friction of the same strength at the size of a box keeps 87%.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 17.1 ★ | Too small for the grid: friction laws, and what they must never create | ocean eddies | eddy viscosity, higher orders, momentum and energy rules | new |
| 17.2 ★ | Not in the equations at all: missing physics, and how to tell it from a coarse grid | North Atlantic gyre | error against box size, model error, a bias that stays | new |
| 17.3 | Eddies slide along the layers, and spend energy doing it | ocean jet | flattening layers, the energy it releases, when to switch it off | new ⚒ |

(pib-ch18)=
### 18 · Learn it

**ELI5.** You have a toy boat and a film of it crossing a pond, and you want to know how sticky the water is. You guess, you float a pretend boat, and you compare. A computer can do better: it can say which way to change the guess. That works while the film is short. After a long time a tiny change sends the boat somewhere else entirely, and the advice is worthless.

**What it is.** The first notebook finds a drag from a flow, with the gradient of the whole run, and measures how far back that gradient can be trusted. The second learns the missing term of chapter 16 with a small network. Then it lets the model run with it, and races it against the fine model and against the formulas of chapter 17. The third gives up on matching the weather and matches the climate: averages, variances and spectra.

**The essence.** Learn inside the model, because that is where the closure has to live.

**Objectives.** By the end of the chapter you can:

- fit a parameter through a model run;
- say how long the window may be;
- train a closure through several steps, and not only one;
- judge a closure by statistics once the weather can't be matched.

**Symbols.** $\mathbf{y}_n$ is what was observed, or the fine run seen by the coarse grid, at step $n$, $(D_y,)$, and $\mathcal{H}$ is what the observer would see of a state, $(D_x,)$ in and $(D_y,)$ out. $N_w$ is the number of steps in the window. $\boldsymbol{\lambda}_n$ is how much the cost cares about the state at step $n$, $(D_x,)$. $\bar{\mathbf{o}}$ holds $D_o$ averages of a long run, $(D_o,)$, $\bar{\mathbf{o}}_\text{obs}$ holds the observed ones, and $\boldsymbol{\Gamma}$ is the covariance of their errors, $(D_o, D_o)$.

**Key equations**

- Match the path: $\mathcal{J}(\boldsymbol{\theta}) = \frac{1}{N_w} \sum_{n=1}^{N_w} \Vert \mathcal{H}(\mathbf{x}_n(\boldsymbol{\theta})) - \mathbf{y}_n \Vert^2$
- Backwards through the run: $\boldsymbol{\lambda}_{n} = \left( \frac{\partial \mathbf{x}_{n+1}}{\partial \mathbf{x}_n} \right)^\top \boldsymbol{\lambda}_{n+1} + \frac{\partial \mathcal{J}}{\partial \mathbf{x}_n}$, and it grows as fast as two nearby runs drift apart
- Learn the gap: $\mathbf{P}(\bar{\mathbf{x}}; \boldsymbol{\theta}) \approx \mathbf{m}(\mathbf{x})$, first on single slopes and then over $N_w$ steps
- Match the climate: $\mathcal{J}(\boldsymbol{\theta}) = \frac{1}{2} (\bar{\mathbf{o}}(\boldsymbol{\theta}) - \bar{\mathbf{o}}_\text{obs})^\top \boldsymbol{\Gamma}^{-1} (\bar{\mathbf{o}}(\boldsymbol{\theta}) - \bar{\mathbf{o}}_\text{obs})$

**Under the hood.** `rollout` and `rollout_loss` run the model inside a gradient, `trainable_mask` says which numbers may move, and `NeuralTendency` and `LearnedViscosity` are closures with a network inside. `sesmax_testing.horizon` measures how long the window may be. What to do with real observations is taught in [Correct the forecast](https://jejjohnson.github.io/vardax/notebooks/tutorials/).

**Derivations.** sesmax: [choosing a window](../guide/choosing_a_window.md), [the param design](../design/sesmax_param.md), [the multiscale design](../design/sesmax_multiscale.md).

**Where it breaks.** Ask how the spin at one place depends on the drag. After about four turns of an eddy the gradient agrees with a real change of 10% in the drag to within a tenth. After about six turns the gradient says 26 and the real change says 9. The gradient is correct, to four digits: it answers a question about a change so small that nobody cares about it.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 18.1 ★ | Which drag made this flow? Gradients through a model, and how far back they hold | ocean eddies | a gradient through a run, Taylor test, the horizon | rework, [choosing a window](../guide/choosing_a_window.md) |
| 18.2 ★ | Learn the missing term, let it run, and race it against the fine model | ocean eddies | training on slopes and on runs, stability, a race | new |
| 18.3 | Match the climate, not the weather | ocean eddies | averages as data, an ensemble in place of a gradient | new ⚒ |

(pib-part-10)=
## Part X · The rest of the planet

*What else is a sum of terms?*

**What it is.** Nothing in this series was really about water. A state, a slope, a start, an edge and a step describe the air, the ice and the balance of sunlight as well. This part uses the same anatomy for them, and then joins two models together.

**The essence.** New physics is a new list of terms.

**Objectives.** By the end of the part you can:

- write a model of something that isn't the sea;
- join two models without losing heat between them.

(pib-ch19)=
### 19 · Air, ice and sea

**ELI5.** The Earth is warmed by the Sun, and it glows the heat away again. Ice is white and sends sunlight back. So if it gets cold there is more ice, and with more ice it gets colder still. That can run away, until everything is white. And then it is not enough to turn the Sun back up to where it was. You have to turn it up much further before the ice lets go.

**What it is.** The first notebook is a whole planet in one equation, and finds that the same Sun allows two climates. The second builds a two-layer atmosphere, where the Sun keeps tilting the layers and storms keep flattening them. The third puts a slab of sea, a skin of ice and the air above into one model, and checks that the heat that leaves one arrives in the other.

**The essence.** Whatever one part loses, another part must gain, at the same moment and in the same amount.

**Objectives.** By the end of the chapter you can:

- find the steady states of a climate, and say which ones last;
- drive a jet with heating and watch storms grow on it;
- grow ice from a balance of heat;
- couple two models and close the budget of both.

**Symbols.** $T$ is a temperature, in K, and $C$ is how much heat it takes to warm one square metre by one degree, in J m⁻² K⁻¹. $Q_\odot$ is the sunlight that arrives, in W m⁻², $\alpha(T)$ is the share that is sent back, $\sigma$ is the Stefan–Boltzmann constant and $\epsilon_a$ is a number below 1 for the air's blanket. $\psi_\text{eq}$ is the tilt that the heating asks for, and $\tau_\text{rad}$ is how long it takes, in s. $h_i$ is the thickness of the ice, $\rho_i$ its density, $\ell_i$ the heat it takes to melt a kilogram of it and $k_i$ how well it conducts; $T_f$ is the temperature at which the sea freezes and $T_s$ the temperature on top of the ice. $Q_{ab}$ is the heat that goes from part $a$ to part $b$, in W m⁻².

**Key equations**

- A planet: $C \frac{\mathrm{d}T}{\mathrm{d}t} = \frac{Q_\odot}{4} (1 - \alpha(T)) - \epsilon_a \sigma T^4$
- Two layers with heating: $\partial_t q_\ell + J(\psi_\ell, q_\ell) = \pm \frac{(\psi_1 - \psi_2) - \psi_\text{eq}}{2 \tau_\text{rad} L_d^2} - [\ell = 2] r \zeta_2$, with plus in the upper layer and drag in the lower one only
- Ice that grows: $\rho_i \ell_i \frac{\mathrm{d} h_i}{\mathrm{d} t} = k_i \frac{T_f - T_s}{h_i}$, so it grows like $t^{1/2}$
- A fair trade: $Q_{ab} = -Q_{ba}$ over every exchange, and not only on average

**Under the hood.** The planet is a few lines of JAX with `sesmax_core.Model` around them. The two-layer atmosphere starts from `BaroclinicQG`, and the ice and the coupling wait for the code in [the list at the end](#pib-build-list).

**Derivations.** sesmax: [the atmosphere design](../design/sesmax_atmos.md), [the ice design](../design/sesmax_ice.md).

**Where it breaks.** Take one planet under one Sun, and start it at 260 K or at 255 K. The first ends at 287.8 K and the second at 247.1 K, with no mistake in either run. If you dim the Sun slowly, the warm planet holds on at 81% of today's sunlight and freezes at 80%. To thaw it again takes somewhere between 105% and 110%.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 19.1 | A planet's temperature in one equation, and how it freezes over | energy balance | ice and sunlight, two climates, no easy way back | new |
| 19.2 | Storms on a jet: a two-layer atmosphere | mid-latitude jet | heating that tilts, storms that flatten, storm tracks | new ⚒ |
| 19.3 | A slab of sea, a skin of ice, the air above: coupling that loses nothing | polar sea | ice growth, heat through a skin, fair exchange | new ⚒ |

(pib-part-11)=
## Part XI · Put it to work

*Does it hold up on a real problem?*

**What it is.** Three larger problems, one notebook each: the sea, the air and the coast. Each one needs a grid, a scheme, a solve or a gradient that was earned in an earlier part, and each one ends with a check that could fail.

**The essence.** A run is finished when you can say why you believe it.

**Objectives.** By the end of the part you can:

- plan a simulation, from the question to the size of a box;
- defend it, with checks and with numbers.

(pib-ch20)=
### 20 · Ocean

**ELI5.** You start with a flat, sleeping sea in a box and switch on the wind. After a few weeks the water is moving, and after a few months there is a strong, narrow stream along one side. When do you take the photograph? Too early, and you have a picture of a sea that is still waking up.

**What it is.** The chapter builds a Gulf Stream from nothing. It chooses the layers, the boxes, the friction and the step from a few numbers, and says which check each choice has to pass. Then it runs, waits until the sea has settled, and measures the width of the stream, how much water it carries and how lively its eddies are.

**The essence.** Every number in the setup has a reason, and you can say it out loud.

**Objectives.** By the end of the chapter you can:

- choose a resolution from the widths and radii that have to fit;
- tell when a run has settled;
- write one page that defends the result.

**Symbols.** $L_1$ is the first deformation radius of the layers and $\delta_M$ is the width of the western current, both in m. $E_\ell$ is the energy of the motion in layer $\ell$. $\Psi$ is how much water the swirl carries, in m³ s⁻¹, and $H_\ell$ is the thickness of layer $\ell$.

**Key equations**

- Fit the boxes: $\Delta x < \min(\delta_M, L_1)$, with a few boxes to spare
- Fit the step: the smallest limit from chapter 3
- Settled: $\vert \mathrm{d} E_\ell / \mathrm{d} t \vert$ is small in every layer, and not only in the top one
- The transport: $\Psi = \sum_\ell H_\ell (\max \psi_\ell - \min \psi_\ell)$ for one swirl that fills the basin

**Under the hood.** `BaroclinicQG` with wind and drag, `run_chunks` with `SteadyStateMonitor`, the checks of chapter 14 and the energy budget of chapter 11.

**Derivations.** sesmax: [the ocean design](../design/sesmax_ocean.md), [the design of the run](../design/sesmax_experiment_run.md).

**Where it breaks.** Start a coarse three-layer basin from rest and look after three months. The top layer has only 42% of the energy that it will settle at, and the bottom layer has 35% too much. One layer is still speeding up while another is slowing down, so a total over the layers hides part of it, and the basin needs about two and a half years.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 20.1 | A Gulf Stream from scratch: from an empty grid to a run you would defend | North Atlantic gyre | resolution from widths and radii, spin-up, a defended result | new |

(pib-ch21)=
### 21 · Atmosphere

**ELI5.** A volcano throws ash into the sky, and a strong wind high up carries it away. Planes must not fly through it, so someone has to say where it will be tomorrow, and how thick. The wind bends and folds the cloud into a thin ribbon. And the map is not flat: the strips of the world get shorter towards the north, so the same ash is squeezed into less space.

**What it is.** The chapter lets a jet buckle around a planet and throws ash into it. It carries the ash with the schemes of chapter 6 on the grid of chapter 12, and asks where the ash is thicker than a limit. Then it does the same with many slightly different winds, so that the answer is a chance and not a line on a map.

**The essence.** The total must be right before the map means anything.

**Objectives.** By the end of the chapter you can:

- carry something on a globe without losing any;
- choose a scheme that keeps a thin ribbon thin;
- turn many runs into the chance of passing a limit.

**Symbols.** $\phi$ is the ash above each square metre, in kg m⁻², $\phi_\text{max}$ is the limit for a plane, and $\phi^{(m)}$ is what member $m$ of $M$ says. A square bracket around a statement is 1 when it is true and 0 when it is not. $R$ is the radius of the planet, $\lambda$ is longitude and $\varphi$ is latitude.

**Key equations**

- Carrying on a globe: $\partial_t \phi + \frac{1}{R \cos \varphi} \left( \partial_\lambda (u \phi) + \partial_\varphi (v \phi \cos \varphi) \right) = 0$
- All the ash: $\int \phi R^2 \cos \varphi \mathrm{d}\lambda \mathrm{d}\varphi$ stays the same
- The chance of too much: $\frac{1}{M} \sum_m [\phi^{(m)} > \phi_\text{max}]$

**Under the hood.** `SphericalSWM` makes the wind, and `gridax.advect` on `SphericalCGrid2D` carries the ash with a limiter or WENO.

**Derivations.** gridax: [advection](https://jejjohnson.github.io/gridax/advection/), [the C-grid](https://jejjohnson.github.io/gridax/cgrid-discretization/).

**Where it breaks.** Blow a cloud from 35° to 65° north, and forget that the strips get shorter. The cloud arrives in the right place. But 48% of the ash has vanished, and the thickest part reads 0.92 where the truth is 1.78, so a plane would be sent through it.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 21.1 | Ash over a continent: where a jet takes an eruption | ash cloud, mid-latitude jet | carrying on a globe, a thin ribbon, the chance of passing a limit | new |

(pib-ch22)=
### 22 · Coast

**ELI5.** The sea floor jumps, far from land, and a wave sets off. At the harbour there is one question: how high will the water be? You can throw a pretend stone at one place in the ocean, see what reaches the harbour, and then do it again for every other place. Or you can ask the harbour, once: which places would you have felt the most?

**What it is.** The chapter runs a tsunami from a source to a harbour, over a seabed that rises. It finds how small the boxes must be for the height to be right. Then it goes backwards: one run through the gradient says how much every place in the ocean would raise the water at the harbour, and a few gauges are enough to find the source.

**The essence.** One backward run answers the question for every possible source.

**Objectives.** By the end of the chapter you can:

- say how small the boxes must be for a height, and not only for a time;
- compute the sensitivity of one harbour to a whole ocean;
- find a source from a few gauges, and say what they can't see.

**Symbols.** $\eta_0$ is the height of the surface just after the sea floor moved, $(N_y, N_x)$, and $\eta_\text{h}(t)$ is the height at the harbour. $y_{k,n}$ is the reading of gauge $k$ at step $n$, $\sigma$ is its noise and $\eta_{k,n}$ is what the model says there. $\mathcal{J}_0$ is a penalty on sources that are too large or too rough.

**Key equations**

- As it comes ashore the wave grows: height $\propto H^{-1/4}$ over a slow slope, while its speed falls like $H^{1/2}$
- The height that matters: $\mathcal{J}_\text{h} = \max_t \eta_\text{h}(t)$
- Every source at once: $\partial \mathcal{J}_\text{h} / \partial \eta_0$, $(N_y, N_x)$, from one backward run
- Find the source: $\mathcal{J}(\eta_0) = \frac{1}{2} \sum_{k,n} (\eta_{k,n} - y_{k,n})^2 / \sigma^2 + \mathcal{J}_0(\eta_0)$

**Under the hood.** The shallow water of chapter 9 with a seabed written by hand, a checkpointed gradient from diffrax, and a solver from [the optimisation series](https://jejjohnson.github.io/argminax/tutorials/).

**Derivations.** sesmax: [rotating flows](../guide/rotating_flows.md). How to weigh the gauges against the penalty is taught in [Correct the forecast](https://jejjohnson.github.io/vardax/notebooks/tutorials/).

**Where it breaks.** A source 25 km wide sends 2.23 m of water to the harbour when the boxes are 250 m. With boxes of 1 km the model says 1.80 m, with 4 km 0.81 m, and with 8 km 0.50 m. A coarse model doesn't fail here, it reassures.

| # | Tutorial | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- |
| 22.1 | How high at the harbour? A tsunami, and the gradient that finds its source | tsunami | height against box size, one backward run, gauges | new |

(pib-left-out)=
## What this page leaves out

These subjects touch simulation and are taught elsewhere, on purpose.

- **Taught in the [integration series](https://jejjohnson.github.io/integrix/tutorials/):** the time-stepping schemes themselves, stiff problems, and how a gradient through a long run saves memory.
- **Taught in the [linear-algebra series](https://jejjohnson.github.io/gaussx/tutorials/):** how conjugate gradients and multigrid work inside.
- **Taught in the [data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/):** fitting a model to observations, with a window or with an ensemble.
- **Taught in the [optimisation series](https://jejjohnson.github.io/argminax/tutorials/):** the solvers behind every fit.
- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** priors on fields.
- **Not planned:** a full three-dimensional ocean or atmosphere, clouds and radiation, breaking waves, and meshes made of triangles.

(pib-build-list)=
## What has to be built first

Nine notebooks carry a ⚒, and none of them is on the core path.

| For | What is missing | Issue |
| --- | --- | --- |
| 8.4 | a correct slope in latitude, solvers that compile, and the operators for a model | [spectraldiffx#97](https://github.com/jejjohnson/spectraldiffx/issues/97), [spectraldiffx#98](https://github.com/jejjohnson/spectraldiffx/issues/98), [spectraldiffx#101](https://github.com/jejjohnson/spectraldiffx/issues/101) |
| 8.4 | the spectral shallow-water model on a sphere, and its transport tests | [sesmax#216](https://github.com/jejjohnson/sesmax/issues/216), [sesmax#453](https://github.com/jejjohnson/sesmax/issues/453) |
| 9.5 | the astronomical tide in the shallow-water models | [sesmax#462](https://github.com/jejjohnson/sesmax/issues/462), [geophysix#99](https://github.com/jejjohnson/geophysix/issues/99) |
| 11.3 | a pressure that feels the layers above, steps past the surface wave, and layers that vanish | [sesmax#442](https://github.com/jejjohnson/sesmax/issues/442), [sesmax#444](https://github.com/jejjohnson/sesmax/issues/444), [sesmax#448](https://github.com/jejjohnson/sesmax/issues/448) |
| 15.2 | real basins from a file, and a seabed under the models | [sesmax#115](https://github.com/jejjohnson/sesmax/issues/115), [sesmax#225](https://github.com/jejjohnson/sesmax/issues/225), [sesmax#226](https://github.com/jejjohnson/sesmax/issues/226), [sesmax#227](https://github.com/jejjohnson/sesmax/issues/227), [sesmax#465](https://github.com/jejjohnson/sesmax/issues/465) |
| 15.4 | a sea cut into pieces that exchange their edges | [sesmax#288](https://github.com/jejjohnson/sesmax/issues/288), [gridax#608](https://github.com/jejjohnson/gridax/issues/608), [gridax#609](https://github.com/jejjohnson/gridax/issues/609) |
| 17.3 | eddies that flatten layers, with the energy they release | [sesmax#445](https://github.com/jejjohnson/sesmax/issues/445), [sesmax#446](https://github.com/jejjohnson/sesmax/issues/446), [sesmax#447](https://github.com/jejjohnson/sesmax/issues/447), [gridax#84](https://github.com/jejjohnson/gridax/issues/84) |
| 18.3 | observations that are averages, and a fit to them | [sesmax#292](https://github.com/jejjohnson/sesmax/issues/292), [sesmax#293](https://github.com/jejjohnson/sesmax/issues/293) |
| 19.2 | heating, drag and a scenario for a two-layer atmosphere | [sesmax#303](https://github.com/jejjohnson/sesmax/issues/303), [sesmax#304](https://github.com/jejjohnson/sesmax/issues/304) |
| 19.3 | a slab of ice, and a coupling that conserves | [sesmax#311](https://github.com/jejjohnson/sesmax/issues/311), [sesmax#232](https://github.com/jejjohnson/sesmax/issues/232), [sesmax#450](https://github.com/jejjohnson/sesmax/issues/450) |

The tsunami notebooks, 9.1 and 22.1, also need a seabed, and they write it by hand. Everything else on the page can be written with the code we have.

(pib-written)=
## Where the written pages go

The guides and the design pages stay where they are, because they hold the derivations. The series takes over the notebooks below, and those of gridax and spectraldiffx that show the same idea.

| Written page | Goes into |
| --- | --- |
| [The C-grid and boundary conditions](cgrid_and_boundaries.ipynb) | 2.2, 4.2 |
| Steps to Navier–Stokes [1](step01_linear_convection_1d.ipynb), [3](step03_diffusion_1d.ipynb) | 3.1 |
| Steps [2](step02_nonlinear_convection_1d.ipynb), [5](step05_linear_convection_2d.ipynb), [6](step06_nonlinear_convection_2d.ipynb), [7](step07_diffusion_2d.ipynb) | 6.1, 6.2, 6.4 |
| Steps [4](step04_burgers_1d.ipynb), [8](step08_burgers_2d.ipynb) | 1.2 |
| Steps [9](step09_laplace_2d.ipynb), [10](step10_poisson_2d.ipynb), [11](step11_helmholtz_2d.ipynb) | 7.1, 7.2 |
| Steps [12](step12_cavity_flow.ipynb), [13](step13_channel_flow.ipynb), [pressure Poisson](pressure_poisson.ipynb), [uneven walls](inhomogeneous_bcs_tutorial.ipynb) | 7.5 |
| [Inversion methods](inversion_methods.ipynb), [streamfunction](streamfunction_inversion.ipynb), [screening](helmholtz_screening.ipynb) | 7.1, 7.2, 7.4 |
| Steps [14](step14_gravity_waves_1d.ipynb), [15](step15_shallow_water_1d.ipynb), [16](step16_geostrophic_adjustment.ipynb), [17](step17_shallow_water_2d.ipynb) | 9.1, 9.2, 9.3 |
| Step [18](step18_barotropic_qg.ipynb) | 10.2 |
| [Composable models](composable_models.ipynb) | 1.2, 13.1 |
| gridax: [advection in 1-D](https://jejjohnson.github.io/gridax/advection-1d-schemes/), [rotation](https://jejjohnson.github.io/gridax/advection-2d-rotation/), [with a coast](https://jejjohnson.github.io/gridax/advection-2d-masked/), [masks](https://jejjohnson.github.io/gridax/demo-masks/) | 4.3, 6.1, 6.2, 6.3 |
| gridax: [linear](https://jejjohnson.github.io/gridax/swm-linear/) and [full shallow water](https://jejjohnson.github.io/gridax/shallow-water/), [one layer and a half](https://jejjohnson.github.io/gridax/qg-1p5-layer/), [operators](https://jejjohnson.github.io/gridax/pipekit-composition/), [random fields](https://jejjohnson.github.io/gridax/spde-prior/) | 9.1, 9.3, 10.1, 13.1, 15.3 |
| spectraldiffx: [solitons](https://jejjohnson.github.io/spectraldiffx/kdv/), [products](https://jejjohnson.github.io/spectraldiffx/pseudospectral-part2/), [turbulence](https://jejjohnson.github.io/spectraldiffx/navier-stokes-2d/), [quasi-geostrophy](https://jejjohnson.github.io/spectraldiffx/qg-model/), [grid against waves](https://jejjohnson.github.io/spectraldiffx/ps-vs-fd2-eigenvalues/) | 5.1, 8.1, 8.2, 10.1 |
| spectraldiffx: [elliptic solvers](https://jejjohnson.github.io/spectraldiffx/demo-elliptic-solvers/), [walls and waves](https://jejjohnson.github.io/spectraldiffx/eigenfunction-gallery/), [mixed walls](https://jejjohnson.github.io/spectraldiffx/mixed-bc-solvers/), [capacitance](https://jejjohnson.github.io/spectraldiffx/demo-capacitance/), [comparison](https://jejjohnson.github.io/spectraldiffx/solver-comparison/) | 7.2, 7.3, 7.4 |

[Choosing a window](../guide/choosing_a_window.md) gives its method to 18.1. The notebooks on the Lorenz systems and the two on data assimilation stay outside this series.
