# Speaker script: Predictive Autoscaling with Classical Optimization

CMSE 831 final presentation. 7 slides, about **7 minutes** (≈ 950 words at a calm 135 words/min; the video limit is 8 minutes).
The same text is in each slide's speaker notes (`CMSE831_FinalProject_Slides.pptx`).

Recording tips: replace `[Your Name]`; keep the slide on screen while you talk about its figure;
point at the curve you are describing ("the blue predictive frontier…"); pause briefly between slides.

---

## Slide 1: Title (≈ 0:15)

<!-- script -->
Hi, I'm [Your Name]. My project is Predictive Autoscaling with Classical Optimization. Using real serverless traffic from Microsoft Azure, I ask whether the methods from this course can build an autoscaler that beats the standard reactive one.
<!-- /script -->

## Slide 2: Reactive scaling is always 20 minutes late (≈ 1:05)

<!-- script -->
A cloud service has to decide every few minutes how many instances to run. Too few, and requests fail; too many, and we waste money. The standard approach is reactive target tracking: scale to the load you just saw. But a new instance needs about 20 minutes to start, so a reactive scaler is always one start-up time behind. It either overloads on the ramp or keeps idle headroom all day. A predictive scaler forecasts demand 20 minutes ahead, with an uncertainty band, and launches capacity in time.

I ask three questions. RQ1: which of seven optimizers fits the forecasting model best, and how does that relate to the Hessian's condition number? RQ2: with a fixed budget, how should instances be spread over a day? RQ3: on held-out real traffic, does predictive beat reactive, and does that depend on whether the app is periodic or bursty?
<!-- /script -->

## Slide 3: Data and forecast model (≈ 1:00)

<!-- script -->
The data is the Azure Functions 2019 trace: 14 days of per-minute invocation counts. I classify the 565 active apps by daily autocorrelation and burstiness, and study the top five periodic and top five bursty apps in 10-minute bins. Days 2 to 9 are for training; days 10 to 13 are held out.

The model is Poisson regression with a log link and 10 features, all lagged by at least 20 minutes: recent counts, the same time one and two days ago, and daily sine and cosine terms. The loss is convex, since the Hessian is X-transpose diag(mu) X plus a ridge term. But it is not globally L-smooth, because the curvature grows with exp(Xw). That matters for RQ1.

On the right: periodic apps are forecast within 2 to 5 percent, while bursty spikes can't be predicted from lagged counts.
<!-- /script -->

## Slide 4: RQ1, optimizers (≈ 1:05)

<!-- script -->
For RQ1, I implemented seven optimizers from scratch in NumPy: gradient descent with a fixed step and with a strong Wolfe line search, heavy-ball momentum, Nesterov, nonlinear conjugate gradient, Newton, and BFGS. All start at zero and stop when the gradient norm is below 10 to the minus 6; SciPy is only a cross-check.

Newton wins clearly: 2 to 9 iterations on every app, about a millisecond, with the quadratic convergence you see in the plot. BFGS and conjugate gradient need tens of iterations, the other first-order methods hundreds to thousands, and their iteration counts track the condition number, with correlations of 0.91 to 0.99.

The surprise: the textbook step, one over lambda-max of the Hessian at the start, diverged on two of the ten apps. On bursty apps the curvature at the optimum is 3 to 5 times larger than at the start. Every method with a line search converged.
<!-- /script -->

## Slide 5: RQ2, budgeted allocation with KKT (≈ 1:05)

<!-- script -->
RQ2 is a constrained problem. Given the forecast distribution in each interval, I minimize expected unserved demand subject to a budget and at least one instance per interval. The objective is convex and the constraints are linear, so the KKT conditions are necessary and sufficient.

Stationarity says c times one minus F of c n equals lambda p: one more dollar buys the same overload reduction in every interval. With a Gaussian forecast, every interval is provisioned to the same quantile: c n-t equals mu-t plus z sigma-t. So the problem collapses to one scalar, lambda, which I find by bisection. It matches SciPy's SLSQP to about 10 to the minus 8, and is 10 to 300 times faster on a full day. The plot shows the allocation following the demand curve; a flat allocation with the same budget has 20 to 70 times more expected overload.
<!-- /script -->

## Slide 6: RQ3, predictive vs reactive (≈ 1:15)

<!-- script -->
For RQ3, I replay the four held-out days. Both policies decide 20 minutes ahead: reactive scales the lagged load by a target utilization u; predictive uses the rule from RQ2, mu plus z sigma. I sweep u and z to get a cost-versus-overload frontier for each policy; lower-left is better.

For periodic apps, the blue predictive frontier sits below the orange reactive one. At equal overload it is about 20 percent cheaper, it dominates in 12 to 13 of 15 comparisons, and this holds for 5 to 50 instances per app.

For bursty apps there is no reliable edge. On B1 and B3 both policies miss most requests, because the bursts are shorter than the lead time. On B2 and B5 the traffic level dropped on the test days, and predictive needs 38 to 88 percent more instances. Taking the maximum of predictive and reactive, as AWS does, caps that loss at 4 to 11 percent.
<!-- /script -->

## Slide 7: Answers and lessons (≈ 0:55)

<!-- script -->
To sum up. RQ1: Newton is the method of choice; first-order methods scale with the condition number, and a fixed step can diverge because the loss is not L-smooth, so use a line search. RQ2: the optimal budgeted allocation uses the same quantile in every interval and reduces to bisection on one multiplier. RQ3: predictive scaling saves about 20 percent on periodic apps but has no reliable edge on bursty apps, so combine it with a reactive safety net.

The main obstacles were the step-size divergence and a Gaussian model that fits bursty traffic poorly. Next, I would try a negative binomial or quantile model and retrain daily. The limitations are a fixed capacity per instance, 10-minute bins, ten apps and four test days. Thank you for watching.
<!-- /script -->
