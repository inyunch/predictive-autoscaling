# Speaker script: Predictive Autoscaling with Classical Optimization

CMSE 831 final presentation. 7 slides, about **7 minutes** (the video limit is 8 minutes).
The same text is in each slide's speaker notes (`CMSE831_FinalProject_Slides.pptx`).

Recording tips: keep the slide on screen while you talk about its figure;
point at the curve you are describing ("the blue line here…"); pause briefly between slides.
You don't have to read it word for word; it's written to be said out loud.

---

## Slide 1: Title (≈ 0:15)

<!-- script -->
Hi everyone, I'm Yun Chen. My project is about predictive autoscaling. Basically, I took real traffic from Microsoft Azure and asked: can the optimization methods we learned in this class build an autoscaler that does better than the usual reactive one?
<!-- /script -->

## Slide 2: Reactive scaling is always 20 minutes late (≈ 1:05)

<!-- script -->
So here's the problem. A cloud service has to keep deciding how many servers to run. If you run too few, requests fail. If you run too many, you're paying for machines that just sit there.

The standard way to do this is reactive: you look at the load you just saw and scale to match it. The catch is that a new server takes about 20 minutes to start up. So a reactive scaler is always 20 minutes late. Either it gets overloaded when traffic ramps up, or you keep extra servers running all day.

The idea of predictive scaling is simple: forecast the load 20 minutes ahead, and start the servers before you need them.

I looked at three questions. One: which optimizer is best for fitting the forecast model? Two: with a fixed budget, how should I spread servers across the day? And three: on new traffic, does predictive actually beat reactive, and does it depend on the kind of app?
<!-- /script -->

## Slide 3: Data and forecast model (≈ 1:00)

<!-- script -->
The data is the 2019 Azure Functions trace: 14 days of real traffic. I sorted the apps into periodic ones, with a clear daily pattern, and bursty ones, with sudden spikes, and picked the top five of each. I train on days 2 through 9 and test on the last four days.

For the model, I use Poisson regression, since we're predicting counts. It has 10 features, all at least 20 minutes old, so the forecast is ready in time: recent traffic, the same time yesterday and the day before, and some daily sine and cosine terms.

One thing to notice: the loss is convex, which is great, but it's not L-smooth. The curvature grows with the exponential, and that's going to come back in a minute.

On the right you can see how it does. For the periodic app, the forecast is within about 2 to 5 percent. For the bursty app, the spikes just can't be predicted.
<!-- /script -->

## Slide 4: RQ1, optimizers (≈ 1:05)

<!-- script -->
OK, question one. I wrote seven optimizers from scratch in NumPy: gradient descent with a fixed step, gradient descent with a Wolfe line search, momentum, Nesterov, nonlinear conjugate gradient, Newton, and BFGS.

Newton is the clear winner. Just 2 to 9 iterations on every app, about a millisecond. That steep orange line dropping straight down is quadratic convergence. BFGS and conjugate gradient take tens of iterations, and the rest take hundreds or even thousands. And for the first-order methods, the iteration count follows the condition number, with correlations of 0.91 to 0.99.

The most interesting part was a surprise. The textbook step size, one over the largest Hessian eigenvalue at the starting point, actually blew up on two of the ten apps. Why? On bursty apps, the curvature near the solution is 3 to 5 times bigger than at the start. That's the "not L-smooth" problem from before. Every method with a line search was fine.
<!-- /script -->

## Slide 5: RQ2, budgeted allocation with KKT (≈ 1:05)

<!-- script -->
Question two is a constrained problem. I have a forecast for every 10 minutes and a fixed budget, and I want to place servers so that as few requests as possible go unserved.

The objective is convex and the constraints are linear, so the KKT conditions tell us everything. And the stationarity condition has a really nice meaning: at the optimum, one extra dollar should buy the same reduction in overload no matter which time slot you spend it in. If it didn't, you'd just move the money.

With a Gaussian forecast, that turns into a simple rule: give every time slot the mean plus z standard deviations, with the same z everywhere. So a problem with 144 variables becomes a problem with one number, lambda, and I find it with bisection. It matches SciPy's answer and runs 10 to 300 times faster.

In the plot, the green line follows the daily demand curve. The flat orange line spends the same money, but it ends up with 20 to 70 times more expected overload.
<!-- /script -->

## Slide 6: RQ3, predictive vs reactive (≈ 1:15)

<!-- script -->
Now the big question: does it actually work? I replayed the four test days. Both policies decide 20 minutes ahead. Reactive scales on the last load it saw, and predictive uses the rule from the last slide. I tried a range of settings for each, which gives these cost-versus-overload curves. Lower left is better.

For the periodic apps, the blue predictive curve is clearly below the orange reactive one. At the same overload it's about 20 percent cheaper, and that held for every server size I tried.

For the bursty apps, honestly, there's no reliable win. On two apps, both policies miss most requests, because the bursts are over before a new server can start. On two others, traffic dropped during the test days, and predictive cost 38 to 88 percent more, because the model still expected the old level.

A simple fix is to take the maximum of predictive and reactive, which is actually what AWS does. That limits the loss to 4 to 11 percent.
<!-- /script -->

## Slide 7: Answers and lessons (≈ 0:55)

<!-- script -->
So, to wrap up. For question one: Newton is the way to go for this model, and if you use a fixed step size on a loss that isn't L-smooth, it can blow up, so use a line search. For question two: the best way to spend a budget is to give every time slot the same safety margin, and that whole problem comes down to one bisection. And for question three: predictive scaling saves about 20 percent on apps with a daily pattern, but not on bursty ones, so it's best paired with a reactive backup.

The biggest challenges were that step-size blow-up, and the fact that a Gaussian model just doesn't fit bursty traffic very well. If I kept going, I'd try a better model for bursty traffic and retrain it every day. And to be fair, this is only ten apps and four test days.

Thanks for watching!
<!-- /script -->
