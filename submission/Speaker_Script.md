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
OK, question one: which optimizer fits the model fastest? I wrote seven of them myself, from simple gradient descent up to Newton's method.

Newton wins easily. It finishes in under 10 steps, in about a millisecond. That's the orange line that drops straight down. The simpler methods need hundreds or even thousands of steps, and the harder the problem, the more steps they need.

One surprise: the textbook step size for gradient descent actually blew up on two apps. The reason is that the problem gets steeper as you get closer to the answer, so a step that looked safe at the start becomes too big. Methods that pick their step size automatically never had this problem.
<!-- /script -->

## Slide 5: RQ2, budgeted allocation with KKT (≈ 1:05)

<!-- script -->
Question two: if I have a fixed budget, how should I spread servers across the day?

The math, using the KKT conditions, gives a really simple answer: give every time slot the same safety margin. In other words, the forecast plus the same extra cushion everywhere. So instead of choosing 144 numbers, I only need to find one, and a quick search does that. It gives the same answer as SciPy, just 10 to 300 times faster.

In the plot, the green line follows the daily demand. The flat orange line costs the same, but it runs out of capacity 20 to 70 times more.
<!-- /script -->

## Slide 6: RQ3, predictive vs reactive (≈ 1:15)

<!-- script -->
Question three: does predictive actually beat reactive on real traffic? I replayed the last four days and compared cost against requests missed. Lower left is better.

For apps with a daily pattern, predictive, the blue line, wins. It's about 20 percent cheaper for the same service.

For bursty apps, it doesn't really win. Some bursts are over before a new server can even start, and when traffic suddenly changed, predictive kept planning for the old level and cost more.

The easy fix is to use whichever plan asks for more servers, predictive or reactive. That's what AWS does, and it keeps the loss small.
<!-- /script -->

## Slide 7: Answers and lessons (≈ 0:55)

<!-- script -->
So, to wrap up. For question one: Newton is the way to go for this model, and if you use a fixed step size on a loss that isn't L-smooth, it can blow up, so use a line search. For question two: the best way to spend a budget is to give every time slot the same safety margin, and that whole problem comes down to one bisection. And for question three: predictive scaling saves about 20 percent on apps with a daily pattern, but not on bursty ones, so it's best paired with a reactive backup.

The biggest challenges were that step-size blow-up, and the fact that a Gaussian model just doesn't fit bursty traffic very well. If I kept going, I'd try a better model for bursty traffic and retrain it every day. And to be fair, this is only ten apps and four test days.

Thanks for watching!
<!-- /script -->
