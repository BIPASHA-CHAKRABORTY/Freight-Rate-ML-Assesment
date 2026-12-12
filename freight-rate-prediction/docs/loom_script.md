# Loom script (about 2 min 45 s, camera on)

Say it in your own words. Have open: the report (figures), then the `src/` folder.

**0:00 - Intro (10 s)**
"Hi, I'm Aniket. I predicted freight rates for November and December using data from January to October, so I treated this as a forecasting problem."

**0:10 - What the data showed (35 s)** - show Figure 3
"Rate per mile falls with distance, Reefer costs more than Flatbed, which costs more than Dry Van, and the market index has a weekly cycle. The biggest surprise was calendar behaviour: prices climb through March, June and September and drop when the next quarter starts. December is a quarter-end month, so this matters."

**0:45 - Data quality (45 s)** - show Table 1, then Figure 2
"There were negative and missing weights, missing market index values, and about 1.4% of target rates that were clearly corrupted. I used absolute weights, imputed the gaps, and removed the bad labels from training. The most important one is quote_signal. It correlates almost perfectly with price in some months, but the sign flips, and in November and December it carries no information. So I excluded it. Even a time-based holdout would not have caught that."

**1:30 - Model and why (25 s)**
"I use a ridge regression for the main structure, including the quarter-end ramp and city effects, and LightGBM on what is left over. A tree model alone could not carry the calendar pattern into future months."

**1:55 - Validation and split (30 s)** - show Table 3
"No random split. I trained on the past and tested on the next two months: May to August to choose the model, September and October to confirm it. Holdout error was about 1.9% on clean loads. On the holdout, ridge alone did about as well as the combined model, and the model ran about 2% low in October."

**2:25 - Code (20 s)** - show `src/`
"data.py cleans the inputs, features.py builds the features, models.py holds the outlier filter and the model, validate.py reproduces the numbers, and predict.py writes the submission. I also built a small dashboard that shows each step and breaks down any single prediction."
