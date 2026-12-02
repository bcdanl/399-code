library(tidyverse)
library(stargazer)
library(broom)

wildfire_raw <- read_csv(
  "https://bcdanl.github.io/data/wildfire_ml_pm25_county_month_2011_2024.csv",
  col_types = cols(GEOID = col_character()), show_col_types = FALSE
)

long_history <- wildfire_raw |>
  summarise(n_years = n_distinct(year), .by = GEOID) |>
  filter(n_years >= 11)

wildfire <- wildfire_raw |>
  semi_join(long_history, by = "GEOID") |>
  transmute(
    pm25 = aqs_pm25_mean,
    county = factor(GEOID),
    month = factor(month, levels = 1:12),
    year,
    hms_pw_plume_days = hms_pop_weighted_plume_days,
    hms_medium_plus_days, hms_heavy_days,
    tmax = wx_tmax_mean_c,
    prcp = wx_prcp_total_mm,
    rh = era5_rh_pct,
    wind = era5_ws10_ms,
    blh = era5_blh_m,
    log_frp_ca = log1p(fire_ca_frp_total_mw)
  )
stopifnot(!anyNA(wildfire))


library(kableExtra)
wildfire |>
  summarise(rows = n(), counties = n_distinct(county),
            first_year = min(year), last_year = max(year)) |>
  kable()


set.seed(1)
wildfire <- wildfire |> 
  mutate(rnd = runif(n()))
dtrain <- wildfire |> 
  filter(rnd > .2) |> 
  select(-rnd)

dtest  <- wildfire |> 
  filter(rnd <= .2) |> 
  select(-rnd)

nrow(dtrain) / nrow(wildfire)

# Set January as the reference month
# dtrain and dtest come from Classwork 8
model <- lm(pm25 ~ hms_heavy_days + tmax + month, 
            data = dtrain)

stargazer(
  model,
  type = "text",
  title = "PM2.5 with Month Dummies (Reference = January)",
  dep.var.labels = "PM2.5 (µg/m³)",
  digits = 3
)


# The wildfire regression on the dummy-variable slide, using training rows
model_month <- lm(pm25 ~ hms_heavy_days + tmax + month, data = dtrain)
aug_model <- broom::augment(model_month)

ggplot(aug_model, aes(x = .fitted, y = .resid)) +
  geom_point(alpha = 0.25) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_smooth(se = FALSE, method = "loess", formula = y ~ x) +
  labs(
    x = "Fitted PM2.5 (µg/m³)",
    y = "Residual (µg/m³)",
    title = "Wildfire PM2.5: Training Residuals"
  )




# classwork 8 -------------------------------------------------------------
library(skimr)
skim(wildfire)
count(wildfire, month)
count(wildfire, county)


f_full <- pm25 ~ county + month + year +
  hms_pw_plume_days + hms_medium_plus_days + hms_heavy_days +
  tmax + prcp + rh + wind + blh + log_frp_ca
rmse <- function(y, yhat) sqrt(mean((y - yhat)^2))
mae <- function(y, yhat) mean(abs(y - yhat))


dtrain <- dtrain |> 
  mutate(month = fct_relevel(month, "2"))

dtest <- dtest |> 
  mutate(month = fct_relevel(month, "2"))

model <- lm(f_full, data = dtrain)
glance(model) |>
  select(r.squared, adj.r.squared, sigma, nobs) |>
  kable(digits = 3)

# summary(model)
stargazer(model, type = "text", omit = "county")


pred_train <- predict(model, newdata = dtrain)
pred_test <- predict(model, newdata = dtest)

tibble(
  sample = c("Training", "Test"),
  RMSE = c(rmse(dtrain$pm25, pred_train), 
           rmse(dtest$pm25, pred_test)),
  MAE = c(mae(dtrain$pm25, pred_train), 
          mae(dtest$pm25, pred_test))
) |> 
  kable(digits = 3)


tidy(model, conf.int = TRUE)

tidy(model, conf.int = TRUE) |> 
  filter(term == "hms_heavy_days")


tidy(model) |>
  filter(str_starts(term, "month")) |>
  arrange(desc(estimate))


tidy(model, conf.int = TRUE) |>
  filter(term %in% c("tmax", "prcp", "rh", "wind", "blh")) |>
  ggplot(aes(x = estimate, y = term, xmin = conf.low, xmax = conf.high)) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_errorbar(orientation = "y", width = 0.15) +
  geom_point() +
  labs(x = "Coefficient and 95% confidence interval", y = NULL) +
  theme_minimal()



tidy(model, conf.int = TRUE) |>
  filter(str_detect(term, "hms_")) |>
  ggplot(aes(x = estimate, y = term, xmin = conf.low, xmax = conf.high)) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_errorbar(orientation = "y", width = 0.15) +
  geom_point() +
  labs(x = "Coefficient and 95% confidence interval", y = NULL) +
  theme_minimal()


tidy(model, conf.int = TRUE) |>
  filter(str_detect(term, "month")) |>
  mutate(month = factor(parse_number(term), levels = c(1, 3:12))) |> 
  ggplot(aes(x = estimate, y = month, xmin = conf.low, xmax = conf.high)) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_errorbar(orientation = "y", width = 0.15) +
  geom_point() +
  labs(x = "Coefficient and 95% confidence interval", y = "Month") +
  theme_minimal()



prediction <- dtest |>
  mutate(predicted = pred_test, 
         residual = pm25 - predicted,
  )

ggplot(prediction, aes(x = predicted, 
                       y = residual)) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_point(alpha = 0.25, color = "#1c4982") +
  labs(x = "Predicted PM2.5 (µg/m³)", y = "Observed minus predicted PM2.5 (µg/m³)") +
  theme_minimal()



prediction <- dtrain |>
  mutate(predicted = pred_train, 
         residual = pm25 - predicted,
  )

ggplot(prediction, aes(x = predicted, 
                       y = residual)) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_point(alpha = 0.25, color = "#1c4982") +
  labs(x = "Predicted PM2.5 (µg/m³)", y = "Observed minus predicted PM2.5 (µg/m³)") +
  theme_minimal()




ggplot(data = wildfire,
       mapping = aes(x = pm25)) +
  geom_histogram(color = "white",
                 fill = "steelblue")


ggplot(data = wildfire,
       mapping = aes(x = log(1 + pm25))) +
  geom_histogram(color = "white",
                 fill = "steelblue")



wildfire_log <- wildfire |> filter(pm25 > -1)
dtrain_log <- dtrain |> filter(pm25 > -1)
dtest_log <- dtest |> filter(pm25 > -1)

stopifnot(
  nrow(dtrain_log) > 0, nrow(dtest_log) > 0,
  nrow(wildfire_log) == nrow(dtrain_log) + nrow(dtest_log),
  all(is.finite(log1p(wildfire_log$pm25)))
)


# log ---------------------------------------------------------------------

model_raw_log_sample <- lm(f_full, data = dtrain_log, na.action = na.fail)
model_log <- lm(update(f_full, log1p(pm25) ~ .),
                data = dtrain_log, na.action = na.fail)

stopifnot(
  nobs(model_raw_log_sample) == nrow(dtrain_log),
  nobs(model_log) == nrow(dtrain_log)
)

pred_raw_train <- predict(model_raw_log_sample, newdata = dtrain_log)
pred_raw_test <- predict(model_raw_log_sample, newdata = dtest_log)
pred_log_train <- expm1(predict(model_log, newdata = dtrain_log))
pred_log_test <- expm1(predict(model_log, newdata = dtest_log))

stopifnot(
  all(is.finite(pred_raw_train)), all(is.finite(pred_raw_test)),
  all(is.finite(pred_log_train)), all(is.finite(pred_log_test))
)

tibble(
  model = rep(c("PM2.5 outcome", "log(1 + PM2.5) outcome"), each = 2),
  sample = rep(c("Training", "Test"), times = 2),
  rows = rep(c(nrow(dtrain_log), nrow(dtest_log)), times = 2),
  RMSE = c(rmse(dtrain_log$pm25, pred_raw_train),
           rmse(dtest_log$pm25, pred_raw_test),
           rmse(dtrain_log$pm25, pred_log_train),
           rmse(dtest_log$pm25, pred_log_test)),
  MAE = c(mae(dtrain_log$pm25, pred_raw_train),
          mae(dtest_log$pm25, pred_raw_test),
          mae(dtrain_log$pm25, pred_log_train),
          mae(dtest_log$pm25, pred_log_test))
) |> kable(digits = 3)

