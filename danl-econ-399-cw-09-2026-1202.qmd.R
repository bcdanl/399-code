

# packages ----------------------------------------------------------------


library(tidyverse)
library(broom)
library(glmnet)
library(Matrix)  # sparse predictor matrices
library(knitr)



# data --------------------------------------------------------------------

wildfire_raw <- read_csv(
  "https://bcdanl.github.io/data/wildfire_ml_pm25_county_month_2011_2024.csv",
  col_types = cols(GEOID = col_character()),
  show_col_types = FALSE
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


f_full <- pm25 ~ county + month + year +
  hms_pw_plume_days + hms_medium_plus_days + hms_heavy_days +
  tmax + prcp + rh + wind + blh + log_frp_ca


wildfire |>
  summarise(
    observations = n(),
    counties = n_distinct(county),
    first_year = min(year), last_year = max(year),
    mean_pm25 = mean(pm25), sd_pm25 = sd(pm25)
  ) |>
  kable(digits = 2)



# train-test --------------------------------------------------------------


set.seed(1)

wildfire <- wildfire |>
  mutate(rnd = runif(n()))

dtrain <- wildfire |> filter(rnd > .2) |> select(-rnd)
dtest  <- wildfire |> filter(rnd <= .2) |> select(-rnd)

# glmnet requires a numeric predictor matrix.
# Expand factors into indicator columns and remove the intercept column;
# glmnet will fit its own unpenalized intercept.
X_train <- sparse.model.matrix(f_full, data = dtrain)[, -1]
X_test  <- sparse.model.matrix(f_full, data = dtest)[, -1]
y_train <- dtrain$pm25
y_test  <- dtest$pm25

stopifnot(identical(colnames(X_train), colnames(X_test)))

rmse <- function(y, yhat) sqrt(mean((y - yhat)^2))
mae  <- function(y, yhat) mean(abs(y - yhat))



# q1 - linear reg ---------------------------------------------------------

model <- lm(f_full, data = dtrain)

model |>
  glance() |>
  select(r.squared, adj.r.squared, sigma, nobs) |>
  kable(digits = 3)


# base-R way
model |> 
  summary()

# broom
model |> 
  tidy() |> 
  filter(p.value < .1, term != "(Intercept)",
         !str_detect(term, "county"),
         !str_detect(term, "month")) |> 
  arrange(-abs(estimate))



# regularization ----------------------------------------------------------

set.seed(1)
foldid <- sample(rep(1:5, length.out = nrow(dtrain)))

model_lasso <- cv.glmnet(
  x = X_train, y = y_train,
  alpha = 1, family = "gaussian",
  nfolds = 5, foldid = foldid,
  intercept = TRUE, standardize = TRUE
)

model_ridge <- cv.glmnet(
  x = X_train, y = y_train,
  alpha = 0, family = "gaussian",
  nfolds = 5, foldid = foldid,
  intercept = TRUE, standardize = TRUE
)


plot(model_lasso, main = "Lasso: Wildfire PM2.5")

plot(model_ridge, main = "Ridge: Wildfire PM2.5")


plot(model_lasso$glmnet.fit, xvar = "lambda",
     main = "Lasso coefficient paths")
abline(v = log(model_lasso$lambda.min), lty = 2)
abline(v = log(model_lasso$lambda.1se), lty = 3)
legend("topright", legend = c("lambda.min", "lambda.1se"),
       lty = c(2, 3), bty = "n")



plot(model_ridge$glmnet.fit, xvar = "lambda",
     main = "Ridge coefficient paths")
abline(v = log(model_ridge$lambda.min), lty = 2)
abline(v = log(model_ridge$lambda.1se), lty = 3)
legend("topright", legend = c("lambda.min", "lambda.1se"),
       lty = c(2, 3), bty = "n")



tibble(lambda = model_lasso$lambda, nzero = model_lasso$nzero) |>
  ggplot(aes(log(lambda), nzero)) +
  geom_line() +
  geom_vline(xintercept = log(model_lasso$lambda.min), linetype = 2) +
  geom_vline(xintercept = log(model_lasso$lambda.1se), linetype = 3) +
  labs(x = "log(lambda)", y = "Nonzero coefficients",
       title = "Lasso variable selection") +
  theme_minimal(base_size = 13)


tibble(lambda = model_ridge$lambda, nzero = model_ridge$nzero) |>
  ggplot(aes(log(lambda), nzero)) +
  geom_line() +
  geom_vline(xintercept = log(model_ridge$lambda.min), linetype = 2) +
  geom_vline(xintercept = log(model_ridge$lambda.1se), linetype = 3) +
  labs(x = "log(lambda)", y = "Nonzero coefficients",
       title = "Ridge variable selection") +
  theme_minimal(base_size = 13)




# betas -------------------------------------------------------------------


coefficient_table <- function(fit, model_name) {
  b_min <- coef(fit, s = "lambda.min")
  b_1se <- coef(fit, s = "lambda.1se")
  tibble(
    term = rownames(b_min),
    model = model_name,
    beta_min = as.numeric(b_min),
    beta_1se = as.numeric(b_1se)
  )
}

betas <- bind_rows(
  coefficient_table(model_lasso, "Lasso"),
  coefficient_table(model_ridge, "Ridge")
) |>
  left_join(tidy(model) |> 
              select(term, beta_ols = estimate), by = "term")

betas |>
  filter(!str_detect(term, "^county"), 
         !str_detect(term, "^month"), 
         !str_detect(term, "^year"), 
         term != "(Intercept)") |>
  kable(digits = 3)



betas |>
  filter(model == "Lasso", 
         term != "(Intercept)", 
         !str_detect(term, "county"),
         !str_detect(term, "month"),
         !str_detect(term, "year"),
         beta_1se != 0) |>
  slice_max(abs(beta_1se), n = 20, with_ties = FALSE) |>
  ggplot(aes(beta_1se, fct_reorder(term, beta_1se))) +
  geom_vline(xintercept = 0, color = "maroon") +
  geom_segment(aes(x = 0, xend = beta_1se,
                   y = fct_reorder(term, beta_1se),
                   yend = fct_reorder(term, beta_1se))) +
  geom_point() +
  labs(x = "Lasso coefficient (lambda.1se)", y = NULL) +
  theme_minimal(base_size = 13)



# prediction quality ------------------------------------------------------

dtest_pred <- dtest |>
  mutate(
    OLS = as.numeric(predict(model, newdata = dtest)),
    Lasso_min = as.numeric(predict(model_lasso, newx = X_test,
                                   s = "lambda.min")),
    Lasso_1se = as.numeric(predict(model_lasso, newx = X_test,
                                   s = "lambda.1se")),
    Ridge_min = as.numeric(predict(model_ridge, newx = X_test,
                                   s = "lambda.min")),
    Ridge_1se = as.numeric(predict(model_ridge, newx = X_test,
                                   s = "lambda.1se"))
  )

scores <- dtest_pred |>
  pivot_longer(c(OLS, Lasso_min, Lasso_1se, Ridge_min, Ridge_1se),
               names_to = "model", values_to = "prediction") |>
  summarise(
    test_rows = n(),
    RMSE = rmse(pm25, prediction),
    MAE = mae(pm25, prediction),
    .by = model
  )

scores |> kable(digits = 3)



# elastic net -------------------------------------------------------------

model_enet <- cv.glmnet(
  x = X_train, y = y_train,
  alpha = .5, family = "gaussian",
  nfolds = 5, foldid = foldid,
  intercept = TRUE, standardize = TRUE
)

pred_enet <- as.numeric(predict(model_enet, newx = X_test,
                                s = "lambda.1se"))
rmse(y_test, pred_enet)
