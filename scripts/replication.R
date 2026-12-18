# =========================================================================================
# replication.R — independent replication of the BUAN/ECON 381 predictive-analytics activity
# =========================================================================================
#
# What it does
#   1. Reads the two cleaned data sets and the page's exported row assignments (the
#      training/holdout set and cross-validation fold of every row).
#   2. Recomputes, from the data alone, every number in the page's tables at the default
#      settings (seed 10, 70% training, K = 5):
#        - Part 1 and Part 5 descriptive statistics,
#        - the regression benchmark (Part 3) and the classification benchmark (Part 7):
#          every in-sample, cross-validated and holdout error, fold error and coefficient,
#        - the holdout confusion matrix, sensitivity and specificity of every classifier
#          at threshold 0.5 (Part 7),
#        - the regression and classification tuning/regularization results (Parts 4 and 8):
#          every grid value, fold error, standard error, in-sample AUC, fitting loss,
#          coefficient path and tuned value.
#   3. Only then reads the page's reference JSON files and prints a comparison table:
#      calculated value, page value, difference and a flag.
#
# Flag rule (agreement to three significant digits)
#   A number is flagged when |calculated - page| > RTOL * |page| with RTOL = 5e-4 (0.05%).
#   When the page value is exactly zero (for example a lasso coefficient set to zero) the
#   relative rule is meaningless, so an explicit absolute tolerance applies instead:
#   flagged when |calculated| > ATOL = 1e-8. Tuned values, counts, model names and rankings
#   must match exactly.
#
# Files expected in one folder (default: this script's folder when run with Rscript, else
# the working directory; or pass the folder as the first argument):
#   real_estate_uci_clean.csv, raisin_uci_clean.csv,
#   partition_regression.csv, partition_classification.csv,
#   descriptives.json, benchmark_regression.json, benchmark_classification.json,
#   tuning_regression.json, tuning_classification.json
#
# Output: the comparison table on screen and in replication_comparison_R.csv.
# Requires base R only (R 3.5 or later); no packages. A small JSON reader is included.
#
# Conventions shared with the page (all taken from its written specification):
#   - Standardization is fitted on the training rows of each fit (the full training
#     partition, or the training part of each fold): z = (x - mean) / SD, SD with n - 1.
#     Means and SDs use plain sequential sums, as the page does.
#   - The administrative row_id is never a predictor; it only orders rows and breaks
#     exact KNN distance ties.
#   - Cross-validated error = unweighted mean of the K fold errors; SE = sample SD of the
#     fold errors / sqrt(K).
#   - KNN: squared standardized Euclidean distance; neighbours ordered by (distance,
#     row_id); exactly k neighbours; scores are sequential sums divided by k; a training
#     row's in-sample prediction includes the row itself.
# =========================================================================================

T0 <- proc.time()[["elapsed"]]
RTOL <- 5e-4
ATOL <- 1e-8
args <- commandArgs(trailingOnly = TRUE)
FOLDER <- if (length(args) >= 1) args[1] else {
  fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(fa)) dirname(normalizePath(sub("^--file=", "", fa[1]))) else getwd()
}
fpath <- function(name) file.path(FOLDER, name)

# =========================================================================================
# 0. Small numerical helpers (written out so every step is visible)
# =========================================================================================
seq_mean <- function(v) {            # mean with a plain left-to-right sum
  s <- 0
  for (x in v) s <- s + x
  s / length(v)
}
seq_sd <- function(v, m = seq_mean(v)) {   # sample SD (n - 1) with sequential sums
  ss <- 0
  for (x in v) { d <- x - m; ss <- ss + d * d }
  sqrt(ss / (length(v) - 1))
}
quantile7 <- function(v, p) {        # sample quantile by linear interpolation (R type 7)
  a <- sort(v)
  h <- (length(a) - 1) * p
  lo <- floor(h)
  hi <- min(lo + 1, length(a) - 1)
  a[lo + 1] + (h - lo) * (a[hi + 1] - a[lo + 1])
}
pearson <- function(x, y) {
  mx <- seq_mean(x); my <- seq_mean(y)
  sxy <- 0; sxx <- 0; syy <- 0
  for (i in seq_along(x)) {
    dx <- x[i] - mx; dy <- y[i] - my
    sxy <- sxy + dx * dy; sxx <- sxx + dx * dx; syy <- syy + dy * dy
  }
  sxy / sqrt(sxx * syy)
}
fit_scaler <- function(X) {          # column means and SDs of a training matrix
  m <- apply(X, 2, seq_mean)
  s <- vapply(seq_len(ncol(X)), function(j) seq_sd(X[, j], m[j]), numeric(1))
  list(mean = as.numeric(m), sd = s)
}
standardize <- function(X, sc) sweep(sweep(X, 2, sc$mean, "-"), 2, sc$sd, "/")
lsq_qr <- function(X, y) as.numeric(qr.coef(qr(X), y))     # least squares by Householder QR
rmse <- function(y, yhat) sqrt(mean((y - yhat)^2))
accuracy <- function(y, s, t = 0.5) mean(as.integer(s >= t) == y)
auc <- function(y, s) {              # Mann-Whitney AUC with mid-ranks for tied scores
  r <- rank(s, ties.method = "average")
  n1 <- sum(y == 1); n0 <- length(y) - n1
  if (n1 == 0 || n0 == 0) return(NA_real_)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
log1p_exp <- function(s) ifelse(s > 0, s + log1p(exp(-s)), log1p(exp(s)))
summary_stats <- function(v) list(n = length(v), mean = seq_mean(v), median = median(v), sd = seq_sd(v), min = min(v), max = max(v))

# =========================================================================================
# 0b. A minimal JSON reader (objects -> named lists, arrays -> lists, null -> NA)
# =========================================================================================
read_json <- function(file) {
  txt <- paste(readLines(file, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  ch <- strsplit(txt, "")[[1]]
  n <- length(ch); pos <- 1L
  ws <- c(" ", "\n", "\r", "\t"); numch <- c("-", "+", ".", "e", "E", as.character(0:9))
  skip_ws <- function() while (pos <= n && ch[pos] %in% ws) pos <<- pos + 1L
  parse_string <- function() {
    pos <<- pos + 1L
    out <- character(0)
    repeat {
      c1 <- ch[pos]
      if (c1 == "\"") { pos <<- pos + 1L; break }
      if (c1 == "\\") {
        e <- ch[pos + 1L]
        if (e == "u") {
          out <- c(out, intToUtf8(strtoi(paste(ch[(pos + 2L):(pos + 5L)], collapse = ""), 16L)))
          pos <<- pos + 6L
        } else {
          out <- c(out, switch(e, "n" = "\n", "t" = "\t", "r" = "\r", "b" = "\b", "f" = "\f", e))
          pos <<- pos + 2L
        }
        next
      }
      out <- c(out, c1); pos <<- pos + 1L
    }
    paste(out, collapse = "")
  }
  parse_number <- function() {
    start <- pos
    while (pos <= n && ch[pos] %in% numch) pos <<- pos + 1L
    as.numeric(paste(ch[start:(pos - 1L)], collapse = ""))
  }
  parse_array <- function() {
    pos <<- pos + 1L; out <- list(); skip_ws()
    if (ch[pos] == "]") { pos <<- pos + 1L; return(out) }
    repeat {
      out[[length(out) + 1L]] <- parse_value(); skip_ws()
      if (ch[pos] == ",") { pos <<- pos + 1L; next }
      pos <<- pos + 1L; break
    }
    out
  }
  parse_object <- function() {
    pos <<- pos + 1L; out <- list(); skip_ws()
    if (ch[pos] == "}") { pos <<- pos + 1L; return(out) }
    repeat {
      skip_ws(); key <- parse_string(); skip_ws()
      pos <<- pos + 1L                                   # the colon
      out[[key]] <- parse_value(); skip_ws()
      if (ch[pos] == ",") { pos <<- pos + 1L; next }
      pos <<- pos + 1L; break
    }
    out
  }
  parse_value <- function() {
    skip_ws(); c1 <- ch[pos]
    if (c1 == "{") return(parse_object())
    if (c1 == "[") return(parse_array())
    if (c1 == "\"") return(parse_string())
    if (c1 == "t") { pos <<- pos + 4L; return(TRUE) }
    if (c1 == "f") { pos <<- pos + 5L; return(FALSE) }
    if (c1 == "n") { pos <<- pos + 4L; return(NA) }
    parse_number()
  }
  parse_value()
}
num <- function(x) as.numeric(unlist(x))
txt <- function(x) paste(unlist(x), collapse = " > ")

# =========================================================================================
# 1. Read the data and the exported row assignments
# =========================================================================================
RE <- read.csv(fpath("real_estate_uci_clean.csv"))
RA <- read.csv(fpath("raisin_uci_clean.csv"))
REG_OUT <- "price_per_ping_10k_ntd"; REG_KEY <- "mrt_distance_m"
REG_IN <- c("house_age_years", "mrt_distance_m", "convenience_store_count")
CLS_OUT <- "variety"; CLS_IN <- c("area_px", "eccentricity", "extent")
re_col <- function(col, ids) as.numeric(RE[[col]][match(ids, RE$row_id)])
ra_col <- function(col, ids) as.numeric(RA[[col]][match(ids, RA$row_id)])
re_mat <- function(cols, ids) do.call(cbind, lapply(cols, function(c) re_col(c, ids)))
ra_mat <- function(cols, ids) do.call(cbind, lapply(cols, function(c) ra_col(c, ids)))

read_partition <- function(name) {
  p <- read.csv(fpath(name), stringsAsFactors = FALSE)
  train <- sort(p$row_id[p$set == "train"]); hold <- sort(p$row_id[p$set == "holdout"])
  foldv <- p$fold[match(train, p$row_id)]               # fold of each training row (train order)
  K <- p$K[1]
  list(train = train, hold = hold, foldv = foldv, K = K, folds = lapply(seq_len(K), function(f) train[foldv == f]))
}
PR <- read_partition("partition_regression.csv")
PC <- read_partition("partition_classification.csv")
fold_train <- function(P, f) P$train[P$foldv != f]      # training part of fold f (1-based)

# =========================================================================================
# 2. Comparison bookkeeping
# =========================================================================================
CMP <- new.env()
CMP$section <- character(0); CMP$item <- character(0); CMP$calc <- character(0); CMP$page <- character(0)
CMP$diff <- numeric(0); CMP$rel <- numeric(0); CMP$rule <- character(0); CMP$flag <- character(0)
add_row <- function(section, item, calc, page, diff, rel, rule, flag) {
  CMP$section <- c(CMP$section, section); CMP$item <- c(CMP$item, item)
  CMP$calc <- c(CMP$calc, calc); CMP$page <- c(CMP$page, page)
  CMP$diff <- c(CMP$diff, diff); CMP$rel <- c(CMP$rel, rel); CMP$rule <- c(CMP$rule, rule); CMP$flag <- c(CMP$flag, flag)
}
cmp <- function(section, item, calc, page) {            # numeric comparison and its flag
  calc <- as.numeric(calc); page <- as.numeric(page); d <- calc - page
  if (is.na(calc) || is.na(page)) {             # a missing value on either side is always flagged
    add_row(section, item, as.character(calc), as.character(page), NA_real_, NA_real_, "rel", "FLAG"); return(invisible())
  }
  if (page == 0) { bad <- abs(calc) > ATOL; rule <- "abs"; rel <- NA_real_ }
  else { rel <- abs(d) / abs(page); bad <- !is.finite(d) || abs(d) > RTOL * abs(page); rule <- "rel" }
  add_row(section, item, formatC(calc, digits = 10, format = "g"), formatC(page, digits = 10, format = "g"), d, rel, rule, if (bad) "FLAG" else "")
}
cmp_exact <- function(section, item, calc, page) {     # exact comparison (tuned values, names, rankings)
  calc <- as.character(calc); page <- as.character(page)
  add_row(section, item, calc, page, NA_real_, NA_real_, "exact", if (identical(calc, page)) "" else "FLAG")
}
cmp_list <- function(section, item, calc, page) {
  page <- num(page)
  for (i in seq_along(page)) cmp(section, sprintf("%s[%d]", item, i), calc[i], page[i])
  if (length(calc) != length(page)) cmp_exact(section, paste(item, "length"), length(calc), length(page))
}

# =========================================================================================
# 3. Descriptive statistics (Parts 1 and 5): all rows, original units
# =========================================================================================
descriptives <- function() {
  num_vars <- c(REG_IN, REG_OUT)
  reg <- list(summaries = lapply(setNames(num_vars, num_vars), function(v) summary_stats(as.numeric(RE[[v]]))))
  reg$corr <- list()
  for (i in 1:(length(num_vars) - 1)) for (j in (i + 1):length(num_vars))
    reg$corr[[paste(num_vars[i], num_vars[j], sep = ", ")]] <- list(a = num_vars[i], b = num_vars[j], r = pearson(as.numeric(RE[[num_vars[i]]]), as.numeric(RE[[num_vars[j]]])))
  r_out <- sapply(REG_IN, function(v) pearson(as.numeric(RE[[v]]), as.numeric(RE[[REG_OUT]])))
  reg$key_input <- REG_IN[which.max(abs(r_out))]
  yrs <- table(RE$transaction_year); reg$years <- setNames(as.integer(yrs), names(yrs))     # rows per year
  cls <- list(summaries = lapply(setNames(CLS_IN, CLS_IN), function(v) summary_stats(as.numeric(RA[[v]]))))
  cls$by_class <- list()
  for (v in CLS_IN) for (cl in 0:1) cls$by_class[[paste(v, cl)]] <- c(list(v = v, cl = cl), summary_stats(as.numeric(RA[[v]][RA[[CLS_OUT]] == cl])))
  cv <- c(CLS_IN, CLS_OUT); cls$corr <- list()
  for (i in 1:(length(cv) - 1)) for (j in (i + 1):length(cv))
    cls$corr[[paste(cv[i], cv[j], sep = ", ")]] <- list(a = cv[i], b = cv[j], r = pearson(as.numeric(RA[[cv[i]]]), as.numeric(RA[[cv[j]]])))
  cnt <- table(RA[[CLS_OUT]]); cls$counts <- setNames(as.integer(cnt), names(cnt))         # rows per class
  cls$majority <- max(cls$counts) / nrow(RA)
  list(regression = reg, classification = cls)
}

# =========================================================================================
# 4. Regression models (Parts 2-3)
# =========================================================================================
poly_basis <- function(z, d) {       # columns 1, z, z^2, ..., z^d
  out <- matrix(1, length(z), 1); p <- rep(1, length(z))
  for (i in seq_len(d)) { p <- p * z; out <- cbind(out, p) }
  unname(out)
}
ns_basis <- function(z, kz) {        # natural cubic spline basis (ESL eqs. 5.4-5.5) on standardized z
  K <- length(kz)
  pos3 <- function(t) ifelse(t > 0, t, 0)^3
  dk <- function(k) (pos3(z - kz[k]) - pos3(z - kz[K])) / (kz[K] - kz[k])
  out <- cbind(1, z)
  for (k in 1:(K - 2)) out <- cbind(out, dk(k) - dk(K - 1))
  unname(out)
}
knn_all_k <- function(Ztr, ytr, ids, Zq, kmax) {   # KNN averages for k = 1..kmax, one ordering per query
  out <- matrix(0, nrow(Zq), kmax)
  for (r in seq_len(nrow(Zq))) {
    d2 <- rep(0, nrow(Ztr))
    for (j in seq_len(ncol(Ztr))) d2 <- d2 + (Ztr[, j] - Zq[r, j])^2   # coordinates added one at a time
    idx <- order(d2, ids)[1:kmax]                                     # distance, then row_id
    out[r, ] <- cumsum(ytr[idx]) / (1:kmax)                           # sequential sums / k
  }
  out
}

reg_fit <- function(model, train, knots = 3, k = 11) {
  ytr <- re_col(REG_OUT, train)
  if (grepl("^poly", model) || model == "spline") {
    x <- re_col(REG_KEY, train); m <- seq_mean(x); s <- seq_sd(x, m)
    z_of <- function(ids) (re_col(REG_KEY, ids) - m) / s
    if (model == "spline") {
      raw <- c(min(x), vapply(1:knots, function(j) quantile7(x, j / (knots + 1)), numeric(1)), max(x))
      kz <- (raw - m) / s
      basis <- function(ids) ns_basis(z_of(ids), kz)
    } else {
      d <- as.integer(substr(model, 5, 5)); raw <- NULL; kz <- NULL
      basis <- function(ids) poly_basis(z_of(ids), d)
    }
    b <- lsq_qr(basis(train), ytr)
    return(list(coef = b, mean = m, sd = s, knots_raw = raw, knots_z = kz, predict = function(ids) as.numeric(basis(ids) %*% b)))
  }
  X <- re_mat(REG_IN, train); sc <- fit_scaler(X)
  z_of <- function(ids) standardize(re_mat(REG_IN, ids), sc)
  if (model == "linear") {
    b <- lsq_qr(cbind(1, z_of(train)), ytr)
    raw <- c(b[1] - sum(b[2:4] * sc$mean / sc$sd), b[2:4] / sc$sd)
    return(list(coef = b, raw_coef = raw, mean = sc$mean, sd = sc$sd, predict = function(ids) as.numeric(cbind(1, z_of(ids)) %*% b)))
  }
  Ztr <- z_of(train)
  list(mean = sc$mean, sd = sc$sd, predict = function(ids) knn_all_k(Ztr, ytr, train, z_of(ids), k)[, k])
}
REG_MODELS <- c("poly1", "poly2", "poly3", "poly4", "spline", "linear", "knn")

regression_benchmark <- function(knots = 3, k = 11) {
  P <- PR; res <- list()
  for (mdl in REG_MODELS) {
    f <- reg_fit(mdl, P$train, knots, k)
    fr <- vapply(1:P$K, function(fi) {               # refit on each fold's training part
      ff <- reg_fit(mdl, fold_train(P, fi), knots, k)
      rmse(re_col(REG_OUT, P$folds[[fi]]), ff$predict(P$folds[[fi]]))
    }, numeric(1))
    cv <- seq_mean(fr)
    res[[mdl]] <- list(fit = f, in_sample = rmse(re_col(REG_OUT, P$train), f$predict(P$train)), cv = cv, se = seq_sd(fr, cv) / sqrt(P$K),
                       folds = fr, holdout = rmse(re_col(REG_OUT, P$hold), f$predict(P$hold)))
  }
  # One-SE rule over degrees: threshold = lowest CV + its SE; smallest degree at or below it.
  polys <- c("poly1", "poly2", "poly3", "poly4")
  cvs <- sapply(polys, function(p) res[[p]]$cv); ses <- sapply(polys, function(p) res[[p]]$se)
  strict <- which.min(cvs); thr <- cvs[strict] + ses[strict]; chosen <- which(cvs <= thr)[1]
  finalists <- c(polys[chosen], "spline", "linear", "knn")
  ranking <- finalists[order(sapply(finalists, function(m) res[[m]]$cv))]
  best <- res[[ranking[1]]]
  close <- Filter(function(m) res[[m]]$cv <= best$cv + best$se, ranking[-1])
  list(models = res, strict = unname(strict), one_se = unname(chosen), threshold = unname(thr), finalists = finalists, ranking = ranking, close = close)
}

# =========================================================================================
# 5. Classification models (Parts 6-7)
# =========================================================================================
glm_loglik <- function(X, y, b, link) {
  s <- as.numeric(X %*% b)
  if (link == "logit") return(sum(y * s - log1p_exp(s)))
  sum(ifelse(y == 1, pnorm(s, log.p = TRUE), pnorm(-s, log.p = TRUE)))
}
glm_grad_info <- function(X, y, b, link) {   # gradient of the log-likelihood and (observed) information, as sums
  s <- as.numeric(X %*% b)
  if (link == "logit") { p <- plogis(s); r <- y - p; w <- p * (1 - p) }
  else {
    lp <- pnorm(s, log.p = TRUE); lq <- pnorm(-s, log.p = TRUE); lphi <- dnorm(s, log = TRUE)
    r <- ifelse(y == 1, exp(lphi - lp), -exp(lphi - lq)); w <- r * (r + s)
  }
  list(g = as.numeric(crossprod(X, r)), H = crossprod(X * w, X))
}
fit_glm <- function(X, y, link, max_iter = 100) {
  # Newton-Raphson from zero with step halving; converged when the largest step
  # <= 1e-10 (1 + max|b|) and the largest gradient per row <= 1e-10 (the page's estimator).
  n <- length(y); b <- rep(0, ncol(X)); l <- glm_loglik(X, y, b, link); conv <- FALSE
  for (it in 1:max_iter) {
    gi <- glm_grad_info(X, y, b, link); step <- solve(gi$H, gi$g); t <- 1
    for (h in 0:40) {
      cand <- b + t * step; lc <- glm_loglik(X, y, cand, link)
      if (is.finite(lc) && lc >= l - 1e-12 * abs(l)) break
      t <- t / 2
    }
    step_max <- max(abs(step * t)); b <- cand; l <- lc
    gmax <- max(abs(glm_grad_info(X, y, b, link)$g)) / n
    if (step_max <= 1e-10 * (1 + max(abs(b))) && gmax <= 1e-10) { conv <- TRUE; break }
  }
  list(beta = b, loglik = l, converged = conv)
}
link_fn <- function(model) if (model == "lpm") identity else if (model == "logit") plogis else pnorm
cls_feats <- function(train) {
  X <- ra_mat(CLS_IN, train); sc <- fit_scaler(X)
  list(Z = standardize(X, sc), y = ra_col(CLS_OUT, train), mean = sc$mean, sd = sc$sd, tf = function(ids) standardize(ra_mat(CLS_IN, ids), sc))
}
cls_scores <- function(model, b, Z) link_fn(model)(b[1] + Z[, 1] * b[2] + Z[, 2] * b[3] + Z[, 3] * b[4])
cls_fit <- function(model, train, k = 11) {
  F <- cls_feats(train)
  if (model == "knn") return(list(F = F, converged = TRUE, score = function(ids) knn_all_k(F$Z, F$y, train, F$tf(ids), k)[, k]))
  X <- cbind(1, F$Z)
  fit <- if (model == "lpm") list(beta = lsq_qr(X, F$y), loglik = NA, converged = TRUE) else fit_glm(X, F$y, model)
  c(list(F = F, score = function(ids) cls_scores(model, fit$beta, F$tf(ids))), fit)
}
CLS_MODELS <- c("lpm", "logit", "probit", "knn")
confusion <- function(y, s, t = 0.5) {
  # Holdout confusion matrix at threshold t (predicted Besni when score >= t; Besni = 1 is positive),
  # with sensitivity TP / (TP + FN) and specificity TN / (TN + FP).
  pred <- as.integer(s >= t)
  TP <- sum(pred == 1 & y == 1); FN <- sum(pred == 0 & y == 1); TN <- sum(pred == 0 & y == 0); FP <- sum(pred == 1 & y == 0)
  list(TN = TN, FP = FP, FN = FN, TP = TP, sensitivity = TP / (TP + FN), specificity = TN / (TN + FP))
}

classification_benchmark <- function(k = 11) {
  P <- PC; res <- list(); y <- function(ids) ra_col(CLS_OUT, ids)
  for (mdl in CLS_MODELS) {
    f <- cls_fit(mdl, P$train, k); fa <- numeric(0); fu <- numeric(0); fc <- TRUE
    for (fi in 1:P$K) {
      ff <- cls_fit(mdl, fold_train(P, fi), k); s <- ff$score(P$folds[[fi]]); yv <- y(P$folds[[fi]])
      fa <- c(fa, accuracy(yv, s)); fu <- c(fu, auc(yv, s)); fc <- fc && ff$converged
    }
    sTr <- f$score(P$train); sHo <- f$score(P$hold); cva <- seq_mean(fa)
    res[[mdl]] <- list(fit = f, in_acc = accuracy(y(P$train), sTr), cv_acc = cva, se = seq_sd(fa, cva) / sqrt(P$K), ho_acc = accuracy(y(P$hold), sHo),
                       in_auc = auc(y(P$train), sTr), cv_auc = seq_mean(fu), ho_auc = auc(y(P$hold), sHo), fold_acc = fa, fold_auc = fu,
                       s_tr = sTr, s_ho = sHo, converged = f$converged && fc, confusion = confusion(y(P$hold), sHo))
  }
  ord <- function(key) CLS_MODELS[order(-sapply(CLS_MODELS, function(m) res[[m]][[key]]), seq_along(CLS_MODELS))]
  rank_acc <- ord("cv_acc"); rank_auc <- ord("cv_auc")
  maj <- function(v) if (sum(v) > length(v) - sum(v)) 1 else 0     # a tie predicts class 0
  ytr <- y(P$train); m0 <- maj(ytr)
  fb <- vapply(1:P$K, function(fi) accuracy(y(P$folds[[fi]]), rep(maj(y(fold_train(P, fi))), length(P$folds[[fi]]))), numeric(1))
  base <- list(majority = m0, counts = c(length(ytr) - sum(ytr), sum(ytr)), in_acc = accuracy(ytr, rep(m0, length(ytr))),
               cv_acc = seq_mean(fb), ho_acc = accuracy(y(P$hold), rep(m0, length(P$hold))))
  l <- res$lpm
  oor <- list(trainBelow0 = sum(l$s_tr < 0), trainAbove1 = sum(l$s_tr > 1), holdBelow0 = sum(l$s_ho < 0), holdAbove1 = sum(l$s_ho > 1))
  list(models = res, rank_acc = rank_acc, rank_auc = rank_auc, selected = rank_acc[1], baseline = base, oor = oor)
}

# =========================================================================================
# 6. Penalized least squares (regression tuning and the penalized LPM)
#    Cost: (1/n) sum (y - b0 - F b)^2 + lambda P(b), P = sum b^2 (ridge) or sum |b| (lasso);
#    b0 is never penalized: center F and y, solve for b, then b0 = mean(y) - mean(F) b.
# =========================================================================================
LAMBDAS <- c(0, 10^(-6 + 9 * (0:48) / 48))

lasso_masked <- function(G, cc, lam, pen) {
  # Exact minimizer of b'Gb - 2c'b + lam * sum_{penalized j} |b_j|: try every sign pattern of the
  # penalized coordinates; keep the best that satisfies the optimality (KKT) conditions.
  p <- length(cc); P <- which(pen); free <- which(!pen); best <- NULL; best_obj <- Inf
  for (code in 0:(3^length(P) - 1)) {
    s <- rep(0, p); t <- code
    for (j in P) { d <- t %% 3; t <- t %/% 3; s[j] <- if (d == 0) 0 else if (d == 1) 1 else -1 }
    A <- sort(c(free, P[s[P] != 0])); b <- rep(0, p)
    if (length(A)) {
      sol <- tryCatch(solve(G[A, A, drop = FALSE], cc[A] - lam / 2 * s[A]), error = function(e) NULL)
      if (is.null(sol)) next
      if (!all(!pen[A] | s[A] * sol > 0)) next
      b[A] <- sol
    }
    g <- 2 * (cc - as.numeric(G %*% b))
    if (!all(s[P] != 0 | abs(g[P]) <= lam * (1 + 1e-9) + 1e-12)) next
    obj <- sum(b * (G %*% b)) - 2 * sum(b * cc) + lam * sum(abs(b[P]))
    if (obj < best_obj) { best <- b; best_obj <- obj }
  }
  best
}
penalized_ls <- function(F, y, lam, kind) {
  n <- nrow(F); p <- ncol(F)
  fm <- apply(F, 2, seq_mean); ym <- seq_mean(y)
  Fc <- sweep(F, 2, fm, "-"); yc <- y - ym
  b <- if (lam == 0) lsq_qr(Fc, yc)
       else if (kind == "ridge") lsq_qr(rbind(Fc, sqrt(n * lam) * diag(p)), c(yc, rep(0, p)))   # augmented system
       else lasso_masked(crossprod(Fc) / n, as.numeric(crossprod(Fc, yc)) / n, lam, rep(TRUE, p))
  list(b0 = ym - sum(b * fm), b = b)
}

# =========================================================================================
# 7. Regression tuning (Part 4)
# =========================================================================================
reg_pen_features <- function(model, degree, train) {
  # z, z^2, ..., z^d (polynomial) or z_age, z_mrt, z_stores (linear), fitted on the training ids
  if (model == "poly") {
    x <- re_col(REG_KEY, train); m <- seq_mean(x); s <- seq_sd(x, m)
    tf <- function(ids) poly_basis((re_col(REG_KEY, ids) - m) / s, degree)[, -1, drop = FALSE]
  } else {
    sc <- fit_scaler(re_mat(REG_IN, train)); tf <- function(ids) standardize(re_mat(REG_IN, ids), sc)
  }
  list(F = tf(train), tf = tf)
}
tune_reg_penalized <- function(model, degree, kind) {
  P <- PR; y <- function(ids) re_col(REG_OUT, ids)
  full <- reg_pen_features(model, degree, P$train); Fho <- full$tf(P$hold)
  folds <- lapply(1:P$K, function(fi) { ft <- reg_pen_features(model, degree, fold_train(P, fi))
    list(F = ft$F, y = y(fold_train(P, fi)), Fv = ft$tf(P$folds[[fi]]), yv = y(P$folds[[fi]])) })
  o <- list(ins = numeric(0), cv = numeric(0), se = numeric(0), fold = list(), ho = numeric(0), b0 = numeric(0), coef = list())
  for (lam in LAMBDAS) {
    f <- penalized_ls(full$F, y(P$train), lam, kind)
    o$ins <- c(o$ins, rmse(y(P$train), f$b0 + as.numeric(full$F %*% f$b))); o$ho <- c(o$ho, rmse(y(P$hold), f$b0 + as.numeric(Fho %*% f$b)))
    o$b0 <- c(o$b0, f$b0); o$coef[[length(o$coef) + 1]] <- f$b
    fr <- vapply(folds, function(fd) { g <- penalized_ls(fd$F, fd$y, lam, kind); rmse(fd$yv, g$b0 + as.numeric(fd$Fv %*% g$b)) }, numeric(1))
    cv <- seq_mean(fr); o$fold[[length(o$fold) + 1]] <- fr; o$cv <- c(o$cv, cv); o$se <- c(o$se, seq_sd(fr, cv) / sqrt(P$K))
  }
  o$best <- max(which(o$cv <= min(o$cv)))                       # lowest CV; ties -> larger lambda
  o
}
regression_tuning <- function(RB) {
  P <- PR; y <- function(ids) re_col(REG_OUT, ids); deg <- RB$one_se
  T <- list(degree = deg, poly = list(ridge = tune_reg_penalized("poly", deg, "ridge"), lasso = tune_reg_penalized("poly", deg, "lasso")),
            linear = list(ridge = tune_reg_penalized("linear", 0, "ridge"), lasso = tune_reg_penalized("linear", 0, "lasso")))
  # Spline: 1 to 5 interior knots; ties -> fewer knots (which.min takes the first minimum).
  sp <- list(values = 1:5, ins = numeric(0), cv = numeric(0), ho = numeric(0), fold = list(), se = numeric(0))
  for (m in 1:5) {
    f <- reg_fit("spline", P$train, knots = m)
    fr <- vapply(1:P$K, function(fi) rmse(y(P$folds[[fi]]), reg_fit("spline", fold_train(P, fi), knots = m)$predict(P$folds[[fi]])), numeric(1))
    cv <- seq_mean(fr)
    sp$ins <- c(sp$ins, rmse(y(P$train), f$predict(P$train))); sp$ho <- c(sp$ho, rmse(y(P$hold), f$predict(P$hold))); sp$cv <- c(sp$cv, cv)
    sp$fold[[m]] <- fr; sp$se <- c(sp$se, seq_sd(fr, cv) / sqrt(P$K))
  }
  sp$best <- which.min(sp$cv); T$spline <- sp
  # KNN: k = 1 to 50 from one neighbour ordering per query; ties -> larger k.
  all_k <- function(train, ids) { sc <- fit_scaler(re_mat(REG_IN, train))
    knn_all_k(standardize(re_mat(REG_IN, train), sc), y(train), train, standardize(re_mat(REG_IN, ids), sc), 50) }
  Str <- all_k(P$train, P$train); Sho <- all_k(P$train, P$hold)
  Sf <- lapply(1:P$K, function(fi) all_k(fold_train(P, fi), P$folds[[fi]]))
  kn <- list(values = 1:50, ins = sapply(1:50, function(k) rmse(y(P$train), Str[, k])), ho = sapply(1:50, function(k) rmse(y(P$hold), Sho[, k])),
             fold = lapply(1:50, function(k) sapply(1:P$K, function(fi) rmse(y(P$folds[[fi]]), Sf[[fi]][, k]))))
  kn$cv <- sapply(kn$fold, seq_mean)
  kn$se <- sapply(1:50, function(k) seq_sd(kn$fold[[k]], kn$cv[k]) / sqrt(P$K))
  kn$best <- max(which(kn$cv <= min(kn$cv))); T$knn <- kn
  # Summary rows: before = Part 3 setting (lambda = 0, 3 knots, k = 11); after = tuned value.
  row <- function(t, b_idx, value) { a <- t$best
    list(value = value, cvB = t$cv[b_idx], cvA = t$cv[a], hoB = t$ho[b_idx], hoA = t$ho[a],
         improved = if (t$ho[a] < t$ho[b_idx]) "Yes" else if (t$ho[a] == t$ho[b_idx]) "No change" else "No") }
  T$rows <- list(row(T$poly$ridge, 1, LAMBDAS[T$poly$ridge$best]), row(T$poly$lasso, 1, LAMBDAS[T$poly$lasso$best]),
                 row(sp, 3, sp$values[sp$best]),
                 row(T$linear$ridge, 1, LAMBDAS[T$linear$ridge$best]), row(T$linear$lasso, 1, LAMBDAS[T$linear$lasso$best]),
                 row(kn, 11, kn$values[kn$best]))
  better <- function(r1, r2) if (r2$cvA < r1$cvA) r2 else r1        # ties -> ridge
  after <- c(poly = better(T$rows[[1]], T$rows[[2]])$cvA, spline = T$rows[[3]]$cvA, linear = better(T$rows[[4]], T$rows[[5]])$cvA, knn = T$rows[[6]]$cvA)
  before <- c(poly = RB$models[[paste0("poly", deg)]]$cv, spline = RB$models$spline$cv, linear = RB$models$linear$cv, knn = RB$models$knn$cv)
  T$rank_before <- names(before)[order(before)]; T$rank_after <- names(after)[order(after)]
  T
}

# =========================================================================================
# 8. Classification tuning (Part 8)
#    Penalized cost (b0 unpenalized): LPM mean squared error; logit and probit mean negative
#    log-likelihood; plus lambda * P(slopes). lambda = 0 is the Part 7 estimator.
# =========================================================================================
TOL <- 1e-10; MAXIT <- 200; ACC_TIE <- 1e-12; K_ODD <- seq(1, 49, by = 2)

fit_pen_glm <- function(X, y, link, lam, kind, start) {
  # Ridge: Newton-Raphson on the penalized cost. Lasso: proximal Newton (each step solves the local
  # quadratic model plus lambda|b| exactly). Step halving until the cost falls enough. Converged
  # when the largest step <= 1e-10 (1 + max|b|) and the optimality (KKT) residual <= 1e-10.
  n <- nrow(X); p <- ncol(X)
  penalty <- function(b) lam * (if (kind == "ridge") sum(b[-1]^2) else sum(abs(b[-1])))
  cost <- function(b) -glm_loglik(X, y, b, link) / n + penalty(b)
  kkt <- function(b, gl) {
    r <- abs(gl[1])
    for (j in 2:p) r <- max(r, if (kind == "ridge") abs(gl[j] + 2 * lam * b[j]) else if (b[j] != 0) abs(gl[j] + lam * sign(b[j])) else max(0, abs(gl[j]) - lam))
    r
  }
  b <- start; f <- cost(b); gi <- glm_grad_info(X, y, b, link); conv <- FALSE; res <- NA_real_
  for (it in 1:MAXIT) {
    gl <- -gi$g / n; Hm <- gi$H / n                          # gradient and Hessian of the mean NLL
    if (kind == "ridge") {
      d <- as.numeric(solve(Hm + 2 * lam * diag(c(0, rep(1, p - 1))), -(gl + 2 * lam * c(0, b[-1]))))
      D <- sum(gl * d) + 2 * lam * sum(b[-1] * d[-1])
    } else {
      bn <- lasso_masked(Hm, as.numeric(Hm %*% b) - gl, 2 * lam, c(FALSE, rep(TRUE, p - 1)))
      d <- bn - b
      D <- sum(gl * d) + lam * (sum(abs(b[-1] + d[-1])) - sum(abs(b[-1])))
    }
    t <- 1
    for (h in 0:50) {
      cand <- b + t * d
      if (kind == "lasso" && t == 1) cand[-1][(b[-1] + d[-1]) == 0] <- 0      # exact zeros
      fc <- cost(cand)
      if (is.finite(fc) && fc <= f + 0.25 * t * min(D, 0)) break
      # near the optimum the predicted decrease is below the cost's rounding noise
      if (t == 1 && is.finite(fc) && abs(D) <= 1e-12 * (1 + abs(f)) && fc <= f + 1e-12 * (1 + abs(f))) break
      t <- t / 2
    }
    step <- max(abs(d * t)); b <- cand; f <- fc
    gi <- glm_grad_info(X, y, b, link); res <- kkt(b, -gi$g / n)
    if (step <= TOL * (1 + max(abs(b))) && res <= TOL) { conv <- TRUE; break }
  }
  list(beta = b, converged = conv)
}
fit_pen_cls <- function(model, Z, y, lam, kind, start) {
  X <- cbind(1, Z)
  if (lam == 0) {                                            # the Part 7 estimator
    if (model == "lpm") return(list(beta = lsq_qr(X, y), converged = TRUE))
    f <- fit_glm(X, y, model); return(list(beta = f$beta, converged = f$converged))
  }
  if (model == "lpm") { f <- penalized_ls(Z, y, lam, kind); return(list(beta = c(f$b0, f$b), converged = TRUE)) }
  fit_pen_glm(X, y, model, lam, kind, start)
}
cls_loss <- function(model, b, Z, y) {   # unpenalized loss: MSE (LPM) or mean negative log-likelihood
  s <- b[1] + as.numeric(Z %*% b[-1])
  if (model == "lpm") return(mean((y - s)^2))
  if (model == "logit") return(-mean(y * s - log1p_exp(s)))
  -mean(ifelse(y == 1, pnorm(s, log.p = TRUE), pnorm(-s, log.p = TRUE)))
}
best_acc <- function(acc, ok) {          # highest CV accuracy among eligible values; within 1e-12 ties; ties -> later
  mx <- max(acc[ok]); max(which(ok & acc >= mx - ACC_TIE))
}

classification_tuning <- function(CB) {
  P <- PC; y <- function(ids) ra_col(CLS_OUT, ids)
  full <- cls_feats(P$train); Zho <- full$tf(P$hold); yho <- y(P$hold)
  folds <- lapply(1:P$K, function(fi) { ft <- cls_feats(fold_train(P, fi)); list(Z = ft$Z, y = ft$y, Zv = ft$tf(P$folds[[fi]]), yv = y(P$folds[[fi]])) })
  T <- list()
  for (model in c("lpm", "logit", "probit")) for (kind in c("ridge", "lasso")) {
    o <- list(coef = list(), ok = logical(0), ins = numeric(0), inu = numeric(0), inl = numeric(0), ho = numeric(0), hu = numeric(0), cv = numeric(0),
              se = numeric(0), cu = numeric(0), cl = numeric(0), fa = list(), fu = list())
    prev <- rep(0, 4)
    for (lam in LAMBDAS) {
      f <- fit_pen_cls(model, full$Z, full$y, lam, kind, prev); b <- f$beta; prev <- b         # warm start: previous lambda
      o$coef[[length(o$coef) + 1]] <- b
      sTr <- cls_scores(model, b, full$Z); sHo <- cls_scores(model, b, Zho)
      o$ins <- c(o$ins, accuracy(full$y, sTr)); o$inu <- c(o$inu, auc(full$y, sTr)); o$inl <- c(o$inl, cls_loss(model, b, full$Z, full$y))
      o$ho <- c(o$ho, accuracy(yho, sHo)); o$hu <- c(o$hu, auc(yho, sHo))
      fa <- numeric(0); fu <- numeric(0); fl <- numeric(0); allc <- f$converged
      for (fd in folds) {
        ff <- fit_pen_cls(model, fd$Z, fd$y, lam, kind, b)                                   # warm start: full fit
        s <- cls_scores(model, ff$beta, fd$Zv)
        fa <- c(fa, accuracy(fd$yv, s)); fu <- c(fu, auc(fd$yv, s)); fl <- c(fl, cls_loss(model, ff$beta, fd$Zv, fd$yv)); allc <- allc && ff$converged
      }
      cva <- seq_mean(fa)
      o$cv <- c(o$cv, cva); o$se <- c(o$se, seq_sd(fa, cva) / sqrt(length(fa))); o$fa[[length(o$fa) + 1]] <- fa; o$fu[[length(o$fu) + 1]] <- fu
      o$cu <- c(o$cu, seq_mean(fu)); o$cl <- c(o$cl, seq_mean(fl)); o$ok <- c(o$ok, allc)
    }
    o$best <- best_acc(o$cv, o$ok)
    T[[paste(model, kind)]] <- o
  }
  # KNN over odd k (k = 11 is the Part 7 setting).
  all_k <- function(train, ids) { F <- cls_feats(train); knn_all_k(F$Z, F$y, train, F$tf(ids), 49)[, K_ODD, drop = FALSE] }
  Str <- all_k(P$train, P$train); Sho <- all_k(P$train, P$hold); Sf <- lapply(1:P$K, function(fi) all_k(fold_train(P, fi), P$folds[[fi]]))
  brier <- function(yv, s) mean((yv - s)^2)                     # KNN fitting loss: Brier score (MSE of the score)
  kn <- list(ins = sapply(1:25, function(i) accuracy(full$y, Str[, i])), inu = sapply(1:25, function(i) auc(full$y, Str[, i])),
             inl = sapply(1:25, function(i) brier(full$y, Str[, i])),
             ho = sapply(1:25, function(i) accuracy(yho, Sho[, i])), hu = sapply(1:25, function(i) auc(yho, Sho[, i])),
             fa = lapply(1:25, function(i) sapply(1:P$K, function(fi) accuracy(folds[[fi]]$yv, Sf[[fi]][, i]))),
             fu = lapply(1:25, function(i) sapply(1:P$K, function(fi) auc(folds[[fi]]$yv, Sf[[fi]][, i]))),
             cl = sapply(1:25, function(i) seq_mean(sapply(1:P$K, function(fi) brier(folds[[fi]]$yv, Sf[[fi]][, i])))))
  kn$cv <- sapply(kn$fa, seq_mean); kn$cu <- sapply(kn$fu, seq_mean)
  kn$se <- sapply(1:25, function(i) seq_sd(kn$fa[[i]], kn$cv[i]) / sqrt(P$K))
  kn$best <- best_acc(kn$cv, rep(TRUE, 25)); kn$before <- which(K_ODD == 11); T$knn <- kn
  # Ridge or lasso for each model (lasso only if higher by more than the tie tolerance), then the CV
  # ranking after tuning: higher accuracy first, ties kept in the model order M1-M4.
  after <- c()
  for (m in c("lpm", "logit", "probit")) {
    r <- T[[paste(m, "ridge")]]; l <- T[[paste(m, "lasso")]]
    after[m] <- if (l$cv[l$best] - r$cv[r$best] > ACC_TIE) l$cv[l$best] else r$cv[r$best]
  }
  after["knn"] <- kn$cv[kn$best]
  ra <- character(0)
  for (m in CLS_MODELS) {                                     # tie-aware insertion sort
    pos <- length(ra)
    while (pos > 0 && after[m] - after[ra[pos]] > ACC_TIE) pos <- pos - 1
    ra <- append(ra, m, after = pos)
  }
  T$rank_after <- ra; T$rank_before <- CB$rank_acc
  T
}

# =========================================================================================
# 9. Run every computation (data only; no reference file has been opened yet)
# =========================================================================================
cat("replication.R - computing from the data in", FOLDER, "\n")
DS <- descriptives()
RB <- regression_benchmark()
CB <- classification_benchmark()
RT <- regression_tuning(RB)
CT <- classification_tuning(CB)
cat(sprintf("Computation finished in %.1f s. Reading the page's reference files for comparison.\n\n", proc.time()[["elapsed"]] - T0))

# =========================================================================================
# 10. Compare with the page's reference files
# =========================================================================================
JD <- read_json(fpath("descriptives.json")); JRB <- read_json(fpath("benchmark_regression.json"))
JCB <- read_json(fpath("benchmark_classification.json")); JRT <- read_json(fpath("tuning_regression.json"))
JCT <- read_json(fpath("tuning_classification.json"))
STATS <- c("n", "mean", "median", "sd", "min", "max")

# 10a. Descriptive statistics
sec <- "Descriptives (Part 1)"; D <- DS$regression; J <- JD$regression
for (v in names(D$summaries)) for (st in STATS) cmp(sec, paste(v, st), D$summaries[[v]][[st]], J$summaries[[v]][[st]])
for (cr in D$corr) cmp(sec, paste0("correlation ", cr$a, ", ", cr$b), cr$r, J$correlations[[cr$a]][[cr$b]])
cmp_exact(sec, "key input (largest |r| with price)", D$key_input, J$key_input)
for (yv in names(D$years)) cmp(sec, paste("rows in transaction year", yv), D$years[[yv]], J$transaction_year_counts[[yv]])
sec <- "Descriptives (Part 5)"; D <- DS$classification; J <- JD$classification
for (v in names(D$summaries)) for (st in STATS) cmp(sec, paste(v, st), D$summaries[[v]][[st]], J$summaries[[v]][[st]])
for (bc in D$by_class) for (st in STATS) cmp(sec, sprintf("%s %s, class %d", bc$v, st, bc$cl), bc[[st]], J$by_class[[bc$v]][[as.character(bc$cl)]][[st]])
for (cr in D$corr) cmp(sec, paste0("correlation ", cr$a, ", ", cr$b), cr$r, J$correlations[[cr$a]][[cr$b]])
for (cl in names(D$counts)) cmp(sec, paste("rows of class", cl), D$counts[[cl]], J$class_counts[[cl]])
cmp(sec, "majority-class share", D$majority, J$majority_baseline)

# 10b. Regression benchmark (Part 3)
sec <- "Regression benchmark (Part 3)"
for (m in REG_MODELS) {
  r <- RB$models[[m]]; j <- JRB$models[[m]]
  cmp(sec, paste(m, "in_sample_rmse"), r$in_sample, j$in_sample_rmse); cmp(sec, paste(m, "cv_rmse"), r$cv, j$cv_rmse)
  cmp(sec, paste(m, "cv_se"), r$se, j$cv_se); cmp(sec, paste(m, "holdout_rmse"), r$holdout, j$holdout_rmse)
  cmp_list(sec, paste(m, "fold RMSE"), r$folds, j$fold_rmse)
  if (!is.null(j$coefficients)) cmp_list(sec, paste(m, "coefficient"), r$fit$coef, j$coefficients)
  cmp_list(sec, paste(m, "scaler mean"), r$fit$mean, j$scaler$mean); cmp_list(sec, paste(m, "scaler SD"), r$fit$sd, j$scaler$sd)
  if (m == "spline") { cmp_list(sec, "spline knot (raw meters)", r$fit$knots_raw, j$knots_raw); cmp_list(sec, "spline knot (z)", r$fit$knots_z, j$knots_z) }
  if (m == "linear") cmp_list(sec, "linear raw-unit coefficient", r$fit$raw_coef, j$raw_unit_coefficients)
}
cmp_exact(sec, "strict-minimum degree", RB$strict, JRB$selection$strict_min_degree)
cmp_exact(sec, "one-SE degree (selected)", RB$one_se, JRB$selection$one_se_degree)
cmp(sec, "one-SE threshold", RB$threshold, JRB$selection$one_se_threshold)
cmp_exact(sec, "finalists", txt(RB$finalists), txt(JRB$finalists))
cmp_exact(sec, "ranking by CV RMSE", txt(RB$ranking), txt(JRB$ranking_by_cv))
cmp_exact(sec, "within one SE of the best", txt(RB$close), txt(JRB$within_one_se_of_best))

# 10c. Classification benchmark (Part 7)
sec <- "Classification benchmark (Part 7)"
for (m in CLS_MODELS) {
  r <- CB$models[[m]]; j <- JCB$models[[m]]
  pairs <- list(c("in_acc", "in_sample_accuracy"), c("cv_acc", "cv_accuracy"), c("se", "cv_accuracy_se"), c("ho_acc", "holdout_accuracy"),
                c("in_auc", "in_sample_auc"), c("cv_auc", "cv_auc"), c("ho_auc", "holdout_auc"))
  for (pp in pairs) cmp(sec, paste(m, pp[2]), r[[pp[1]]], j[[pp[2]]])
  cmp_list(sec, paste(m, "fold accuracy"), r$fold_acc, j$fold_accuracy); cmp_list(sec, paste(m, "fold AUC"), r$fold_auc, j$fold_auc)
  cmp_list(sec, paste(m, "scaler mean"), r$fit$F$mean, j$scaler$mean); cmp_list(sec, paste(m, "scaler SD"), r$fit$F$sd, j$scaler$sd)
  if (m != "knn") cmp_list(sec, paste(m, "coefficient"), r$fit$beta, j$coefficients)
  if (m %in% c("logit", "probit")) { cmp(sec, paste(m, "log-likelihood"), r$fit$loglik, j$loglik); cmp_exact(sec, paste(m, "converged (full and folds)"), r$converged, j$converged) }
  for (q in c("TN", "FP", "FN", "TP", "sensitivity", "specificity"))                 # holdout confusion matrix at 0.5
    cmp(sec, paste(m, "holdout", q, "(threshold 0.5)"), r$confusion[[q]], j$holdout_confusion_at_0_5[[q]])
}
b <- CB$baseline; jb <- JCB$baseline
cmp_exact(sec, "baseline majority class", b$majority, jb$majority_class); cmp_exact(sec, "training counts (0, 1)", txt(b$counts), txt(jb$training_counts_0_1))
cmp(sec, "baseline in_sample_accuracy", b$in_acc, jb$in_sample_accuracy); cmp(sec, "baseline cv_accuracy", b$cv_acc, jb$cv_accuracy)
cmp(sec, "baseline holdout_accuracy", b$ho_acc, jb$holdout_accuracy)
for (k2 in names(CB$oor)) cmp(sec, paste("LPM scores out of [0, 1]:", k2), CB$oor[[k2]], JCB$lpm_out_of_range[[k2]])
cmp_exact(sec, "selected by CV accuracy", CB$selected, JCB$selected_by_cv_accuracy)
cmp_exact(sec, "ranking by CV accuracy", txt(CB$rank_acc), txt(JCB$ranking_by_cv_accuracy))
cmp_exact(sec, "ranking by CV AUC", txt(CB$rank_auc), txt(JCB$ranking_by_cv_auc))

# 10d. Regression tuning (Part 4): summary table and every grid value
sec <- "Regression tuning summary (Part 4)"
cmp_exact(sec, "selected polynomial degree", RT$degree, JRT$selected_polynomial_degree)
for (i in seq_along(RT$rows)) {
  r <- RT$rows[[i]]; j <- JRT$summary[[i]]; lab <- gsub("\u03bb", "lambda", paste0(j$model, ": ", j$tuned))
  cmp(sec, paste(lab, "- tuned value"), r$value, j$tuned_value)          # the exact grid index is checked below
  cmp(sec, paste(lab, "- cv_rmse_before"), r$cvB, j$cv_rmse_before); cmp(sec, paste(lab, "- cv_rmse_after"), r$cvA, j$cv_rmse_after)
  cmp(sec, paste(lab, "- holdout_rmse_before"), r$hoB, j$holdout_rmse_before); cmp(sec, paste(lab, "- holdout_rmse_after"), r$hoA, j$holdout_rmse_after)
  cmp_exact(sec, paste(lab, "- improved on holdout"), r$improved, j$improved_on_holdout)
}
cmp_exact(sec, "ranking by CV before", txt(RT$rank_before), txt(JRT$ranking_by_cv_before))
cmp_exact(sec, "ranking by CV after", txt(RT$rank_after), txt(JRT$ranking_by_cv_after))
cmp_exact(sec, "ranking changed", !identical(RT$rank_before, RT$rank_after), JRT$ranking_changed)
for (grp in c("poly", "linear")) for (kind in c("ridge", "lasso")) {
  jg <- if (grp == "poly") "polynomial" else "linear"; t <- RT[[grp]][[kind]]; j <- JRT[[jg]][[kind]]
  g <- paste("Regression tuning grid:", jg, kind)
  cmp_exact(sec, paste(jg, kind, "tuned lambda grid index"), t$best - 1, j$tuned_index)
  for (i in 1:50) {
    lb <- sprintf("lambda[%d]", i - 1)
    cmp(g, paste(lb, "in-sample RMSE"), t$ins[i], j$in_sample_rmse[[i]]); cmp(g, paste(lb, "CV RMSE"), t$cv[i], j$cv_rmse[[i]])
    cmp(g, paste(lb, "CV SE"), t$se[i], j$cv_se[[i]]); cmp(g, paste(lb, "holdout RMSE"), t$ho[i], j$holdout_rmse_reported_only[[i]])
    cmp(g, paste(lb, "intercept"), t$b0[i], j$intercept[[i]]); cmp_list(g, paste(lb, "coefficient"), t$coef[[i]], j$coefficients[[i]])
    cmp_list(g, paste(lb, "fold RMSE"), t$fold[[i]], j$fold_rmse[[i]])
  }
}
for (grp in c("spline", "knn")) {
  t <- RT[[grp]]; j <- JRT[[grp]]; g <- paste("Regression tuning grid:", grp)
  cmp_exact(sec, paste(grp, "tuned value"), t$values[t$best], j$tuned_value)
  cmp_list(g, "in-sample RMSE", t$ins, j$in_sample_rmse); cmp_list(g, "CV RMSE", t$cv, j$cv_rmse); cmp_list(g, "holdout RMSE", t$ho, j$holdout_rmse_reported_only)
  cmp_list(g, "CV SE", t$se, j$cv_se)
  for (i in seq_along(t$fold)) cmp_list(g, paste(grp, "value", t$values[i], "fold RMSE"), t$fold[[i]], j$fold_rmse[[i]])
}

# 10e. Classification tuning (Part 8): summary table and every grid value
sec <- "Classification tuning summary (Part 8)"
keys <- c("lpm ridge", "lpm lasso", "logit ridge", "logit lasso", "probit ridge", "probit lasso", "knn")
for (i in seq_along(keys)) {
  t <- CT[[keys[i]]]; j <- JCT$summary[[i]]; a <- t$best; b0 <- if (keys[i] == "knn") t$before else 1
  lab <- gsub("\u03bb", "lambda", paste0(j$model, ": ", j$tuned))
  val <- if (keys[i] == "knn") K_ODD[a] else LAMBDAS[a]
  cmp(sec, paste(lab, "- tuned value"), val, j$tuned_value)              # the exact grid index is checked below
  cmp(sec, paste(lab, "- cv_accuracy_before"), t$cv[b0], j$cv_accuracy_before); cmp(sec, paste(lab, "- cv_accuracy_after"), t$cv[a], j$cv_accuracy_after)
  cmp(sec, paste(lab, "- cv_auc_before"), t$cu[b0], j$cv_auc_before); cmp(sec, paste(lab, "- cv_auc_after"), t$cu[a], j$cv_auc_after)
  cmp(sec, paste(lab, "- holdout_accuracy_before"), t$ho[b0], j$holdout_accuracy_before); cmp(sec, paste(lab, "- holdout_accuracy_after"), t$ho[a], j$holdout_accuracy_after)
  cmp(sec, paste(lab, "- holdout_auc_before"), t$hu[b0], j$holdout_auc_before); cmp(sec, paste(lab, "- holdout_auc_after"), t$hu[a], j$holdout_auc_after)
  imp <- if (a == b0) "No change (tuned value equals the Part 7 setting)" else if (t$ho[a] > t$ho[b0]) "Yes" else if (t$ho[a] < t$ho[b0]) "No" else "No change in accuracy"
  cmp_exact(sec, paste(lab, "- holdout improved"), imp, j$holdout_improved)
}
cmp_exact(sec, "ranking by CV accuracy before", txt(CT$rank_before), txt(JCT$ranking_by_cv_accuracy_before))
cmp_exact(sec, "ranking by CV accuracy after", txt(CT$rank_after), txt(JCT$ranking_by_cv_accuracy_after))
cmp_exact(sec, "ranking changed", !identical(CT$rank_before, CT$rank_after), JCT$ranking_changed)
cmp_exact(sec, "all penalized fits converged", all(sapply(keys[1:6], function(k) all(CT[[k]]$ok))), JCT$all_fits_converged)
for (key in keys[1:6]) {
  mk <- strsplit(key, " ")[[1]]; t <- CT[[key]]; j <- JCT[[mk[1]]][[mk[2]]]; g <- paste("Classification tuning grid:", key)
  cmp_exact(sec, paste(key, "tuned lambda grid index"), t$best - 1, j$tuned_index)
  for (i in 1:50) {
    lb <- sprintf("lambda[%d]", i - 1)
    cmp(g, paste(lb, "in-sample accuracy"), t$ins[i], j$in_sample_accuracy[[i]]); cmp(g, paste(lb, "CV accuracy"), t$cv[i], j$cv_accuracy[[i]])
    cmp(g, paste(lb, "CV AUC"), t$cu[i], j$cv_auc[[i]]); cmp(g, paste(lb, "holdout accuracy"), t$ho[i], j$holdout_accuracy_reported_only[[i]])
    cmp(g, paste(lb, "holdout AUC"), t$hu[i], j$holdout_auc_reported_only[[i]])
    cmp(g, paste(lb, "CV accuracy SE"), t$se[i], j$cv_accuracy_se[[i]]); cmp(g, paste(lb, "in-sample AUC"), t$inu[i], j$in_sample_auc[[i]])
    cmp_list(g, paste(lb, "fold accuracy"), t$fa[[i]], j$fold_accuracy[[i]]); cmp_list(g, paste(lb, "fold AUC"), t$fu[[i]], j$fold_auc[[i]])
    cmp(g, paste(lb, "in-sample loss"), t$inl[i], j$in_sample_loss[[i]]); cmp(g, paste(lb, "CV loss"), t$cl[i], j$cv_loss[[i]])
    cmp(g, paste(lb, "intercept"), t$coef[[i]][1], j$intercept[[i]]); cmp_list(g, paste(lb, "slope"), t$coef[[i]][-1], j$coefficients[[i]])
  }
}
t <- CT$knn; j <- JCT$knn; g <- "Classification tuning grid: knn"
cmp_exact(sec, "KNN tuned k", K_ODD[t$best], j$tuned_value)
cmp_list(g, "in-sample accuracy", t$ins, j$in_sample_accuracy); cmp_list(g, "CV accuracy", t$cv, j$cv_accuracy); cmp_list(g, "CV AUC", t$cu, j$cv_auc)
cmp_list(g, "holdout accuracy", t$ho, j$holdout_accuracy_reported_only); cmp_list(g, "holdout AUC", t$hu, j$holdout_auc_reported_only)
cmp_list(g, "CV accuracy SE", t$se, j$cv_accuracy_se); cmp_list(g, "in-sample AUC", t$inu, j$in_sample_auc)
cmp_list(g, "in-sample Brier loss", t$inl, j$in_sample_brier); cmp_list(g, "CV Brier loss", t$cl, j$cv_brier)
for (i in 1:25) { cmp_list(g, paste("k =", K_ODD[i], "fold accuracy"), t$fa[[i]], j$fold_accuracy[[i]]); cmp_list(g, paste("k =", K_ODD[i], "fold AUC"), t$fu[[i]], j$fold_auc[[i]]) }

# =========================================================================================
# 11. Report: every table row, summaries of the grids, every flag; full table to CSV
# =========================================================================================
out <- data.frame(section = CMP$section, item = CMP$item, calculated = CMP$calc, page = CMP$page, difference = CMP$diff,
                  rel_difference = CMP$rel, rule = CMP$rule, flag = CMP$flag, stringsAsFactors = FALSE)
write.csv(out, fpath("replication_comparison_R.csv"), row.names = FALSE)
is_grid <- grepl("tuning grid", out$section)
cell <- function(s, w) { s <- if (nchar(s) > w) paste0(substr(s, 1, w - 3), "...") else s; formatC(s, width = w) }
for (s in unique(out$section[!is_grid])) {
  part <- out[out$section == s, ]
  cat(strrep("=", 128), "\n", s, "\n", strrep("=", 128), "\n", sep = "")
  cat(sprintf("%-62s %20s %20s %10s  %s\n", "quantity", "calculated", "page", "difference", "flag"))
  for (i in seq_len(nrow(part))) {
    d <- if (is.na(part$difference[i])) "" else sprintf("%.2e", part$difference[i])
    cat(sprintf("%-62s %s %s %10s  %s\n", substr(part$item[i], 1, 62), cell(part$calculated[i], 20), cell(part$page[i], 20), d, part$flag[i]))
  }
  cat("\n")
}
cat(strrep("=", 128), "\nTuning grids: every lambda / knot / k value (full detail in the CSV)\n", strrep("=", 128), "\n", sep = "")
cat(sprintf("%-46s %7s %18s %18s %8s\n", "grid", "values", "max |difference|", "max rel. diff.", "flagged"))
for (s in unique(out$section[is_grid])) {
  part <- out[out$section == s, ]
  cat(sprintf("%-46s %7d %18.3e %18.3e %8d\n", s, nrow(part), max(abs(part$difference), na.rm = TRUE), max(part$rel_difference, na.rm = TRUE), sum(part$flag == "FLAG")))
}
flags <- out[out$flag == "FLAG", ]
cat("\n", strrep("=", 100), "\n", sep = "")
cat(sprintf("Compared %d values (%d exact, %d expected zeros with |calc| <= %g, the rest within relative %g).\n",
            nrow(out), sum(out$rule == "exact"), sum(out$rule == "abs"), ATOL, RTOL))
cat(sprintf("Largest relative difference: %.2e.  Flagged: %d.\n", max(out$rel_difference, na.rm = TRUE), nrow(flags)))
for (i in seq_len(nrow(flags))) cat(sprintf("FLAG  %s | %s | calculated %s | page %s | difference %s\n", flags$section[i], flags$item[i], flags$calculated[i], flags$page[i],
                                            if (is.na(flags$difference[i])) "differs" else sprintf("%.2e", flags$difference[i])))
cat(sprintf("Full comparison written to %s.  Total time %.1f s.\n", fpath("replication_comparison_R.csv"), proc.time()[["elapsed"]] - T0))
