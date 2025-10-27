#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(jsonlite)
  library(readr)
  library(dplyr)
  library(xgboost)
})

# ----- Args -----
args <- commandArgs(trailingOnly = TRUE)
kv <- if (length(args)) strsplit(args, "=", fixed = TRUE) else list()
arg <- function(key, default = NULL) { for (p in kv) if (length(p) == 2 && p[[1]] == key) return(p[[2]]); default }

json_path <- arg("json", "data/compass_data.json")
manifest  <- arg("manifest", "outputs/fcgr/manifest_res32_sfdefault.csv")
out_dir   <- arg("out", "outputs/pu")
res       <- as.integer(arg("res", "32"))
q_rn      <- as.numeric(arg("q_rn", "0.05"))

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ----- 1) JSON lesen & Labels -----
message("Lese JSON: ", json_path)
jo <- jsonlite::fromJSON(json_path, flatten = TRUE)
stopifnot("data" %in% names(jo))
df <- as.data.frame(jo$data, stringsAsFactors = FALSE)

norm_activity <- function(x) {
  if (is.null(x) || length(x) == 0) return("")
  if (is.list(x)) x <- unlist(x, use.names = FALSE)
  x <- paste(x, collapse = ";")
  tolower(x)
}
pos_keywords <- c("antibacterial", "antimicrobial", "antibiotic", "bacteriocin", "lantibiotic")
is_pos_activity <- function(txt) any(grepl(paste(pos_keywords, collapse="|"), txt, ignore.case = TRUE))

df$activity_norm <- vapply(df$activity, norm_activity, character(1))
df$label_init <- ifelse(vapply(df$activity_norm, is_pos_activity, logical(1)), 1L, NA_integer_)
stopifnot("sequence_id" %in% names(df))
labels <- df[, c("sequence_id","label_init")]
colnames(labels) <- c("id", "label_init")

# ----- 2) Manifest laden & matchen -----
message("Lese Manifest: ", manifest)
man <- readr::read_csv(manifest, show_col_types = FALSE)
man$id <- sub("\\.rds$", "", basename(man$mat_path))
man <- man %>% left_join(labels, by = "id")

n_all <- nrow(man)
n_lab_pos <- sum(!is.na(man$label_init) & man$label_init == 1L)
n_unl <- sum(is.na(man$label_init))
message("Gefunden: ", n_all, " Einträge im Manifest (", n_lab_pos, " positiv, ", n_unl, " unlabeled)")

if (n_lab_pos == 0) stop("Keine positiven Labels im JSON gefunden.")

# ----- 3) FCGR laden & flatten -----
load_fcgr_vec <- function(p) as.numeric(readRDS(p))
X <- t(vapply(man$mat_path, load_fcgr_vec, numeric(res*res)))
colnames(X) <- paste0("p", seq_len(ncol(X)))
dat <- cbind(data.frame(id = man$id), as.data.frame(X, check.names = FALSE))
dat <- dat %>% left_join(man[, c("id","label_init")], by = "id")

# Hilfsfunktion: Feature-Spalten finden (alle, die mit "p" beginnen)
feat_cols <- function(df_) grep("^p", names(df_), value = TRUE)

# ----- 4) P und U -----
P <- dat %>% filter(label_init == 1L)
U <- dat %>% filter(is.na(label_init))
if (nrow(U) == 0) stop("Kein Unlabeled-Set vorhanden – PU nicht sinnvoll.")

# ----- 5) Initiales Scoring P vs. (Subsample aus U) -----
set.seed(7)
n_decoy <- min(nrow(P) * 2, nrow(U))
Decoy <- U %>% slice_sample(n = n_decoy)
Decoy$y <- 0L
P$y <- 1L

X0 <- rbind(P, Decoy)
y0 <- X0$y
Xmat0 <- as.matrix(X0[, feat_cols(X0), drop = FALSE])
d0 <- xgb.DMatrix(Xmat0, label = y0)

m0 <- xgb.train(
  params = list(objective = "binary:logistic", eval_metric = "auc",
                max_depth = 4, eta = 0.1, subsample = 0.8, colsample_bytree = 0.8),
  data = d0, nrounds = 300, verbose = 0
)

# ----- 6) Reliable Negatives aus U -----
XU <- as.matrix(U[, feat_cols(U), drop = FALSE])
sU <- predict(m0, xgb.DMatrix(XU))
thr <- as.numeric(quantile(sU, q_rn))
RN <- U[sU <= thr, , drop = FALSE]
RN_ids <- RN$id
readr::write_lines(RN_ids, file.path(out_dir, "RN_ids.txt"))
message("RN gewählt: ", length(RN_ids), " (Quantil ", q_rn, ", Schwelle ", signif(thr, 4), ")")

# ----- 7) Splits P vs. RN -----
set.seed(123)
P_ids <- P$id
all_ids <- c(P_ids, RN_ids)
all_lab <- c(rep(1L, length(P_ids)), rep(0L, length(RN_ids)))

idx <- sample.int(length(all_ids))
n <- length(all_ids)
i_test <- idx[seq_len(round(0.20*n))]
i_val  <- idx[(round(0.20*n)+1):round(0.35*n)]
i_train<- idx[(round(0.35*n)+1):n]

mk_split <- function(i) data.frame(id = all_ids[i], label = all_lab[i])
readr::write_csv(mk_split(i_train), file.path(out_dir, "train_ids.csv"))
readr::write_csv(mk_split(i_val),   file.path(out_dir, "val_ids.csv"))
readr::write_csv(mk_split(i_test),  file.path(out_dir, "test_ids.csv"))

# ----- 8) Scores (Monitoring) -----
XALL <- as.matrix(dat[, feat_cols(dat), drop = FALSE])
scores <- predict(m0, xgb.DMatrix(XALL))
out_scores <- dat %>% transmute(id, label_init = ifelse(is.na(label_init), NA, as.integer(label_init)), score_init = scores)
readr::write_csv(out_scores, file.path(out_dir, "pu_scores.csv"))

message("Fertig. Dateien in: ", out_dir,
        "\n  RN_ids.txt",
        "\n  train_ids.csv / val_ids.csv / test_ids.csv",
        "\n  pu_scores.csv")
