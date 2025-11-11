#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(kaos)
  library(jsonlite)
  library(readr)
})
# TODO: Eindeutige Nomenklatur, der Datei, damit wir Duplikate nicht mehrfach aufführen und somit mehr gewichten
# -------- args --------
args <- commandArgs(trailingOnly = TRUE)
kv <- if (length(args)) strsplit(args, "=", fixed = TRUE) else list()
arg <- function(key, default = NULL) { for (p in kv) if (length(p) == 2 && p[[1]] == key) return(p[[2]]); default }

datadir    <- arg("datadir", "data")          # folder with *.json
res        <- as.integer(arg("res", "32"))    # 16/32/64...
sf_raw     <- arg("sf",  "default")           # "default" or numeric like 0.5
sf_val     <- if (sf_raw == "default") NA else as.numeric(sf_raw)
max_n_raw  <- arg("max_n", "10000")             # 0 = all
max_n      <- suppressWarnings(as.integer(max_n_raw)); if (is.na(max_n)) max_n <- 500

# -------- I/O --------
dir_base <- file.path("outputs", "fcgr")
sf_tag   <- if (is.na(sf_val)) "default" else gsub("\\.", "", as.character(sf_val))
dir_imgs <- file.path(dir_base, sprintf("img_res%02d_sf%s", res, sf_tag))
dir_mats <- file.path(dir_base, sprintf("mat_res%02d_sf%s", res, sf_tag))
dir.create(dir_imgs, recursive = TRUE, showWarnings = FALSE)
dir.create(dir_mats, recursive = TRUE, showWarnings = FALSE)

# -------- helpers --------
aa <- strsplit("ACDEFGHIKLMNPQRSTVWY","")[[1]]
sanitize <- function(s) gsub("[^A-Za-z0-9_-]", "_", s)
open_png <- function(path, w = 1000, h = 1000) {
  if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png(path, width = w, height = h, units = "px")
  else png(path, width = w, height = h, type = "cairo")
}

# -------- find JSON --------
json_files <- list.files(datadir, pattern = "\\.json$", full.names = TRUE)
if (length(json_files) == 0) stop("No JSON files found in ", datadir)
message("Found ", length(json_files), " JSON file(s): ", paste(basename(json_files), collapse = ", "))

# -------- main --------
manifest <- list()
total_processed <- 0

# Pre-compute total work for progress bar
total_rows <- 0L
for (jf in json_files) {
  jo <- jsonlite::fromJSON(jf, flatten = TRUE)
  if (!("data" %in% names(jo))) next
  total_rows <- total_rows + nrow(as.data.frame(jo$data))
}
target_total <- if (max_n > 0) min(max_n, total_rows) else total_rows
pb <- utils::txtProgressBar(min = 0, max = target_total, style = 3)

for (json_path in json_files) {
  message("\nReading JSON: ", json_path)
  jo <- jsonlite::fromJSON(json_path, flatten = TRUE)
  if (!("data" %in% names(jo))) { warning("JSON missing 'data': ", json_path); next }
  df <- as.data.frame(jo$data, stringsAsFactors = FALSE)

  if (!("sequence" %in% names(df))) { warning("No 'sequence' in ", json_path); next }
  id_col <- if ("sequence_id" %in% names(df)) "sequence_id" else "row_index"
  df$row_index <- seq_len(nrow(df))

  n_rows <- nrow(df)
  take <- if (max_n > 0) min(max_n - total_processed, n_rows) else n_rows
  if (take <= 0) break
  df <- df[seq_len(take), , drop = FALSE]

  for (i in seq_len(nrow(df))) {
    if (max_n > 0 && total_processed >= max_n) break

    seq_raw <- as.character(df$sequence[i])
    if (is.na(seq_raw) || nchar(seq_raw) == 0) { total_processed <- total_processed + 1; utils::setTxtProgressBar(pb, total_processed); next }

    # keep only standard 20 AA letters
    seq_prot <- gsub(sprintf("[^%s]", paste0(aa, collapse="")), "", toupper(seq_raw))
    if (nchar(seq_prot) == 0) { total_processed <- total_processed + 1; utils::setTxtProgressBar(pb, total_processed); next }

    chars <- strsplit(seq_prot, "")[[1]]
    obj <- if (is.na(sf_val)) cgr(chars, seq.base = "AMINO", res = res) else cgr(chars, seq.base = "AMINO", res = res, sf = sf_val)

    base_name <- if (id_col %in% names(df) && !is.na(df[[id_col]][i])) as.character(df[[id_col]][i]) else paste0("row", i)
    base_safe <- sanitize(base_name)

    # matrix
    mat_path <- file.path(dir_mats, paste0(base_safe, ".rds"))
    saveRDS(obj$matrix, mat_path)

    # heatmap
    img_file <- file.path(dir_imgs, paste0(base_safe, ".png"))
    ok <- TRUE
    tryCatch({
      open_png(img_file)
      print(cgr.plot(obj, mode = "matrix"))
      dev.off()
    }, error = function(e) {
      ok <<- FALSE
      if (length(dev.list()) > 0) dev.off()
      warning("Failed PNG for ", base_safe, ": ", e$message)
    })
    if (ok && !file.exists(img_file)) warning("PNG not found after write: ", img_file)

    manifest[[length(manifest)+1]] <- data.frame(
      source_file = basename(json_path),
      row_index   = i,
      name        = base_name,
      seq_len     = nchar(seq_prot),
      img_path    = img_file,
      mat_path    = mat_path,
      stringsAsFactors = FALSE
    )

    total_processed <- total_processed + 1
    utils::setTxtProgressBar(pb, total_processed)
    if (total_processed >= target_total) break
  }
  if (total_processed >= target_total) break
}
close(pb)

man_df <- if (length(manifest)) do.call(rbind, manifest) else data.frame()
man_path <- file.path(dir_base, sprintf("manifest_res%02d_sf%s.csv", res, sf_tag))
readr::write_csv(man_df, man_path)

message("\nDone.\nProcessed entries: ", total_processed,
        "\nImages: ", dir_imgs,
        "\nMatrices: ", dir_mats,
        "\nManifest: ", man_path)
