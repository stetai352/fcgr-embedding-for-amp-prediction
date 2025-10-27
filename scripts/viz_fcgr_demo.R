suppressPackageStartupMessages({ library(kaos); library(readr) })

dir.create("outputs/plots_batch", showWarnings = FALSE, recursive = TRUE)
df <- read_csv("data.csv")  # adjust path if needed

RES <- 32
SF  <- NA  # NA => kaos default; set e.g. 0.5 to match Python run

aa <- strsplit("ACDEFGHIKLMNPQRSTVWY","")[[1]]
sanitize <- function(s) gsub("[^A-Za-z0-9_-]", "_", s)

for (i in seq_len(nrow(df))) {
  seq_prot <- gsub(sprintf("[^%s]", paste0(aa, collapse="")), "", df$Sequence[i])
  if (nchar(seq_prot) == 0) next

  chars <- strsplit(seq_prot, "")[[1]]
  obj <- if (is.na(SF)) cgr(chars, seq.base="AMINO", res=RES) else cgr(chars, seq.base="AMINO", res=RES, sf=SF)

  base_name <- if (!is.na(df$ID[i])) df$ID[i] else if (!is.na(df$Name[i])) df$Name[i] else paste0("row", i)
  base_safe <- sanitize(as.character(base_name))
  
  png(sprintf("outputs/plots_batch/%s_CGR_res%02d_sf%s.png", base_safe, RES, ifelse(is.na(SF), "default", gsub("\\.", "", as.character(SF)))), width=1000, height=1000)
  cgr.plot(obj, mode="points", corners=TRUE, labels=TRUE); dev.off()

  png(sprintf("outputs/plots_batch/%s_FCGR_res%02d_sf%s.png", base_safe, RES, ifelse(is.na(SF), "default", gsub("\\.", "", as.character(SF)))), width=1000, height=1000)
  cgr.plot(obj, mode="matrix"); dev.off()
}
