library(minfi)
dir.create("data/idats", showWarnings = FALSE)
dir.create("processed", showWarnings = FALSE)
untar("data/GSE165180_RAW.tar", exdir = "data/idats")

# GSM ids of the GSE165179 arrays, taken from its series matrix
sm <- readLines("data/GSE165179_series_matrix.txt")
line <- sm[grepl("^!Sample_geo_accession", sm)]
gsm <- gsub('"', "", strsplit(line, "\t")[[1]][-1])
cat("GSE165179 samples:", length(gsm), "\n")

# unzip only those files
for (g in gsm) {
  fs <- list.files("data/idats", pattern = paste0("^", g, "_.*idat.gz$"), full.names = TRUE)
  for (f in fs) R.utils::gunzip(f, overwrite = TRUE, remove = TRUE)
}
grn <- list.files("data/idats", pattern = "_Grn.idat$", full.names = TRUE)
grn <- grn[sub("_.*", "", basename(grn)) %in% gsm]
basenames <- sub("_Grn.idat$", "", grn)
cat("IDAT pairs found:", length(basenames), "\n")

rg <- read.metharray(basenames, force = TRUE)
mset <- preprocessNoob(rg)
beta <- getBeta(mset)
colnames(beta) <- sub("_.*", "", colnames(beta))   # keep the GSM id
saveRDS(beta, "processed/gse165179_beta_noob.rds")
data.table::fwrite(data.table::as.data.table(beta, keep.rownames = "ID_REF"),
                   "processed/gse165179_beta_noob.csv")
cat("beta matrix:", dim(beta), "\n")