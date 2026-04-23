# Proper CFA with WLSMV estimator via R's lavaan
# This is the analysis every reviewer demanded: bounded-score-appropriate estimation
# Uses polychoric correlations internally (WLSMV handles ordered data)

library(lavaan)

# Load data
df <- read.csv("data/helmet_clean.csv", check.names=FALSE)

# Identify sub-task columns
task_cols <- grep("__", names(df), value=TRUE)
task_cols <- task_cols[!grepl("Category averages", task_cols)]

# Clean column names for lavaan (no spaces, parens, hyphens)
clean_name <- function(x) {
  parts <- strsplit(x, "__")[[1]]
  cat_map <- c(
    "Recall"="Rec",
    "Retrieval-augmented generation (RAG)"="RAG",
    "Generation with citation (Cite)"="Cite",
    "Passage Re-ranking"="ReR",
    "In-context learning (ICL)"="ICL",
    "Long-document QA"="LQA",
    "Summarization"="Sum"
  )
  cat_short <- cat_map[parts[1]]
  if (is.na(cat_short)) cat_short <- substr(parts[1], 1, 3)
  task <- substr(parts[2], 1, 18)
  task <- gsub("[^A-Za-z0-9]", "", task)
  paste0(cat_short, "_", task)
}

new_names <- sapply(task_cols, clean_name)
for (i in seq_along(task_cols)) {
  names(df)[names(df) == task_cols[i]] <- new_names[i]
}
items <- unname(new_names)

# Filter to 128K and drop sparse rows
df128 <- df[df[["Input length (L)"]] == 131072, ]
df128 <- df128[rowSums(!is.na(df128[items])) >= 20, ]
cat("N =", nrow(df128), "models at 128K\n")
cat("Items:", length(items), "\n\n")

# Convert to numeric and impute remaining NAs with column means
for (col in items) {
  df128[[col]] <- as.numeric(df128[[col]])
  df128[[col]][is.na(df128[[col]])] <- mean(df128[[col]], na.rm=TRUE)
}

# Build item-to-category mapping
get_cat <- function(x) strsplit(x, "_")[[1]][1]
cats <- sapply(items, get_cat)

F1_cats <- c("Rec", "RAG", "ICL", "LQA")
F2_cats <- c("Cite", "ReR", "Sum")
f1_items <- items[cats %in% F1_cats]
f2_items <- items[cats %in% F2_cats]

# Also define 3-factor split
f1_3f <- items[cats %in% c("Rec", "RAG", "ReR")]
f2_3f <- items[cats %in% c("ICL")]
f3_3f <- items[cats %in% c("Cite", "Sum", "LQA")]

# Define CFA models
m1_spec <- paste0("g =~ ", paste(items, collapse=" + "))

m2_spec <- paste0(
  "Retrieve =~ ", paste(f1_items, collapse=" + "), "\n",
  "Generate =~ ", paste(f2_items, collapse=" + ")
)

# 7-factor
unique_cats <- unique(cats)
m3_lines <- c()
for (ct in unique_cats) {
  ct_items <- items[cats == ct]
  if (length(ct_items) >= 1) {
    m3_lines <- c(m3_lines, paste0(ct, " =~ ", paste(ct_items, collapse=" + ")))
  }
}
m3_spec <- paste(m3_lines, collapse="\n")

# 3-factor
m4_spec <- paste0(
  "Retrieve =~ ", paste(f1_3f, collapse=" + "), "\n",
  "PatternMatch =~ ", paste(f2_3f, collapse=" + "), "\n",
  "Generate =~ ", paste(f3_3f, collapse=" + ")
)

# Fit with multiple estimators
data_for_cfa <- df128[items]

results <- data.frame()

for (model_name in c("M1_1factor", "M2_2factor", "M3_7factor", "M4_3factor")) {
  spec <- switch(model_name,
    M1_1factor = m1_spec,
    M2_2factor = m2_spec,
    M3_7factor = m3_spec,
    M4_3factor = m4_spec
  )

  for (est in c("ML", "MLR", "WLSMV", "ULSMV")) {
    tryCatch({
      fit <- cfa(spec, data=data_for_cfa, estimator=est)
      fm <- fitMeasures(fit, c("chisq", "df", "cfi", "tli", "rmsea", "srmr"))

      row <- data.frame(
        model = model_name,
        estimator = est,
        chisq = as.numeric(fm["chisq"]),
        df = as.numeric(fm["df"]),
        CFI = as.numeric(fm["cfi"]),
        TLI = as.numeric(fm["tli"]),
        RMSEA = as.numeric(fm["rmsea"]),
        SRMR = as.numeric(fm["srmr"])
      )
      results <- rbind(results, row)

      cat(sprintf("  %s | %s: CFI=%.3f TLI=%.3f RMSEA=%.3f SRMR=%.3f chi2=%.0f df=%.0f\n",
                  model_name, est, row$CFI, row$TLI, row$RMSEA, row$SRMR, row$chisq, row$df))
    }, error=function(e) {
      cat(sprintf("  %s | %s: FAILED (%s)\n", model_name, est, conditionMessage(e)))
    })
  }
}

# Save results
write.csv(results, "data/lavaan_cfa_results.csv", row.names=FALSE)
cat("\n→ data/lavaan_cfa_results.csv\n")

# Print comparison table
cat("\n========================================\n")
cat("COMPARISON: ML vs WLSMV\n")
cat("========================================\n")
for (mn in unique(results$model)) {
  ml_row <- results[results$model == mn & results$estimator == "ML", ]
  wlsmv_row <- results[results$model == mn & results$estimator == "WLSMV", ]
  if (nrow(ml_row) > 0 && nrow(wlsmv_row) > 0) {
    cat(sprintf("\n%s:\n", mn))
    cat(sprintf("  ML:    CFI=%.3f  RMSEA=%.3f\n", ml_row$CFI, ml_row$RMSEA))
    cat(sprintf("  WLSMV: CFI=%.3f  RMSEA=%.3f\n", wlsmv_row$CFI, wlsmv_row$RMSEA))
    cat(sprintf("  ΔCFI: %+.3f  ΔRMSEA: %+.3f\n", wlsmv_row$CFI - ml_row$CFI, wlsmv_row$RMSEA - ml_row$RMSEA))
  }
}

# Also run on pooled N=315
cat("\n\n========================================\n")
cat("POOLED (N=315, all input lengths) — WLSMV\n")
cat("========================================\n")

df_pool <- df[rowSums(!is.na(df[items])) >= 20, ]
for (col in items) {
  df_pool[[col]] <- as.numeric(df_pool[[col]])
  df_pool[[col]][is.na(df_pool[[col]])] <- mean(df_pool[[col]], na.rm=TRUE)
}
cat("Pooled N =", nrow(df_pool), "\n")

data_pool <- df_pool[items]

for (model_name in c("M1_1factor", "M2_2factor", "M3_7factor", "M4_3factor")) {
  spec <- switch(model_name,
    M1_1factor = m1_spec,
    M2_2factor = m2_spec,
    M3_7factor = m3_spec,
    M4_3factor = m4_spec
  )
  tryCatch({
    fit <- cfa(spec, data=data_pool, estimator="WLSMV")
    fm <- fitMeasures(fit, c("chisq", "df", "cfi", "tli", "rmsea", "srmr"))
    cat(sprintf("  %s | WLSMV: CFI=%.3f TLI=%.3f RMSEA=%.3f SRMR=%.3f\n",
                model_name, fm["cfi"], fm["tli"], fm["rmsea"], fm["srmr"]))

    row <- data.frame(
      model = paste0(model_name, "_pooled"),
      estimator = "WLSMV",
      chisq = as.numeric(fm["chisq"]),
      df = as.numeric(fm["df"]),
      CFI = as.numeric(fm["cfi"]),
      TLI = as.numeric(fm["tli"]),
      RMSEA = as.numeric(fm["rmsea"]),
      SRMR = as.numeric(fm["srmr"])
    )
    results <- rbind(results, row)
  }, error=function(e) {
    cat(sprintf("  %s | WLSMV: FAILED (%s)\n", model_name, conditionMessage(e)))
  })
}

# Save final results
write.csv(results, "data/lavaan_cfa_results.csv", row.names=FALSE)
cat("\nFinal results saved to data/lavaan_cfa_results.csv\n")
cat("DONE\n")
