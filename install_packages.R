packages <- c(
  "vctrs",
  "dplyr",
  "haven"
)

installed <- rownames(installed.packages())
missing <- setdiff(packages, installed)

if (length(missing) > 0) {
  install.packages(
    missing,
    repos = "https://cloud.r-project.org",
    dependencies = TRUE
  )
} else {
  message("All required R packages are already installed.")
}
